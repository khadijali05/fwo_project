import threading
import time
from types import SimpleNamespace

import numpy as np

from backend import cctv_monitor
from backend.camera_manager import CameraConfig
from backend.cctv_monitor import CCTVMonitor, draw_detections
from backend.color_classifier import ColorResult
from backend.detection_pipeline import Detection
from backend.plate_reader import PlateResult
from backend.smoke_vehicle_match import SmokeVehicleMatch
from backend.tracking_id import TrackedVehicle


CAMERA = CameraConfig("cam-1", "Gate 1", "rtsp://example/stream", True, "connected", "", "", None)


class SlowClassifier:
    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = 0

    def classify(self, crop):
        self.calls += 1
        time.sleep(self.delay)
        return ColorResult("grey_smoke", "classified", 0.6, "pixel_share_heuristic", "grey smoke", {}, "")


class FakePlateReader:
    def locate(self, frame, box):
        return PlateResult("not_checked", None, None, "")


def make_monitor(classifier=None, events=None, cooldown=10.0):
    pipeline = SimpleNamespace(smoke_model=object(), vehicle_model=object())
    return CCTVMonitor(
        camera_manager=SimpleNamespace(),
        detection_pipeline=pipeline,
        color_classifier=classifier or SlowClassifier(),
        plate_reader=FakePlateReader(),
        event_cooldown_seconds=cooldown,
        event_callback=(events.append if events is not None else None),
    )


def match(status, vehicle=None, candidate=None, box=(10, 10, 60, 60)):
    return SmokeVehicleMatch(Detection("smoke", 0.9, box), status, vehicle, candidate, 0.5, 0.2, 0)


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def test_unassociated_smoke_is_rate_limited_per_camera():
    events = []
    monitor = make_monitor(events=events)
    frame = np.zeros((100, 100, 3), np.uint8)
    cooldowns = {}
    for index in range(10):  # ten analyzed frames of the same plume
        monitor._queue_events(CAMERA, index, frame, [match("unassociated")], (), cooldowns)
    assert wait_for(lambda: len(events) == 1)
    time.sleep(0.2)
    monitor.stop()
    assert len(events) == 1


def test_each_vehicle_has_its_own_cooldown_and_candidates_share_it():
    events = []
    monitor = make_monitor(events=events)
    frame = np.zeros((100, 100, 3), np.uint8)
    vehicles = (TrackedVehicle(7, "truck", 0.9, (0, 0, 50, 50)), TrackedVehicle(8, "car", 0.9, (50, 50, 99, 99)))
    cooldowns = {}
    monitor._queue_events(CAMERA, 1, frame, [match("associated", 7, 7), match("associated", 8, 8)], vehicles, cooldowns)
    monitor._queue_events(CAMERA, 2, frame, [match("uncertain", None, 7)], vehicles, cooldowns)
    assert wait_for(lambda: len(events) == 2)
    monitor.stop()
    assert sorted(event.vehicle_track_id for event in events) == [7, 8]
    assert all(event.snapshot_jpeg for event in events)


def test_slow_enrichment_does_not_block_the_camera_thread():
    events = []
    monitor = make_monitor(classifier=SlowClassifier(delay=0.5), events=events, cooldown=0.0)
    frame = np.zeros((100, 100, 3), np.uint8)
    started = time.perf_counter()
    for index in range(3):
        monitor._queue_events(CAMERA, index, frame, [match("unassociated")], (), {})
    queued_in = time.perf_counter() - started
    assert queued_in < 0.1, "queuing detections must not wait for Florence-2"
    monitor.stop()  # finishes the queued work before returning
    assert len(events) == 3


def test_classifier_failure_marks_colour_unavailable_but_event_is_saved():
    class BrokenClassifier:
        def classify(self, crop):
            raise RuntimeError("no GPU memory")

    events = []
    monitor = make_monitor(classifier=BrokenClassifier(), events=events, cooldown=0.0)
    frame = np.zeros((100, 100, 3), np.uint8)
    monitor._queue_events(CAMERA, 1, frame, [match("unassociated")], (), {})
    monitor.stop()
    assert len(events) == 1 and events[0].colour.status == "unavailable"


def test_draw_detections_marks_unconfirmed_smoke_differently():
    frame = np.zeros((200, 200, 3), np.uint8)
    confirmed = Detection("smoke", 0.9, (10, 10, 90, 90))
    pending = Detection("smoke", 0.6, (110, 110, 190, 190))
    output = draw_detections(frame, (), (confirmed, pending), (confirmed,))
    assert not np.array_equal(output[10, 50], output[110, 150])
    assert frame.sum() == 0, "drawing must not modify the original frame"


def test_plate_text_label_explains_missing_text():
    from backend.plate_reader import plate_text_label

    assert plate_text_label("ABC 123", "text_read") == "ABC 123"
    assert plate_text_label(None, "not_checked") == "Not checked (no vehicle box in this frame)"
    assert plate_text_label(None, "not_detected") == "No plate found"
    assert plate_text_label(None, "detected_unreadable") == "Unreadable"
    assert plate_text_label(None, "unavailable") == "Unavailable"


def test_colour_classifier_is_tried_again_after_a_failure():
    class FlakyClassifier(SlowClassifier):
        def classify(self, crop):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("CUDA out of memory")
            return super().classify(crop)

    events = []
    classifier = FlakyClassifier()
    monitor = make_monitor(classifier=classifier, events=events, cooldown=0.0)
    frame = np.zeros((100, 100, 3), np.uint8)
    monitor._queue_events(CAMERA, 1, frame, [match("unassociated")], (), {})
    monitor._queue_events(CAMERA, 2, frame, [match("unassociated")], (), {})
    assert wait_for(lambda: len(events) == 2)
    assert [event.colour.status for event in events] == ["unavailable", "unavailable"]
    assert classifier.calls == 1, "right after a failure the classifier is not called"
    monitor._classifier_retry_at = 0.0  # the retry delay has passed
    monitor._queue_events(CAMERA, 3, frame, [match("unassociated")], (), {})
    monitor.stop()
    assert events[2].colour.status == "classified"


def test_a_replaced_worker_cannot_clear_the_new_feed_or_status():
    statuses, cleared = [], []
    monitor = make_monitor()
    monitor.camera_manager = SimpleNamespace(set_status=lambda camera_id, status: statuses.append(status))
    old_stop, new_stop = threading.Event(), threading.Event()
    old_feed = SimpleNamespace(clear=lambda: cleared.append("old"))
    new_feed = SimpleNamespace(clear=lambda: cleared.append("new"))
    monitor._workers["cam-1"] = SimpleNamespace(stop_event=new_stop)
    monitor._feeds["cam-1"] = new_feed
    monitor._messages["cam-1"] = ""

    # The old worker exits late, after the camera was enabled again.
    monitor._set_runtime("cam-1", "disconnected", "Monitoring stopped.", old_stop, old_feed)
    assert statuses == [] and cleared == [] and monitor._messages["cam-1"] == ""
    monitor._set_runtime("cam-1", "disconnected", "Stream stalled; reconnecting.", new_stop, new_feed)
    assert statuses == ["disconnected"] and cleared == ["new"]
    monitor._workers.clear()
    monitor.stop()


def test_stream_is_released_when_setup_fails_before_the_reader_owns_it(monkeypatch):
    released, statuses = [], []
    stop_event = threading.Event()

    class FakeCapture:
        def isOpened(self):
            return True

        def get(self, property_id):
            return 25.0

        def release(self):
            released.append(True)

    def failing_reader(*args, **kwargs):
        stop_event.set()  # end the test after this attempt
        raise RuntimeError("reader could not start")

    monkeypatch.setattr(cctv_monitor, "open_capture", lambda *args: FakeCapture())
    monkeypatch.setattr(cctv_monitor, "LatestFrameReader", failing_reader)
    monitor = make_monitor()
    monitor.camera_manager = SimpleNamespace(
        get_camera=lambda camera_id: CAMERA,
        set_status=lambda camera_id, status: statuses.append(status),
        _stream_url_for_worker=lambda camera_id: "rtsp://example/stream",
    )
    monitor.detection_pipeline.create_vehicle_tracker = lambda name: SimpleNamespace(reset=lambda: None)
    feed = SimpleNamespace(new_connection=lambda: None, clear=lambda: None)
    monitor._camera_loop("cam-1", stop_event, feed)
    monitor.stop()
    assert released == [True]
    assert statuses == ["connecting", "processing_error", "disconnected"]


def test_new_vehicle_trackers_do_not_restart_the_shared_track_ids():
    from ultralytics.trackers.basetrack import BaseTrack

    from backend.tracking_id import VehicleTracker

    model = SimpleNamespace(names={0: "person", 2: "car"})
    tracker = VehicleTracker(model)
    issued = [BaseTrack.next_id() for _ in range(3)]
    tracker.reset()  # what a camera reconnect or a video run does
    VehicleTracker(model, tracker="bytetrack")  # another camera starting
    assert BaseTrack.next_id() == issued[-1] + 1


def test_a_rejected_camera_login_is_reported_and_retried_slowly(monkeypatch):
    from backend.camera_transport import CameraAuthError

    statuses, waits, released = [], [], []
    stop_event = threading.Event()

    class RejectedCapture:
        error = CameraAuthError("Camera authentication failed; no retry was attempted.")

        def isOpened(self):
            return False

        def release(self):
            released.append(True)

    def wait(seconds):
        waits.append(seconds)
        stop_event.set()  # end the test after this attempt
        return True

    monkeypatch.setattr(cctv_monitor, "open_capture", lambda *args: RejectedCapture())
    monkeypatch.setattr(stop_event, "wait", wait)
    monitor = make_monitor()
    monitor.camera_manager = SimpleNamespace(
        get_camera=lambda camera_id: CAMERA,
        set_status=lambda camera_id, status: statuses.append(status),
        _stream_url_for_worker=lambda camera_id: "http://camera/ISAPI/Streaming/channels/101/picture",
    )
    monitor.detection_pipeline.create_vehicle_tracker = lambda name: SimpleNamespace(reset=lambda: None)
    monitor._camera_loop("cam-1", stop_event, SimpleNamespace(new_connection=lambda: None, clear=lambda: None))
    monitor.stop()
    assert statuses[:2] == ["connecting", "authentication_failed"]
    assert waits == [cctv_monitor.AUTH_RETRY_SECONDS]
    assert released == [True]
