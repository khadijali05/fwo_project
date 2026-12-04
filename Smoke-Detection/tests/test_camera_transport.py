import os
import threading
import time

import cv2
import numpy as np
import pytest

from backend.camera_transport import LatestFrameReader, SnapshotCapture, StreamClock, is_snapshot_url, open_capture


class FakeCapture:
    """Produces numbered frames at a fixed rate, like a camera that never waits."""

    def __init__(self, frames=50, interval=0.005, fail_after=None):
        self.frames = frames
        self.interval = interval
        self.fail_after = fail_after
        self.produced = 0
        self.release_calls = 0
        self.release_thread = None
        self.reading = threading.Event()

    def read(self):
        self.reading.set()
        time.sleep(self.interval)
        if self.fail_after is not None and self.produced >= self.fail_after:
            return False, None
        if self.produced >= self.frames:
            return False, None
        self.produced += 1
        frame = np.full((4, 4, 3), self.produced % 256, dtype=np.uint8)
        return True, frame

    def release(self):
        self.release_calls += 1
        self.release_thread = threading.current_thread().name


def test_rtsp_defaults_to_tcp_transport():
    assert "rtsp_transport;tcp" in os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")


def test_slow_consumer_always_gets_newest_frame_and_stream_keeps_draining():
    capture = FakeCapture(frames=60, interval=0.005)
    reader = LatestFrameReader(capture, name="test-reader")
    sequence = 0
    seen = []
    while True:
        item = reader.read_newer(sequence, timeout=1.0)
        if item is None:
            break
        sequence, frame = item
        seen.append(sequence)
        time.sleep(0.05)  # slow "AI" step: ten frames arrive meanwhile
    reader.stop()
    assert capture.produced == 60, "the reader must drain every frame even when the consumer is slow"
    assert len(seen) < 20, "the slow consumer should skip stale frames, not queue them"
    assert seen == sorted(seen)
    assert seen[-1] == 60


def test_reader_finishes_after_consecutive_failures_and_releases_once_on_its_thread():
    capture = FakeCapture(frames=1000, interval=0.001, fail_after=5)
    reader = LatestFrameReader(capture, max_consecutive_failures=3, name="failing-reader")
    deadline = time.monotonic() + 2
    while not reader.finished and time.monotonic() < deadline:
        time.sleep(0.01)
    assert reader.finished
    assert capture.release_calls == 1
    assert capture.release_thread == "failing-reader"
    assert reader.stats().failed_reads == 3
    sequence, _ = reader.read_newer(0, timeout=0.1)
    assert sequence == 5
    assert reader.read_newer(5, timeout=0.1) is None


def test_stop_ends_reader():
    capture = FakeCapture(frames=10_000, interval=0.002)
    reader = LatestFrameReader(capture, name="stopping-reader")
    capture.reading.wait(1)
    reader.stop(timeout=1)
    assert reader.finished
    assert capture.release_calls == 1


def test_snapshot_url_detection():
    assert is_snapshot_url("http://10.0.0.5/ISAPI/Streaming/channels/101/picture")
    assert is_snapshot_url("https://cam.local/cgi-bin/snapshot.cgi")
    assert is_snapshot_url("http://cam.local/image.jpg")
    assert not is_snapshot_url("http://cam.local/video.mjpg")
    assert not is_snapshot_url("rtsp://10.0.0.5:554/Streaming/Channels/101")


def test_open_capture_uses_snapshot_adapter_for_snapshot_urls():
    capture = open_capture("http://user:pass@10.0.0.5/ISAPI/Streaming/channels/101/picture")
    assert isinstance(capture, SnapshotCapture)
    assert capture.username == "user" and capture.password == "pass"
    assert "user" not in capture.url


def test_stream_clock_keeps_the_camera_spacing_when_frames_are_read_in_bursts():
    clock = StreamClock()
    # 25 FPS stream; the reader stalls and then reads frames 3 to 6 almost at once.
    received = [10.00, 10.04, 10.08, 10.30, 10.301, 10.302, 10.303, 10.32, 10.36]
    times = [clock.time_of(index * 0.04 + 0.5, at) for index, at in enumerate(received)]
    gaps = [round(b - a, 3) for a, b in zip(times, times[1:])]
    assert gaps == [0.04] * 8
    assert all(time <= at for time, at in zip(times, received))  # never before it arrived


def test_stream_clock_follows_the_earliest_arrival_and_restarts_after_a_jump():
    clock = StreamClock()
    assert clock.time_of(1.0, 5.2) == 5.2
    assert clock.time_of(1.04, 5.21) == pytest.approx(5.21)  # this frame came sooner: re-tied to it
    assert clock.time_of(1.08, 5.29) == pytest.approx(5.25, abs=0.001)  # a late frame keeps its spacing
    assert clock.time_of(0.2, 6.0) == pytest.approx(6.0)  # timestamps went backwards (stream restarted)
    assert clock.time_of(30.0, 6.04) == pytest.approx(6.04)  # timestamps jumped forward
    assert clock.time_of(30.04, 7.5) == pytest.approx(7.5)  # reader fell more than a second behind
    assert clock.time_of(None, 8.0) == 8.0  # no timestamp: the read time


def test_reader_reports_frames_on_the_stream_clock():
    class LiveCamera(FakeCapture):
        """A 25 FPS camera; frame 3 is held up for 0.1 s, so frames 3 to 5 are read in a burst."""

        def __init__(self):
            super().__init__(frames=8, interval=0.0)
            self.started = None

        def read(self):
            self.started = self.started or time.monotonic()
            late = 0.1 if self.produced == 2 else 0.0
            time.sleep(max(0.0, self.started + 0.04 * self.produced + late - time.monotonic()))
            return super().read()

        def get(self, property_id):
            return 40.0 * self.produced if property_id == cv2.CAP_PROP_POS_MSEC else 0.0

    seen = []
    reader = LatestFrameReader(LiveCamera(), name="timed-reader", on_frame=lambda seq, frame, at: seen.append(at))
    deadline = time.monotonic() + 2
    while not reader.finished and time.monotonic() < deadline:
        time.sleep(0.01)
    reader.stop()
    assert len(seen) == 8
    gaps = [b - a for a, b in zip(seen, seen[1:])]
    assert all(abs(gap - 0.04) < 0.01 for gap in gaps), gaps


def test_snapshot_capture_keeps_ipv6_brackets_when_moving_the_login_out_of_the_url():
    capture = SnapshotCapture("http://admin:p%40ss@[fe80::10]:8080/ISAPI/Streaming/channels/101/picture", None, None)
    assert capture.url == "http://[fe80::10]:8080/ISAPI/Streaming/channels/101/picture"
    assert (capture.username, capture.password) == ("admin", "p@ss")
    assert capture.error is None
