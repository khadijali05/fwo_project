"""Dynamic CCTV stream workers using shared models and per-camera tracker state.

Each enabled camera runs three cooperating pieces:

1. A ``LatestFrameReader`` thread that drains the stream at the camera's own
   frame rate, so the network connection and decoder never back up. It also
   hands every frame to the camera's ``LiveFeed``.
2. A camera worker that takes the newest frame and runs smoke and vehicle
   detection about ``analysis_fps`` times per second.
3. A renderer thread (``LiveFeed.run_renderer``) that replays the frames
   smoothly, slightly behind live, with boxes interpolated between analyses.

One shared event thread does the slow work after a detection (Florence-2 colour
caption, plate OCR, saving, email) without holding up any camera.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Sequence

import cv2
import numpy as np

from .camera_manager import CameraConfig, CameraManager
from .camera_transport import CameraAuthError, LatestFrameReader, SnapshotCapture, open_capture
from .color_classifier import ColorResult, SmokeColorClassifier
from .detection_pipeline import Detection, DetectionPipeline
from .finding_error import get_logger
from .live_view import LiveFeed
from .overlay import (  # noqa: F401  (draw_detections and the colours are re-exported)
    PENDING_SMOKE_COLOUR,
    SMOKE_BOX_COLOUR,
    VEHICLE_BOX_COLOUR,
    Overlay,
    draw_detections,
)
from .plate_reader import PlateReader, PlateResult
from .smoke_confirmation import SmokeConfirmer
from .smoke_vehicle_match import SmokeVehicleMatch, SmokeVehicleMatcher
from .tracking_id import TrackedVehicle


LOGGER = get_logger("cctv")
# After a colour classification error (for example a brief GPU memory shortage),
# events skip the colour for this long, then the classifier is tried again.
CLASSIFIER_RETRY_SECONDS = 60.0
# A camera that rejects the login is retried slowly, so cameras that lock an
# account after several failed logins are not locked by the app.
AUTH_RETRY_SECONDS = 60.0

@dataclass(frozen=True)
class CCTVDetectionEvent:
    camera_id: str
    camera_name: str
    timestamp_utc: str
    frame_index: int
    smoke_box: tuple[int, int, int, int]
    smoke_detector_score: float
    colour: ColorResult
    association_status: str
    vehicle_track_id: int | None
    candidate_vehicle_track_id: int | None
    association_score: float
    plate: PlateResult
    snapshot_jpeg: bytes | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class CameraViewState:
    camera: CameraConfig
    status: str
    latest_frame_jpeg: bytes | None
    message: str
    health: str = ""


@dataclass
class _Worker:
    stop_event: threading.Event
    thread: threading.Thread


@dataclass(frozen=True)
class _EventJob:
    camera: CameraConfig
    frame_index: int
    timestamp_utc: str
    frame: np.ndarray
    match: SmokeVehicleMatch
    vehicle_box: tuple[int, int, int, int] | None


class CCTVMonitor:
    """Start one capture worker per enabled camera and share loaded AI models."""

    def __init__(
        self,
        camera_manager: CameraManager,
        detection_pipeline: DetectionPipeline,
        color_classifier: SmokeColorClassifier,
        plate_reader: PlateReader,
        *,
        tracker_algorithm: str = "botsort",
        analysis_fps: float = 5.0,
        reconnect_seconds: float = 5.0,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 5000,
        event_cooldown_seconds: float = 10.0,
        confirm_hits: int = 2,
        confirm_window: int = 3,
        preview_fps: float = 10.0,
        live_width: int = 960,
        event_queue_size: int = 64,
        event_callback: Callable[[CCTVDetectionEvent], None] | None = None,
    ) -> None:
        if analysis_fps <= 0:
            raise ValueError("analysis_fps must be greater than zero.")
        if reconnect_seconds <= 0:
            raise ValueError("reconnect_seconds must be greater than zero.")
        if open_timeout_ms <= 0 or read_timeout_ms <= 0:
            raise ValueError("Camera stream timeouts must be greater than zero.")
        if event_cooldown_seconds < 0:
            raise ValueError("event_cooldown_seconds cannot be negative.")
        if preview_fps <= 0:
            raise ValueError("preview_fps must be greater than zero.")
        if live_width < 64:
            raise ValueError("live_width must be at least 64 pixels.")
        SmokeConfirmer(confirm_hits, confirm_window)  # validate early
        if detection_pipeline.smoke_model is None or detection_pipeline.vehicle_model is None:
            raise RuntimeError("Load the detection pipeline before starting CCTV monitoring.")

        self.camera_manager = camera_manager
        self.detection_pipeline = detection_pipeline
        self.color_classifier = color_classifier
        self.plate_reader = plate_reader
        self.tracker_algorithm = tracker_algorithm
        self.analysis_fps = analysis_fps
        self.reconnect_seconds = reconnect_seconds
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self.event_cooldown_seconds = event_cooldown_seconds
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.preview_fps = preview_fps
        self.live_width = live_width
        self.event_callback = event_callback
        self._workers: dict[str, _Worker] = {}
        self._feeds: dict[str, LiveFeed] = {}
        self._messages: dict[str, str] = {}
        self._health: dict[str, str] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._classifier_retry_at = 0.0
        self._events: queue.Queue[_EventJob] = queue.Queue(maxsize=event_queue_size)
        self._events_stop = threading.Event()
        self._event_thread = threading.Thread(target=self._run_events, name="event-enrichment", daemon=True)
        self._event_thread.start()

    # ------------------------------------------------------------------ views
    def refresh(self) -> tuple[CameraViewState, ...]:
        """Start workers for new enabled cameras and stop removed or disabled ones."""
        if self._closed:
            raise RuntimeError("CCTV monitor is stopped and cannot be refreshed.")
        cameras = self.camera_manager.list_cameras()
        desired = {camera.camera_id for camera in cameras if camera.enabled}

        with self._lock:
            to_stop = [camera_id for camera_id in self._workers if camera_id not in desired]
        for camera_id in to_stop:
            self._stop_worker(camera_id)

        with self._lock:
            for camera_id in desired:
                worker = self._workers.get(camera_id)
                if worker is None or not worker.thread.is_alive():
                    if camera_id not in self._feeds:
                        self._feeds[camera_id] = LiveFeed(
                            analysis_interval=1.0 / self.analysis_fps,
                            idle_fps=self.preview_fps,
                            max_width=self.live_width,
                        )
                    stop_event = threading.Event()
                    thread = threading.Thread(
                        target=self._run_camera,
                        args=(camera_id, stop_event),
                        name=f"camera-{camera_id[:8]}",
                        daemon=True,
                    )
                    self._workers[camera_id] = _Worker(stop_event, thread)
                    thread.start()
        return self.current_views()

    def current_views(self) -> tuple[CameraViewState, ...]:
        """Return current camera configurations and in-memory frames without starting workers."""
        cameras = self.camera_manager.list_cameras()
        with self._lock:
            feeds = dict(self._feeds)
            return tuple(
                CameraViewState(
                    camera=camera,
                    status=camera.status,
                    latest_frame_jpeg=feeds[camera.camera_id].latest_jpeg() if camera.camera_id in feeds else None,
                    message=self._messages.get(camera.camera_id, ""),
                    health=self._health.get(camera.camera_id, ""),
                )
                for camera in cameras
            )

    def live_feed(self, camera_id: str) -> LiveFeed | None:
        """The smooth display feed of a monitored camera, or None."""
        with self._lock:
            return self._feeds.get(camera_id)

    @property
    def pending_events(self) -> int:
        return self._events.qsize()

    # ---------------------------------------------------------- camera worker
    def _run_camera(self, camera_id: str, stop_event: threading.Event) -> None:
        feed = self.live_feed(camera_id)
        if feed is None:  # removed while starting
            return
        renderer_stop = threading.Event()
        renderer = threading.Thread(
            target=feed.run_renderer, args=(renderer_stop,), name=f"render-{camera_id[:8]}", daemon=True
        )
        renderer.start()
        try:
            self._camera_loop(camera_id, stop_event, feed)
        finally:
            renderer_stop.set()
            renderer.join(timeout=2.0)

    def _camera_loop(self, camera_id: str, stop_event: threading.Event, feed: LiveFeed) -> None:
        tracker = self.detection_pipeline.create_vehicle_tracker(self.tracker_algorithm)
        matcher = SmokeVehicleMatcher()
        confirmer = SmokeConfirmer(self.confirm_hits, self.confirm_window)
        analyzed_count = 0
        frame_offset = 0
        reconnects = 0
        last_event_time: dict[tuple[str, int | None], float] = {}
        analysis_interval = 1.0 / self.analysis_fps
        stall_seconds = max(10.0, 3 * self.read_timeout_ms / 1000 + 2.0)

        def runtime(status: str, message: str) -> None:
            self._set_runtime(camera_id, status, message, stop_event, feed)

        while not stop_event.is_set():
            capture = None
            reader: LatestFrameReader | None = None
            last_sequence = 0
            try:
                camera = self.camera_manager.get_camera(camera_id)
                if not camera.enabled:
                    runtime("disabled", "")
                    return
                self.camera_manager.set_status(camera_id, "connecting")
                stream_url = self.camera_manager._stream_url_for_worker(camera_id)
                capture = open_capture(stream_url, self.open_timeout_ms, self.read_timeout_ms)
                if not capture.isOpened():
                    if isinstance(getattr(capture, "error", None), CameraAuthError):
                        runtime("authentication_failed", "The camera rejected the username or password; "
                                "check them on the Cameras page. Retrying in a minute.")
                        stop_event.wait(max(self.reconnect_seconds, AUTH_RETRY_SECONDS))
                    else:
                        runtime("stream_unavailable", "Stream is unavailable; retrying.")
                        stop_event.wait(self.reconnect_seconds)
                    continue

                nominal_fps = float(capture.get(cv2.CAP_PROP_FPS))
                if isinstance(capture, SnapshotCapture) or not np.isfinite(nominal_fps) or not 1.0 <= nominal_fps <= 120.0:
                    # Unknown: snapshot cameras only have a polling interval, and some
                    # RTSP servers report 90000 (the RTP clock) as the frame rate.
                    nominal_fps = 0.0
                reader = LatestFrameReader(capture, name=f"reader-{camera_id[:8]}", on_frame=feed.new_connection())
                capture = None  # the reader owns and releases it now
                # A new connection is a new scene: old tracks and smoke history no longer apply.
                tracker.reset()
                matcher.reset()
                confirmer.reset()

                last_frame_at = time.monotonic()
                next_analysis = 0.0
                next_health = time.monotonic() + 2.0
                analysis_times: list[float] = []
                last_smoke: tuple[Detection, ...] = ()
                last_confirmed: tuple[Detection, ...] = ()
                last_vehicles: tuple[TrackedVehicle, ...] = ()
                connected_marked = False

                while not stop_event.is_set():
                    item = reader.read_newer(last_sequence, timeout=0.5)
                    now = time.monotonic()
                    if item is None:
                        if reader.finished:
                            runtime("disconnected", "Stream stopped returning frames; reconnecting.")
                            break
                        if now - last_frame_at > stall_seconds:
                            runtime("disconnected", "Stream stalled; reconnecting.")
                            break
                        continue
                    last_sequence, frame = item
                    last_frame_at = now
                    if not connected_marked:
                        self.camera_manager.set_status(camera_id, "connected")
                        with self._lock:
                            self._messages[camera_id] = ""
                        connected_marked = True

                    if now >= next_analysis:
                        next_analysis = now + analysis_interval
                        analysis_times.append(now)
                        last_smoke = self.detection_pipeline.detect_smoke(frame)
                        last_vehicles = tracker.update(frame)
                        last_confirmed = confirmer.update(last_smoke)
                        feed.add_analysis(last_sequence, Overlay(last_vehicles, last_smoke, last_confirmed))
                        matches = matcher.update(analyzed_count, last_confirmed, last_vehicles)
                        analyzed_count += 1
                        if matches:
                            self._queue_events(
                                camera, frame_offset + last_sequence, frame, matches, last_vehicles, last_event_time
                            )

                    if now >= next_health:
                        next_health = now + 2.0
                        analysis_times = [t for t in analysis_times if now - t <= 10.0]
                        self._update_health(camera_id, reader, nominal_fps, analysis_times, reconnects, feed.delay)

                reader.stop(timeout=1.0)  # release the old connection before waiting to reconnect
                reader = None
                if stop_event.is_set():
                    break
                reconnects += 1
                stop_event.wait(self.reconnect_seconds)
            except Exception as exc:
                # Do not log exception text because third-party stream errors can contain URLs.
                LOGGER.error(
                    "Camera processing failed: camera_id=%s error_type=%s",
                    camera_id,
                    type(exc).__name__,
                )
                runtime("processing_error", f"Camera processing failed ({type(exc).__name__}); retrying.")
                reconnects += 1
                stop_event.wait(self.reconnect_seconds)
            finally:
                frame_offset += last_sequence  # event frame numbers keep counting across reconnects
                if reader is not None:
                    reader.stop(timeout=1.0)
                elif capture is not None:
                    capture.release()

        runtime("disconnected", "Monitoring stopped.")

    def _update_health(
        self,
        camera_id: str,
        reader: LatestFrameReader,
        nominal_fps: float,
        analysis_times: list[float],
        reconnects: int,
        display_delay: float = 0.0,
    ) -> None:
        stats = reader.stats()
        analysis_rate = (
            (len(analysis_times) - 1) / (analysis_times[-1] - analysis_times[0])
            if len(analysis_times) > 1 and analysis_times[-1] > analysis_times[0] else 0.0
        )
        parts = [f"Receiving {stats.receive_fps:.1f} FPS", f"AI {analysis_rate:.1f} FPS"]
        if display_delay:
            parts.append(f"shown {display_delay:.1f} s behind live so boxes line up")
        if nominal_fps and stats.receive_fps and stats.receive_fps < 0.8 * nominal_fps:
            parts.append(
                f"camera reports {nominal_fps:.0f} FPS, so frames are being lost on the network or in the camera"
            )
        if reconnects:
            parts.append(f"{reconnects} reconnect(s)")
        backlog = self._events.qsize()
        if backlog > 4:
            parts.append(f"{backlog} detections waiting for colour/plate analysis")
        with self._lock:
            self._health[camera_id] = " · ".join(parts)

    def _queue_events(
        self,
        camera: CameraConfig,
        frame_index: int,
        frame: np.ndarray,
        matches: Sequence[SmokeVehicleMatch],
        vehicles: Sequence[TrackedVehicle],
        last_event_time: dict[tuple[str, int | None], float],
    ) -> None:
        """Apply the cooldown, then hand detections to the event thread."""
        now = time.monotonic()
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for match in matches:
            # Cool down per vehicle; smoke with no vehicle candidate cools down per camera,
            # otherwise one plume would create an event on every analyzed frame.
            vehicle_id = match.vehicle_track_id if match.vehicle_track_id is not None else match.candidate_track_id
            key = ("vehicle", vehicle_id) if vehicle_id is not None else ("camera", None)
            if now - last_event_time.get(key, float("-inf")) < self.event_cooldown_seconds:
                continue
            last_event_time[key] = now
            vehicle_box = next(
                (vehicle.xyxy for vehicle in vehicles if vehicle.track_id == match.vehicle_track_id),
                None,
            )
            job = _EventJob(camera, frame_index, timestamp, frame, match, vehicle_box)
            try:
                self._events.put_nowait(job)
            except queue.Full:
                LOGGER.warning("Event queue is full; a detection was dropped: camera_id=%s", camera.camera_id)

    # ----------------------------------------------------------- event thread
    def _run_events(self) -> None:
        while not (self._events_stop.is_set() and self._events.empty()):
            try:
                job = self._events.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                event = self._build_event(job)
                if self.event_callback is not None:
                    self.event_callback(event)
            except Exception as exc:
                LOGGER.error(
                    "Detection event could not be completed: camera_id=%s error_type=%s",
                    job.camera.camera_id,
                    type(exc).__name__,
                )

    def _build_event(self, job: _EventJob) -> CCTVDetectionEvent:
        frame = job.frame
        height, width = frame.shape[:2]
        match = job.match
        if time.monotonic() < self._classifier_retry_at:
            colour = ColorResult(None, "unavailable", 0.0, "pixel_share_heuristic", None, {},
                                 "Colour classifier failed less than a minute ago; no colour was assigned.")
        else:
            x1, y1, x2, y2 = match.smoke.xyxy
            crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            try:
                colour = self.color_classifier.classify(crop)
            except Exception as exc:
                LOGGER.error("Colour classification failed: error_type=%s", type(exc).__name__)
                self._classifier_retry_at = time.monotonic() + CLASSIFIER_RETRY_SECONDS
                colour = ColorResult(None, "unavailable", 0.0, "pixel_share_heuristic", None, {},
                                     "Colour classifier could not run; no colour was assigned.")
        try:
            plate = self.plate_reader.locate(frame, job.vehicle_box)
        except Exception as exc:
            LOGGER.error("Plate detection failed: error_type=%s", type(exc).__name__)
            plate = PlateResult("unavailable", None, None, "Plate detector could not run for this event.")
        success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return CCTVDetectionEvent(
            camera_id=job.camera.camera_id,
            camera_name=job.camera.display_name,
            timestamp_utc=job.timestamp_utc,
            frame_index=job.frame_index,
            smoke_box=match.smoke.xyxy,
            smoke_detector_score=match.smoke.confidence,
            colour=colour,
            association_status=match.status,
            vehicle_track_id=match.vehicle_track_id,
            candidate_vehicle_track_id=match.candidate_track_id,
            association_score=match.association_score,
            plate=plate,
            snapshot_jpeg=encoded.tobytes() if success else None,
        )

    # ---------------------------------------------------------------- helpers
    def _set_runtime(
        self,
        camera_id: str,
        status: str,
        message: str,
        stop_event: threading.Event | None = None,
        feed: LiveFeed | None = None,
    ) -> None:
        """Record a worker's camera status; ignored once a newer worker owns the camera.

        A stopped worker can take a few seconds to exit (a blocked network read).
        If the camera was enabled again meanwhile, that old worker must not clear the
        new worker's video or overwrite its status.
        """
        with self._lock:
            current = self._workers.get(camera_id)
            if stop_event is not None and current is not None and current.stop_event is not stop_event:
                return
            self._messages[camera_id] = message
            if feed is None:
                feed = self._feeds.get(camera_id)
        try:
            self.camera_manager.set_status(camera_id, status)
        except KeyError:
            pass
        if feed is not None and status in {"disconnected", "disabled", "stream_unavailable", "authentication_failed"}:
            feed.clear()

    def _stop_worker(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is None:
            return
        worker.stop_event.set()
        if worker.thread.is_alive():
            timeout = max(6.0, (self.open_timeout_ms + self.read_timeout_ms) / 1000 + 1.0)
            worker.thread.join(timeout=timeout)
        with self._lock:
            self._feeds.pop(camera_id, None)
            self._messages.pop(camera_id, None)
            self._health.pop(camera_id, None)

    def stop(self) -> None:
        """Stop all camera threads, finish queued detections, and release in-memory frames."""
        self._closed = True
        with self._lock:
            camera_ids = list(self._workers)
        for camera_id in camera_ids:
            self._stop_worker(camera_id)
        self._events_stop.set()
        self._event_thread.join(timeout=15.0)

    def __enter__(self) -> CCTVMonitor:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
