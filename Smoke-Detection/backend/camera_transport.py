"""Safe camera transports for RTSP streams and HTTP JPEG snapshots."""

from __future__ import annotations

import base64
import hashlib
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable
from urllib.parse import unquote, urlsplit, urlunsplit

import cv2
import numpy as np

from .finding_error import get_logger


LOGGER = get_logger("camera_transport")

# RTSP over UDP loses packets whenever the network or this computer is briefly
# busy, and every lost packet turns into grey or smeared blocks until the next
# key frame. TCP retransmits instead. OpenCV reads this variable each time it
# opens a stream; an operator can still override it before starting the app.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

_SNAPSHOT_MARKERS = ("/picture", "snapshot", "/snap", "image.jpg", ".jpg", ".jpeg")


class CameraAuthError(RuntimeError):
    pass


def _digest_header(challenge: str, method: str, url: str, username: str, password: str) -> str:
    scheme, value = challenge.split(" ", 1)
    parts = urllib.request.parse_keqv_list(urllib.request.parse_http_list(value))
    algorithm = (parts.get("algorithm") or "MD5").upper()
    digest = hashlib.sha256 if algorithm.startswith("SHA-256") else hashlib.md5
    realm, nonce = parts.get("realm", ""), parts.get("nonce", "")
    uri = urlsplit(url).path or "/"
    if urlsplit(url).query:
        uri += "?" + urlsplit(url).query
    cnonce = os.urandom(8).hex()
    ha1 = digest(f"{username}:{realm}:{password}".encode()).hexdigest()
    if algorithm.endswith("-SESS"):
        ha1 = digest(f"{ha1}:{nonce}:{cnonce}".encode()).hexdigest()
    ha2 = digest(f"{method}:{uri}".encode()).hexdigest()
    qop = next((item.strip() for item in parts.get("qop", "").split(",") if item.strip() == "auth"), None)
    response = digest(
        f"{ha1}:{nonce}:00000001:{cnonce}:auth:{ha2}".encode()
        if qop else f"{ha1}:{nonce}:{ha2}".encode()
    ).hexdigest()
    fields = [f'username="{username}"', f'realm="{realm}"', f'nonce="{nonce}"', f'uri="{uri}"', f'response="{response}"']
    if qop:
        fields += ['qop=auth', 'nc=00000001', f'cnonce="{cnonce}"']
    if parts.get("opaque"):
        fields.append(f'opaque="{parts["opaque"]}"')
    return "Digest " + ", ".join(fields)


def http_snapshot(url: str, username: str | None, password: str | None, timeout: float = 10) -> np.ndarray:
    """Fetch and decode exactly one JPEG; never retries a rejected password."""
    def request(headers: dict[str, str] | None = None) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as response:
            return response.read()

    try:
        data = request()
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise
        challenges = error.headers.get_all("WWW-Authenticate") or []
        digest = next((item for item in challenges if item.lower().startswith("digest")), None)
        basic = next((item for item in challenges if item.lower().startswith("basic")), None)
        if digest:
            auth = _digest_header(digest, "GET", url, username or "", password or "")
        elif basic:
            token = base64.b64encode(f"{username or ''}:{password or ''}".encode()).decode()
            auth = "Basic " + token
        else:
            raise CameraAuthError("The camera requested unsupported authentication.") from None
        try:
            data = request({"Authorization": auth})
        except urllib.error.HTTPError as rejected:
            if rejected.code == 401:
                raise CameraAuthError("Camera authentication failed; no retry was attempted.") from None
            raise
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("The camera response was not a valid JPEG image.")
    return image


class SnapshotCapture:
    """VideoCapture-compatible polling adapter for HTTP snapshot cameras."""

    def __init__(self, url: str, username: str | None, password: str | None, interval: float = 0.2):
        parts = urlsplit(url)
        if parts.username is not None:
            username = unquote(parts.username)
            password = unquote(parts.password or "")
            host = parts.hostname or ""
            if ":" in host:  # IPv6 addresses keep their brackets
                host = f"[{host}]"
            if parts.port:
                host += f":{parts.port}"
            url = urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
        self.url, self.username, self.password = url, username, password
        self.interval = interval
        self._last = 0.0
        self._closed = False
        self._frame = None
        self._error = None

    def isOpened(self) -> bool:
        if self._closed:
            return False
        try:
            self._frame = http_snapshot(self.url, self.username, self.password)
            self._last = time.monotonic()
            self._error = None
            return True
        except Exception as exc:
            self._error = exc
            return False

    def read(self):
        if self._closed:
            return False, None
        delay = self.interval - (time.monotonic() - self._last)
        if delay > 0:
            time.sleep(delay)
        try:
            self._frame = http_snapshot(self.url, self.username, self.password)
            self._last = time.monotonic()
            return True, self._frame.copy()
        except Exception as exc:
            self._error = exc
            return False, None

    @property
    def error(self) -> Exception | None:
        """The last error from the camera, such as CameraAuthError for a rejected login."""
        return self._error

    def release(self):
        self._closed = True
        self._frame = None

    def get(self, property_id: int) -> float:
        """Provide the small VideoCapture API used by the monitoring worker."""
        # Snapshot cameras do not expose a source FPS; the polling interval is
        # the effective frame rate for the application.
        if property_id == cv2.CAP_PROP_FPS:
            return 1.0 / self.interval if self.interval > 0 else 0.0
        return 0.0


def is_snapshot_url(stream_url: str) -> bool:
    """True for HTTP(S) addresses that return one JPEG per request.

    Hikvision example: ``http://<ip>/ISAPI/Streaming/channels/101/picture``.
    HTTP MJPEG streams and RTSP addresses are opened with FFmpeg instead.
    """
    parts = urlsplit(stream_url)
    if parts.scheme.lower() not in {"http", "https"}:
        return False
    path = parts.path.lower()
    return any(marker in path for marker in _SNAPSHOT_MARKERS)


def open_capture(stream_url: str, open_timeout_ms: int = 5000, read_timeout_ms: int = 5000):
    """Open a camera address with the transport that suits it."""
    if is_snapshot_url(stream_url):
        return SnapshotCapture(stream_url, None, None)
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms,
    ]
    return cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG, params)


class StreamClock:
    """Turns a stream's own timestamps into local time.

    A busy computer reads frames in bursts, so the moment a frame was read says
    little about when the camera sent it, and video timed by it plays unevenly.
    The stream's timestamps keep the true spacing. Frames can arrive late but
    never early, so the earliest arrival relative to its timestamp ties the two
    clocks together. That link may move later by 1 ms per second, to follow a
    camera whose clock runs slow, and is set again when the timestamps jump or
    the reader falls more than ``max_lag`` seconds behind.
    """

    DRIFT_PER_SECOND = 0.001

    def __init__(self, max_lag: float = 1.0) -> None:
        self.max_lag = max_lag
        self._offset: float | None = None
        self._last: tuple[float, float] | None = None  # (stream time, received at)

    def time_of(self, stream_seconds: float | None, received_at: float) -> float:
        """When the frame was sent, on the ``time.monotonic()`` clock."""
        if stream_seconds is None:
            return received_at
        if self._offset is not None and self._last is not None:
            last_stream, last_received = self._last
            elapsed = max(0.0, received_at - last_received)
            jumped = (
                stream_seconds < last_stream
                or stream_seconds - last_stream > elapsed + self.max_lag
                or received_at - (stream_seconds + self._offset) > self.max_lag
            )
            if jumped:
                self._offset = None
            else:
                self._offset = min(self._offset + self.DRIFT_PER_SECOND * elapsed, received_at - stream_seconds)
        if self._offset is None:
            self._offset = received_at - stream_seconds
        self._last = (stream_seconds, received_at)
        return stream_seconds + self._offset


@dataclass(frozen=True)
class ReaderStats:
    frames_received: int
    receive_fps: float
    failed_reads: int


class LatestFrameReader:
    """Drain a camera continuously on its own thread and keep only the newest frame.

    A network camera sends video at its own pace whether or not the application
    is ready. When frames are read only between AI steps, the connection backs
    up: with UDP the operating system drops packets, with TCP the camera's send
    buffer overflows and it discards data. Either way the decoder then produces
    grey or smeared frames. This reader keeps pulling frames at the camera's own
    rate, so the decoder always has complete data, and the AI simply takes the
    most recent frame whenever it is free.

    The reader thread owns the capture and releases it when it exits, so a
    capture is never released while ``read()`` is still running on it.
    """

    def __init__(
        self,
        capture,
        *,
        max_consecutive_failures: int = 3,
        name: str = "frame-reader",
        on_frame: Callable[[int, np.ndarray, float], None] | None = None,
    ) -> None:
        """``on_frame(sequence, frame, sent_at)`` is called on the reader thread for every frame.

        ``sent_at`` is when the camera sent the frame, on the ``time.monotonic()``
        clock, worked out from the stream's timestamps (see ``StreamClock``); for
        streams without timestamps it is the moment the frame was read.
        """
        self._capture = capture
        self._on_frame = on_frame
        self._max_failures = max(1, max_consecutive_failures)
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._sequence = 0
        self._failed_reads = 0
        self._finished = False
        self._stop = threading.Event()
        self._started = time.monotonic()
        self._recent: list[float] = []
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _stream_seconds(self) -> float | None:
        try:
            milliseconds = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        except Exception:
            return None
        return milliseconds / 1000.0 if math.isfinite(milliseconds) and milliseconds > 0 else None

    def _run(self) -> None:
        consecutive_failures = 0
        clock = StreamClock()
        try:
            while not self._stop.is_set():
                ok, frame = self._capture.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    with self._condition:
                        self._failed_reads += 1
                    if consecutive_failures >= self._max_failures:
                        break
                    continue
                consecutive_failures = 0
                now = time.monotonic()
                sequence = self._sequence + 1  # only this thread changes the sequence
                if self._on_frame is not None:
                    # Before publishing, so anything that analyzes this frame finds it recorded.
                    try:
                        self._on_frame(sequence, frame, clock.time_of(self._stream_seconds(), now))
                    except Exception as exc:  # the display must never stop the reader
                        LOGGER.error("Frame callback failed: error_type=%s", type(exc).__name__)
                with self._condition:
                    self._frame = frame
                    self._sequence = sequence
                    self._recent.append(now)
                    if len(self._recent) > 120:
                        del self._recent[:-120]
                    self._condition.notify_all()
        except Exception as exc:  # Do not log exception text: stream errors can contain URLs.
            LOGGER.error("Frame reader stopped: error_type=%s", type(exc).__name__)
        finally:
            try:
                self._capture.release()
            except Exception:
                pass
            with self._condition:
                self._finished = True
                self._condition.notify_all()

    def read_newer(self, last_sequence: int, timeout: float) -> tuple[int, np.ndarray] | None:
        """Wait up to ``timeout`` seconds for a frame newer than ``last_sequence``.

        Returns ``(sequence, frame)`` or ``None`` on timeout or when the stream
        has ended. Frames that arrived in between are skipped on purpose. The
        returned array is never modified by the reader afterwards.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while self._sequence <= last_sequence and not self._finished:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            if self._sequence <= last_sequence or self._frame is None:
                return None
            return self._sequence, self._frame

    @property
    def finished(self) -> bool:
        with self._condition:
            return self._finished

    def stats(self) -> ReaderStats:
        with self._condition:
            recent = list(self._recent)
            sequence, failed = self._sequence, self._failed_reads
        fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        return ReaderStats(sequence, fps, failed)

    def stop(self, timeout: float | None = 2.0) -> None:
        """Ask the reader to finish. A read blocked on the network ends at its read timeout."""
        self._stop.set()
        self._thread.join(timeout)

    def __enter__(self) -> LatestFrameReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
