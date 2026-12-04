"""Smooth live video for the dashboard, with boxes that stay on the objects.

Cameras send 15 to 30 frames per second, but the AI analyzes only a few. Each
camera's frames are therefore held for a short moment and replayed at the
camera's own pace, slightly behind live. By the time a frame is shown, the
analyses just before and just after it are both finished, so its boxes are
interpolated between them (see ``overlay.interpolate_overlay``). The delay
adapts to how long the AI is taking: usually about half a second.

The browser reads ``/live-stream/<camera_id>`` (served by ``app.py``): one
response carries every rendered picture of the next few seconds, each with the
time the camera sent it, and the browser shows them at that pace from a small
buffer. A frame costs the web server one write, not one request, which matters
because the AI threads keep Python busy. Each response ends after a few seconds
and the browser continues where it stopped, so Ctrl+C never waits on an endless
stream.
"""

from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import struct
import sys
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Callable

import cv2
import numpy as np

from .overlay import AnalysisPoint, Overlay, draw_overlay, interpolate_overlay, scale_overlay

if TYPE_CHECKING:  # pragma: no cover
    from .cctv_monitor import CCTVMonitor


ROUTES_ENV = "SMOKE_DETECTION_LIVE_ROUTES"
STREAM_ROUTE = "/live-stream/{camera_id}"
STREAM_SECONDS = 3.0  # each response ends after this long; the browser continues with a new one
MIN_DELAY_SECONDS = 0.15
MAX_DELAY_SECONDS = 2.0
VIEWER_TIMEOUT_SECONDS = 3.0
MAX_BUFFERED_FRAMES = 300
OUTPUT_HISTORY = 50  # rendered pictures kept so a reconnecting browser misses none
CATCH_UP_SECONDS = 0.25  # frames are shown in order unless the renderer falls this far behind
# Before each JPEG in the stream: its length, its picture number, and when the camera sent it (ms).
FRAME_HEADER = struct.Struct("<IId")

FramePush = Callable[[int, np.ndarray, float], None]


def initial_delay(analysis_interval: float) -> float:
    """A first guess before any analysis timing has been measured."""
    return min(MAX_DELAY_SECONDS, max(MIN_DELAY_SECONDS, 1.5 * analysis_interval + 0.15))


class LiveFeed:
    """Recent frames and analyses of one camera, rendered smoothly for viewers.

    Threads: the camera's frame reader calls the function returned by
    ``new_connection()`` for every frame, the camera worker calls
    ``add_analysis()``, a renderer thread calls ``render_due()`` in a loop, and
    web requests await ``next_outputs()`` on the server's event loop.
    """

    def __init__(
        self,
        *,
        analysis_interval: float,
        idle_fps: float = 2.0,
        max_width: int = 960,
        jpeg_quality: int = 80,
    ) -> None:
        if analysis_interval <= 0 or idle_fps <= 0 or max_width < 64:
            raise ValueError("Invalid live feed settings.")
        self.epoch = secrets.token_hex(4)  # lets a browser notice that the feed was restarted
        self.idle_interval = 1.0 / idle_fps
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self._condition = threading.Condition()
        self._generation = 0
        # (sequence, received_at, display-size frame, display size / original size)
        self._frames: deque[tuple[int, float, np.ndarray, float]] = deque()
        self._times: deque[tuple[int, float]] = deque(maxlen=MAX_BUFFERED_FRAMES)
        self._analyses: deque[tuple[AnalysisPoint, float]] = deque(maxlen=64)
        self._lags: deque[float] = deque(maxlen=30)
        self._delay = initial_delay(analysis_interval)
        self._last_shown = 0
        self._last_stored = float("-inf")
        self._next_idle_render = 0.0
        self._last_viewer = float("-inf")
        # (picture number, when the camera sent the frame, JPEG)
        self._outputs: deque[tuple[int, float, bytes]] = deque(maxlen=OUTPUT_HISTORY)
        self._output_sequence = 0
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    # ----------------------------------------------------------- producers
    def new_connection(self) -> FramePush:
        """Forget the previous connection and return the frame callback for the new one."""
        with self._condition:
            self._generation += 1
            generation = self._generation
            self._reset_locked()

        def push(sequence: int, frame: np.ndarray, received_at: float) -> None:
            with self._condition:
                if generation != self._generation:
                    return  # a late frame from a connection that has been replaced
                self._times.append((sequence, received_at))
                watched = received_at - self._last_viewer <= VIEWER_TIMEOUT_SECONDS
                if not watched and received_at - self._last_stored < 0.9 * self.idle_interval:
                    return  # nobody is watching: keep only what the still preview needs
                self._last_stored = received_at
            small, factor = self._shrink(frame)
            with self._condition:
                if generation != self._generation:
                    return
                self._frames.append((sequence, received_at, small, factor))
                oldest_allowed = received_at - MAX_DELAY_SECONDS - 1.0
                while self._frames and (
                    self._frames[0][1] < oldest_allowed or len(self._frames) > MAX_BUFFERED_FRAMES
                ):
                    self._frames.popleft()

        return push

    def _shrink(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        if width <= self.max_width:
            return frame, 1.0
        factor = self.max_width / width
        size = (self.max_width, max(1, round(height * factor)))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), factor

    def _reset_locked(self) -> None:
        self._frames.clear()
        self._times.clear()
        self._analyses.clear()
        self._lags.clear()
        self._last_shown = 0
        self._last_stored = float("-inf")

    def add_analysis(self, sequence: int, overlay: Overlay, finished_at: float | None = None) -> None:
        """Record the boxes found on frame ``sequence`` and update the display delay."""
        finished_at = time.monotonic() if finished_at is None else finished_at
        with self._condition:
            frame_time = self._frame_time(sequence)
            if frame_time is None:
                return
            if self._analyses:
                # Frames right after the previous analysis can only be drawn once this
                # one is finished, so the delay must cover the time since that frame.
                self._lags.append(finished_at - self._analyses[-1][1])
                self._adjust_delay()
            self._analyses.append((AnalysisPoint(sequence, overlay), frame_time))

    def clear(self) -> None:
        """Drop buffered frames and the last picture (camera disconnected)."""
        with self._condition:
            self._generation += 1
            self._reset_locked()
            self._outputs.clear()

    # ------------------------------------------------------------ renderer
    def render_due(self, now: float | None = None) -> float:
        """Render the frame that is due now, if any, and return how long to wait."""
        now = time.monotonic() if now is None else now
        with self._condition:
            cutoff = now - self._delay
            generation = self._generation
            watched = now - self._last_viewer <= VIEWER_TIMEOUT_SECONDS
            due = None
            next_due_in = 0.02
            for sequence, received_at, frame, factor in self._frames:
                if sequence <= self._last_shown:
                    continue
                if received_at > cutoff:
                    next_due_in = received_at - cutoff
                    break
                due = (sequence, received_at, frame, factor)
                if watched and received_at >= cutoff - CATCH_UP_SECONDS:
                    break  # every frame in turn; skip ahead only when far behind
            self._prune(now)
            if due is None:
                return min(0.05, max(0.002, next_due_in))
            sequence, received_at, frame, factor = due
            self._last_shown = sequence
            if not watched and now < self._next_idle_render:
                return min(0.05, max(0.002, next_due_in))
            self._next_idle_render = now + 0.8 * self.idle_interval
            before, after = self._bracketing_analyses(sequence)

        overlay = scale_overlay(interpolate_overlay(before, after, sequence), factor)
        ok, encoded = cv2.imencode(".jpg", draw_overlay(frame, overlay), [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            self._publish(generation, received_at, encoded.tobytes())
        return 0.0

    def _publish(self, generation: int, sent_at: float, jpeg: bytes) -> None:
        with self._condition:
            if generation == self._generation:  # not cleared while drawing
                self._output_sequence += 1
                self._outputs.append((self._output_sequence, sent_at, jpeg))
                self._wake_waiters_locked()

    def run_renderer(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            wait = self.render_due()
            if wait > 0:
                stop_event.wait(wait)

    # -------------------------------------------------------------- viewers
    def outputs_after(self, epoch: str, sequence: int) -> list[tuple[int, float, bytes]]:
        """Pictures after ``epoch:sequence`` in order; marks the feed as watched.

        A viewer that is new (other epoch) or too far behind gets only the newest picture.
        """
        with self._condition:
            self._last_viewer = time.monotonic()
            return self._outputs_after_locked(epoch, sequence)

    async def next_outputs(
        self, epoch: str, sequence: int, timeout: float
    ) -> list[tuple[int, float, bytes]]:
        """Like ``outputs_after``, but waits up to ``timeout`` seconds for a new picture."""
        loop = asyncio.get_running_loop()
        with self._condition:
            self._last_viewer = time.monotonic()
            items = self._outputs_after_locked(epoch, sequence)
            if items or timeout <= 0:
                return items
            waiter = (loop, loop.create_future())
            self._waiters.append(waiter)
        try:
            # The renderer wakes this request directly, so waiting costs the server nothing.
            await asyncio.wait_for(waiter[1], timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            with self._condition:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
        return self.outputs_after(epoch, sequence)

    def latest_jpeg(self) -> bytes | None:
        with self._condition:
            return self._outputs[-1][2] if self._outputs else None

    @property
    def delay(self) -> float:
        with self._condition:
            return self._delay

    # -------------------------------------------------------------- helpers
    def _outputs_after_locked(self, epoch: str, sequence: int) -> list[tuple[int, float, bytes]]:
        if not self._outputs:
            return []
        if epoch != self.epoch or sequence < self._outputs[0][0] - 1:
            return [self._outputs[-1]]
        return [item for item in self._outputs if item[0] > sequence]

    def _wake_waiters_locked(self) -> None:
        for loop, future in self._waiters:
            try:
                loop.call_soon_threadsafe(_resolve, future)
            except RuntimeError:  # that server has shut down
                pass
        self._waiters.clear()

    def _frame_time(self, sequence: int) -> float | None:
        for frame_sequence, received_at in reversed(self._times):
            if frame_sequence == sequence:
                return received_at
            if frame_sequence < sequence:
                break
        return None

    def _bracketing_analyses(self, sequence: int) -> tuple[AnalysisPoint | None, AnalysisPoint | None]:
        before = after = None
        for point, _ in self._analyses:
            if point.position <= sequence:
                before = point
            if point.position >= sequence:
                after = point
                break
        return before, after

    def _adjust_delay(self) -> None:
        lags = sorted(self._lags)
        target = lags[min(len(lags) - 1, int(0.9 * len(lags)))] + 0.05
        target = min(MAX_DELAY_SECONDS, max(MIN_DELAY_SECONDS, target))
        # Grow quickly so boxes stay aligned; shrink slowly so playback speed stays even.
        rate = 0.5 if target > self._delay else 0.05
        self._delay += (target - self._delay) * rate

    def _prune(self, now: float) -> None:
        keep_after = now - self._delay - 0.5
        while self._frames and self._frames[0][0] <= self._last_shown and self._frames[0][1] < keep_after:
            self._frames.popleft()
        # Keep the newest analysis at or before the oldest frame that may still be shown.
        oldest_needed = min(self._frames[0][0] if self._frames else self._last_shown, self._last_shown + 1)
        while len(self._analyses) > 1 and self._analyses[1][0].position <= oldest_needed:
            self._analyses.popleft()


def _resolve(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


# ---------------------------------------------------------------- web access
MAX_TOKENS = 1000
_tokens: dict[str, None] = {}  # one per signed-in dashboard session, oldest first
_tokens_lock = threading.Lock()
_monitor: CCTVMonitor | None = None


def routes_enabled() -> bool:
    """True when the dashboard was started through ``app.py``, which serves the frame route."""
    return os.environ.get(ROUTES_ENV) == "1"


def issue_token() -> str:
    """A new secret for one signed-in dashboard session; every stream request must carry one."""
    module = _current_module()
    token = secrets.token_urlsafe(32)
    with module._tokens_lock:
        module._tokens[token] = None
        while len(module._tokens) > MAX_TOKENS:  # sessions closed without signing out
            del module._tokens[next(iter(module._tokens))]
    return token


def revoke_token(token: str | None) -> None:
    """Stop a token from opening streams, for example when its session signs out."""
    module = _current_module()
    with module._tokens_lock:
        module._tokens.pop(token or "", None)


def token_valid(supplied: str) -> bool:
    module = _current_module()
    with module._tokens_lock:
        tokens = list(module._tokens)
    supplied_bytes = supplied.encode()
    return bool(supplied) and any(hmac.compare_digest(supplied_bytes, token.encode()) for token in tokens)


def attach_monitor(monitor: CCTVMonitor | None) -> None:
    global _monitor
    _monitor = monitor


def _current_module() -> Any:
    # Streamlit re-imports edited modules during development; always use the live copy.
    return sys.modules.get(__name__, sys.modules[__name__])


async def stream_endpoint(request: Any) -> Any:
    """Stream the live pictures of one camera for a few seconds (see the module docstring)."""
    from starlette.responses import Response, StreamingResponse

    no_store = {"Cache-Control": "no-store"}
    module = _current_module()
    if not module.token_valid(request.query_params.get("token", "")):
        return Response(status_code=403, headers=no_store)
    monitor = module._monitor
    feed = monitor.live_feed(request.path_params["camera_id"]) if monitor is not None else None
    if feed is None:
        return Response(status_code=404, headers=no_store)
    epoch, _, sequence_text = request.query_params.get("after", "").partition(":")
    sequence = int(sequence_text) if sequence_text.isdigit() else -1

    async def pictures():  # type: ignore[no-untyped-def]
        nonlocal epoch, sequence
        deadline = time.monotonic() + module.STREAM_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            # Waits of at most a second keep the feed marked as watched.
            for number, sent_at, jpeg in await feed.next_outputs(epoch, sequence, min(1.0, remaining)):
                yield FRAME_HEADER.pack(len(jpeg), number, sent_at * 1000.0) + jpeg
                epoch, sequence = feed.epoch, number

    headers = {
        **no_store,
        "X-Epoch": feed.epoch,
        # JPEGs do not compress; this also keeps Streamlit's gzip layer from buffering the stream.
        "Content-Encoding": "identity",
    }
    return StreamingResponse(pictures(), media_type="application/octet-stream", headers=headers)


def routes() -> list[Any]:
    from starlette.routing import Route

    return [Route(STREAM_ROUTE, stream_endpoint, methods=["GET"])]
