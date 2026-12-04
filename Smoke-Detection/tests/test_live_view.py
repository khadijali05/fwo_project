import asyncio
import heapq
import time
from types import SimpleNamespace

import numpy as np

from backend import live_view
from backend.live_view import LiveFeed
from backend.overlay import Overlay
from backend.tracking_id import TrackedVehicle

FPS = 25.0
FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)


def car_at(sequence):
    """The car moves 10 px to the right on every frame."""
    return TrackedVehicle(1, "car", 0.9, (10 * sequence, 500, 10 * sequence + 200, 700))


def simulate(feed, seconds, *, analysis_every=5, lag=0.1, watched=True, render_step=0.004, stall=None):
    """Run a camera on a synthetic clock: frames at 25 FPS, an analysis of every
    ``analysis_every``-th frame finishing ``lag`` seconds later, and the renderer
    polled every ``render_step`` seconds (not at all during ``stall``, a
    ``(start, end)`` pair). Returns ``(time, frame shown)`` per picture."""
    if watched:
        feed._last_viewer = float("inf")
    push = feed.new_connection()
    events = []
    for sequence in range(1, int(seconds * FPS) + 1):
        heapq.heappush(events, (sequence / FPS, 0, "frame", sequence))
        if sequence % analysis_every == 1:
            heapq.heappush(events, (sequence / FPS + lag, 1, "analysis", sequence))
    for step in range(1, int(seconds / render_step) + 1):
        if stall is None or not stall[0] <= step * render_step < stall[1]:
            heapq.heappush(events, (step * render_step, 2, "render", None))
    shown = []
    while events:
        now, _, kind, sequence = heapq.heappop(events)
        if kind == "frame":
            push(sequence, FRAME, now)
        elif kind == "analysis":
            feed.add_analysis(sequence, Overlay(vehicles=(car_at(sequence),)), finished_at=now)
        else:
            while True:  # like run_renderer: render again at once while frames are due
                before = feed._output_sequence
                wait = feed.render_due(now)
                if feed._output_sequence != before:
                    shown.append((now, feed._last_shown))
                if wait > 0:
                    break
    return shown


def capture_drawn(monkeypatch):
    drawn = []

    def record(image, overlay):
        drawn.append(overlay)
        return image

    monkeypatch.setattr(live_view, "draw_overlay", record)
    return drawn


def test_every_frame_is_shown_at_camera_pace_with_aligned_boxes(monkeypatch):
    drawn = capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=5 / FPS)
    shown = simulate(feed, 6.0)
    sequences = [sequence for _, sequence in shown]
    steady = sequences[10:]
    assert steady == list(range(steady[0], steady[0] + len(steady)))  # no frame skipped or repeated
    gaps = np.diff([at for at, _ in shown[10:]])
    assert abs(gaps.mean() - 1 / FPS) < 0.002 and gaps.max() < 1 / FPS + 0.01  # even pacing
    # Display frames are 960 wide (half of 1920). Every box sits where the car is on
    # that frame, not where it was at the previous analysis.
    for overlay, sequence in list(zip(drawn, sequences))[10:]:
        assert overlay.vehicles[0].xyxy[0] == round(10 * sequence * 0.5)


def test_without_viewers_only_the_preview_rate_is_rendered(monkeypatch):
    capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=5 / FPS, idle_fps=2.0)
    shown = simulate(feed, 6.0, watched=False)
    rate = (len(shown) - 1) / (shown[-1][0] - shown[0][0])
    assert 1.5 <= rate <= 2.6
    assert len(feed._frames) < 15  # unwatched frames are not all kept


def test_a_briefly_stalled_renderer_catches_up_without_skipping_frames(monkeypatch):
    capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=5 / FPS)
    sequences = [sequence for _, sequence in simulate(feed, 6.0, stall=(3.0, 3.15))][10:]
    assert sequences == list(range(sequences[0], sequences[0] + len(sequences)))


def test_a_long_stall_skips_ahead_instead_of_staying_behind(monkeypatch):
    capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=5 / FPS)
    shown = simulate(feed, 6.0, stall=(3.0, 4.0))
    resumed_at, first = next((at, sequence) for at, sequence in shown if at >= 4.0)
    assert resumed_at - first / FPS <= feed.delay + live_view.CATCH_UP_SECONDS + 0.05


def test_delay_adapts_to_slow_analysis(monkeypatch):
    capture_drawn(monkeypatch)
    quick = LiveFeed(analysis_interval=5 / FPS)
    simulate(quick, 4.0, lag=0.05)
    slow = LiveFeed(analysis_interval=5 / FPS)
    simulate(slow, 4.0, lag=0.6)
    assert slow.delay > quick.delay
    assert 0.75 <= slow.delay <= live_view.MAX_DELAY_SECONDS  # 0.2 s between analyses + 0.6 s lag


def test_late_frames_from_a_replaced_connection_are_ignored():
    feed = LiveFeed(analysis_interval=0.2)
    old_push = feed.new_connection()
    feed.new_connection()
    old_push(1, FRAME, 0.0)
    assert not feed._frames


def test_clear_removes_the_last_picture(monkeypatch):
    capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=0.2)
    simulate(feed, 2.0)
    assert feed.latest_jpeg() is not None
    feed.clear()
    assert feed.latest_jpeg() is None


class FakeMonitor:
    def __init__(self, feed):
        self.feed = feed

    def live_feed(self, camera_id):
        return self.feed if camera_id == "cam" else None


def request(camera_id="cam", **query):
    return SimpleNamespace(path_params={"camera_id": camera_id}, query_params=query)


def read_stream(token, after="", new_pictures=()):
    """Read one stream response while ``new_pictures`` are published; returns (response, pictures)."""

    async def run():
        response = await live_view.stream_endpoint(request(token=token, after=after))
        if response.status_code != 200:
            return response, []

        async def publish():
            for sent_at in new_pictures:
                await asyncio.sleep(0.02)
                feed = live_view._monitor.feed
                feed._publish(feed._generation, sent_at, b"\xff\xd8picture")

        publisher = asyncio.ensure_future(publish())
        data = b"".join([chunk async for chunk in response.body_iterator])
        await publisher
        pictures = []
        while data:
            size, number, sent_at_ms = live_view.FRAME_HEADER.unpack_from(data)
            start = live_view.FRAME_HEADER.size
            pictures.append((number, sent_at_ms, data[start:start + size]))
            data = data[start + size:]
        return response, pictures

    return asyncio.run(run())


def test_stream_requires_the_token_and_sends_each_new_picture_once(monkeypatch):
    capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=0.2)
    simulate(feed, 2.0)
    monkeypatch.setattr(live_view, "_monitor", FakeMonitor(feed))
    monkeypatch.setattr(live_view, "STREAM_SECONDS", 0.3)
    token = live_view.issue_token()

    assert read_stream("wrong")[0].status_code == 403
    assert read_stream("")[0].status_code == 403
    assert asyncio.run(live_view.stream_endpoint(request("other", token=token))).status_code == 404

    newest = feed._output_sequence
    response, pictures = read_stream(token, new_pictures=(10.0, 10.04, 10.08))
    assert response.headers["X-Epoch"] == feed.epoch
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Content-Encoding"] == "identity"  # never gzipped or buffered
    # A new viewer starts at the newest picture, then gets every new one as it is published.
    assert [number for number, _, _ in pictures] == [newest, newest + 1, newest + 2, newest + 3]
    assert pictures[0][2][:2] == b"\xff\xd8"
    assert [sent_at for _, sent_at, _ in pictures[1:]] == [10000.0, 10040.0, 10080.0]

    # A browser that reconnects continues after the last picture it got: nothing missed or repeated.
    _, resumed = read_stream(token, after=f"{feed.epoch}:{newest + 1}", new_pictures=(10.12,))
    assert [number for number, _, _ in resumed] == [newest + 2, newest + 3, newest + 4]
    # A marker from an earlier server run starts again at the newest picture.
    _, fresh = read_stream(token, after="old:999999")
    assert [number for number, _, _ in fresh] == [newest + 4]

    # Signing out revokes the session's token; other sessions keep theirs.
    other = live_view.issue_token()
    live_view.revoke_token(token)
    assert read_stream(token)[0].status_code == 403
    assert read_stream(other)[0].status_code == 200


def test_stream_marks_the_feed_as_watched(monkeypatch):
    capture_drawn(monkeypatch)
    feed = LiveFeed(analysis_interval=0.2)
    simulate(feed, 1.0, watched=False)
    monkeypatch.setattr(live_view, "_monitor", FakeMonitor(feed))
    monkeypatch.setattr(live_view, "STREAM_SECONDS", 0.05)
    read_stream(live_view.issue_token())
    assert time.monotonic() - feed._last_viewer < live_view.VIEWER_TIMEOUT_SECONDS
