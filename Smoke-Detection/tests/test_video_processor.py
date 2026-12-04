from pathlib import Path

import cv2
import numpy as np

from backend import video_processor
from backend.smoke_vehicle_match import SmokeVehicleMatcher
from backend.tracking_id import TrackedVehicle
from backend.video_processor import VideoSession


class FakePipeline:
    smoke_model = vehicle_model = object()

    def detect_smoke(self, frame):
        return ()


class MovingCarTracker:
    """Reports a car moving 10 px per frame; analyses happen every ``stride`` frames."""

    def __init__(self, stride):
        self.stride = stride
        self.calls = 0

    def reset(self):
        self.calls = 0

    def update(self, frame):
        x = 10 * self.calls * self.stride
        self.calls += 1
        return (TrackedVehicle(1, "car", 0.9, (x, 10, x + 20, 30)),)


def write_clip(path: Path, frames: int, fps: float = 25.0) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 64))
    for _ in range(frames):
        writer.write(np.zeros((64, 320, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def test_processed_video_boxes_are_interpolated_between_analyses(tmp_path, monkeypatch):
    drawn = []

    def record(frame, overlay):
        drawn.append(overlay)
        return frame

    monkeypatch.setattr(video_processor, "draw_overlay", record)
    data = write_clip(tmp_path / "clip.mp4", 28)
    with VideoSession(data, "clip.mp4") as session:
        result = session.process(
            FakePipeline(), MovingCarTracker(stride=5), SmokeVehicleMatcher(), None, None, analysis_fps=5.0
        )
    assert result.frames_read == 28
    assert len(drawn) == 28  # every frame written once, in order
    positions = [overlay.vehicles[0].xyxy[0] for overlay in drawn]
    last_analyzed = 25  # frames 0, 5, ..., 25 were analyzed
    assert positions[: last_analyzed + 1] == [10 * index for index in range(last_analyzed + 1)]
    assert positions[last_analyzed + 1:] == [10 * last_analyzed] * 2  # after the last analysis: held


def test_frames_are_not_held_in_memory_past_the_budget(tmp_path, monkeypatch):
    drawn = []

    def record(frame, overlay):
        drawn.append(overlay)
        return frame

    monkeypatch.setattr(video_processor, "draw_overlay", record)
    monkeypatch.setattr(video_processor, "PENDING_FRAMES_BYTES", 320 * 64 * 3)  # room for one frame
    data = write_clip(tmp_path / "clip.mp4", 12)
    with VideoSession(data, "clip.mp4") as session:
        result = session.process(
            FakePipeline(), MovingCarTracker(stride=5), SmokeVehicleMatcher(), None, None, analysis_fps=5.0
        )
    assert result.frames_read == 12
    positions = [overlay.vehicles[0].xyxy[0] for overlay in drawn]
    # Each frame is written as it is read, with the boxes of the analysis before it.
    assert positions == [0] * 5 + [50] * 5 + [100] * 2
