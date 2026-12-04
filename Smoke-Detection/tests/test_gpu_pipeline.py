"""GPU integration tests. They use the real checkpoints and need CUDA.

Point SMOKE_DETECTION_TEST_VIDEO at a clip with visible smoke and, optionally,
SMOKE_DETECTION_TEST_TRAFFIC_VIDEO at a clip with vehicles:

    $env:SMOKE_DETECTION_TEST_VIDEO = "D:\\clips\\smoke.mp4"
    python -m pytest tests -q
"""

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from backend.detection_pipeline import DetectionPipeline, DetectionSettings, configure_gpu_precision
from backend.smoke_confirmation import SmokeConfirmer
from backend.smoke_vehicle_match import SmokeVehicleMatcher
from backend.video_processor import VideoSession

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_VIDEO = os.environ.get("SMOKE_DETECTION_TEST_VIDEO")
TRAFFIC_VIDEO = os.environ.get("SMOKE_DETECTION_TEST_TRAFFIC_VIDEO")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def frames(path, count, step=1):
    capture = cv2.VideoCapture(path)
    out, index = [], 0
    while len(out) < count:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            out.append(frame)
        index += 1
    capture.release()
    return out


@pytest.fixture(scope="module")
def pipeline():
    p = DetectionPipeline(PROJECT_ROOT, DetectionSettings(precision="fp32"), device="cuda:0")
    p.load()
    return p


def test_fp32_turns_off_tf32(pipeline):
    conv = getattr(torch.backends.cudnn, "conv", None)
    if conv is not None and hasattr(conv, "fp32_precision"):
        assert conv.fp32_precision == "ieee"
    else:
        assert torch.backends.cudnn.allow_tf32 is False


def test_tf32_mode_can_be_selected_and_restored():
    configure_gpu_precision("tf32")
    conv = getattr(torch.backends.cudnn, "conv", None)
    if conv is not None and hasattr(conv, "fp32_precision"):
        assert conv.fp32_precision == "tf32"
    configure_gpu_precision("fp32")


@pytest.mark.skipif(not SMOKE_VIDEO, reason="set SMOKE_DETECTION_TEST_VIDEO")
def test_gpu_fp32_matches_cpu(pipeline):
    cpu = DetectionPipeline(PROJECT_ROOT, DetectionSettings(precision="fp32"), device="cpu")
    cpu.load()
    for frame in frames(SMOKE_VIDEO, 40, step=10):
        gpu_boxes = pipeline.detect_smoke(frame)
        cpu_boxes = cpu.detect_smoke(frame)
        assert len(gpu_boxes) == len(cpu_boxes)
        for g, c in zip(sorted(gpu_boxes, key=lambda d: d.xyxy), sorted(cpu_boxes, key=lambda d: d.xyxy)):
            assert abs(g.confidence - c.confidence) < 1e-3
            assert max(abs(a - b) for a, b in zip(g.xyxy, c.xyxy)) <= 1


@pytest.mark.skipif(not SMOKE_VIDEO, reason="set SMOKE_DETECTION_TEST_VIDEO")
def test_smoke_is_detected_and_confirmed(pipeline):
    confirmer = SmokeConfirmer(2, 3)
    confirmed = 0
    for frame in frames(SMOKE_VIDEO, 300, step=5):
        confirmed += len(confirmer.update(pipeline.detect_smoke(frame)))
    assert confirmed > 0


@pytest.mark.skipif(not TRAFFIC_VIDEO, reason="set SMOKE_DETECTION_TEST_TRAFFIC_VIDEO")
def test_vehicles_get_stable_track_ids(pipeline):
    tracker = pipeline.create_vehicle_tracker("botsort")
    ids = []
    for frame in frames(TRAFFIC_VIDEO, 400):
        ids.extend(vehicle.track_id for vehicle in tracker.update(frame))
    assert ids, "no vehicles were tracked"
    assert len(set(ids)) < len(ids) / 3, "track IDs should persist across frames"


@pytest.mark.skipif(not SMOKE_VIDEO, reason="set SMOKE_DETECTION_TEST_VIDEO")
def test_processed_video_is_browser_playable(pipeline):
    class NoColour:
        def classify(self, crop):
            raise RuntimeError("skip Florence-2 in this test")

    class NoPlates:
        def locate(self, frame, box):
            from backend.plate_reader import PlateResult
            return PlateResult("not_checked", None, None, "")

    data = Path(SMOKE_VIDEO).read_bytes()
    with VideoSession(data, Path(SMOKE_VIDEO).name) as session:
        result = session.process(
            pipeline, pipeline.create_vehicle_tracker(), SmokeVehicleMatcher(), NoColour(), NoPlates(),
            confirmer=SmokeConfirmer(2, 3),
        )
        assert result.frames_read > 0 and result.frames_analyzed > 0
        assert result.events, "expected smoke events in the smoke test clip"
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_name,pix_fmt",
             "-of", "csv=p=0", result.output_path],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            codec = probe.stdout.strip().split(",")[0]
            assert codec in {"h264", "vp8"}, f"browser cannot play {codec}"
        assert np.isfinite(result.fps)

        # Same clip with the live cooldown: one plume no longer becomes an event per frame.
        cooled = session.process(
            pipeline, pipeline.create_vehicle_tracker(), SmokeVehicleMatcher(), NoColour(), NoPlates(),
            confirmer=SmokeConfirmer(2, 3), event_cooldown_seconds=10.0,
        )
        assert 0 < len(cooled.events) < len(result.events)
        times = [event.timestamp_seconds for event in cooled.events if event.association_status == "unassociated"]
        assert all(later - earlier >= 10.0 for earlier, later in zip(times, times[1:]))
