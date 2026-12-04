"""Compare smoke detections on CPU and GPU, frame by frame.

Run this on the clips where CPU and GPU disagree. It runs the same frames
through the smoke model in several numeric modes and reports where the
detections differ and by how much the confidence scores move.

    python tools/compare_devices.py path/to/video.mp4
    python tools/compare_devices.py path/to/frames_folder --frames 200 --conf 0.5
    python tools/compare_devices.py clip.mp4 --save-diffs diffs/

Modes:
    cpu       float32 on the CPU (reference)
    gpu-fp32  strict float32 on the GPU (the application default)
    gpu-tf32  PyTorch's default GPU mode: convolutions use TF32 tensor cores
    gpu-fp16  half precision
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO  # noqa: E402

from backend.detection_pipeline import configure_gpu_precision  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODES = {
    "cpu": ("cpu", "fp32"),
    "gpu-fp32": ("cuda:0", "fp32"),
    "gpu-tf32": ("cuda:0", "tf32"),
    "gpu-fp16": ("cuda:0", "fp16"),
}


@dataclass
class ModeResult:
    boxes: list[np.ndarray] = field(default_factory=list)  # per frame: N x 5 (x1, y1, x2, y2, conf)
    seconds: list[float] = field(default_factory=list)


def load_frames(source: Path, limit: int) -> list[np.ndarray]:
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        step = max(1, len(paths) // limit) if limit else 1
        frames = [cv2.imread(str(p)) for p in paths[::step][:limit or None]]
        return [f for f in frames if f is not None]
    if source.suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(str(source))
        return [frame] if frame is not None else []
    capture = cv2.VideoCapture(str(source))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, total // limit) if limit and total else 1
    frames: list[np.ndarray] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            frames.append(frame)
            if limit and len(frames) >= limit:
                break
        index += 1
    capture.release()
    return frames


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def run_mode(model_path: Path, device: str, precision: str, frames: list[np.ndarray], args) -> ModeResult:
    if device.startswith("cuda"):
        configure_gpu_precision(precision)
    # A fresh model per mode: Ultralytics fixes device and precision on the first call.
    model = YOLO(str(model_path))
    options = dict(conf=args.floor, iou=args.iou, imgsz=args.imgsz, device=device,
                   quantize=16 if precision == "fp16" else 32, verbose=False)
    model.predict(frames[0], **options)  # warm-up
    result = ModeResult()
    for frame in frames:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        prediction = model.predict(frame, **options)[0]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        result.seconds.append(time.perf_counter() - started)
        if prediction.boxes is None or len(prediction.boxes) == 0:
            result.boxes.append(np.zeros((0, 5), dtype=np.float32))
        else:
            xyxy = prediction.boxes.xyxy.float().cpu().numpy()
            conf = prediction.boxes.conf.float().cpu().numpy()[:, None]
            result.boxes.append(np.hstack([xyxy, conf]))
    return result


def compare(reference: ModeResult, other: ModeResult, threshold: float) -> dict[str, float]:
    flips, extra, missing = 0, 0, 0
    deltas: list[float] = []
    nonfinite = 0
    for ref, cur in zip(reference.boxes, other.boxes):
        if not np.all(np.isfinite(cur)):
            nonfinite += 1
        ref_hit = ref[ref[:, 4] >= threshold]
        cur_hit = cur[cur[:, 4] >= threshold]
        if (len(ref_hit) > 0) != (len(cur_hit) > 0):
            flips += 1
        used: set[int] = set()
        for box in ref:
            best, best_j = 0.0, -1
            for j, candidate in enumerate(cur):
                if j in used:
                    continue
                overlap = iou(box, candidate)
                if overlap > best:
                    best, best_j = overlap, j
            if best >= 0.5:
                used.add(best_j)
                deltas.append(abs(float(box[4]) - float(cur[best_j][4])))
        extra += sum(
            1 for c in cur_hit if not any(iou(c, r) >= 0.5 for r in ref_hit)
        )
        missing += sum(
            1 for r in ref_hit if not any(iou(r, c) >= 0.5 for c in cur_hit)
        )
    return {
        "presence_flips": flips,
        "extra_boxes": extra,
        "missing_boxes": missing,
        "mean_conf_delta": statistics.fmean(deltas) if deltas else 0.0,
        "max_conf_delta": max(deltas) if deltas else 0.0,
        "nonfinite_frames": nonfinite,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Video file, image, or folder of images")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "smoke_detector.pt")
    parser.add_argument("--frames", type=int, default=120, help="Frames to sample (0 = all)")
    parser.add_argument("--conf", type=float, default=0.50, help="Detection threshold used by the app")
    parser.add_argument("--floor", type=float, default=0.05, help="Lowest score kept for score comparison")
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--modes", default="cpu,gpu-fp32,gpu-tf32,gpu-fp16")
    parser.add_argument("--save-diffs", type=Path, help="Save frames whose detections differ from the CPU")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        parser.error(f"Unknown mode(s): {', '.join(unknown)}. Choose from {', '.join(MODES)}.")
    if any(MODES[m][0].startswith("cuda") for m in modes) and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment.")
    if "cpu" not in modes:
        modes.insert(0, "cpu")

    frames = load_frames(args.source, args.frames)
    if not frames:
        parser.error(f"No readable frames in {args.source}.")
    print(f"{len(frames)} frame(s) from {args.source} · threshold {args.conf:.2f} · imgsz {args.imgsz}")

    results = {mode: run_mode(args.model, *MODES[mode], frames, args) for mode in modes}
    reference = results["cpu"]
    hits = lambda r: sum(1 for b in r.boxes if np.any(b[:, 4] >= args.conf))  # noqa: E731

    header = f"{'mode':<10}{'ms/frame':>10}{'frames w/ smoke':>17}{'flips vs CPU':>14}{'extra':>7}{'missing':>9}{'mean |Δconf|':>14}{'max |Δconf|':>13}{'NaN/inf':>9}"
    print(header)
    print("-" * len(header))
    for mode in modes:
        result = results[mode]
        stats = compare(reference, result, args.conf)
        print(
            f"{mode:<10}{statistics.median(result.seconds) * 1000:>10.1f}{hits(result):>17}"
            f"{stats['presence_flips']:>14}{stats['extra_boxes']:>7}{stats['missing_boxes']:>9}"
            f"{stats['mean_conf_delta']:>14.5f}{stats['max_conf_delta']:>13.5f}{stats['nonfinite_frames']:>9}"
        )

    if args.save_diffs:
        args.save_diffs.mkdir(parents=True, exist_ok=True)
        saved = 0
        for index, frame in enumerate(frames):
            ref_hit = reference.boxes[index][reference.boxes[index][:, 4] >= args.conf]
            for mode in modes[1:]:
                cur = results[mode].boxes[index]
                cur_hit = cur[cur[:, 4] >= args.conf]
                if len(ref_hit) == len(cur_hit) and all(any(iou(r, c) >= 0.5 for c in cur_hit) for r in ref_hit):
                    continue
                canvas = frame.copy()
                for box in ref_hit:
                    cv2.rectangle(canvas, tuple(map(int, box[:2])), tuple(map(int, box[2:4])), (0, 255, 0), 2)
                    cv2.putText(canvas, f"cpu {box[4]:.2f}", (int(box[0]), int(box[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                for box in cur_hit:
                    cv2.rectangle(canvas, tuple(map(int, box[:2])), tuple(map(int, box[2:4])), (0, 0, 255), 2)
                    cv2.putText(canvas, f"{mode} {box[4]:.2f}", (int(box[0]), int(box[3]) + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imwrite(str(args.save_diffs / f"frame{index:05d}_{mode}.jpg"), canvas)
                saved += 1
        print(f"Saved {saved} differing frame(s) to {args.save_diffs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
