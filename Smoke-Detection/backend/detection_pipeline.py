"""Frame-level inference using the project's smoke and vehicle checkpoints."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from ultralytics import YOLO

if TYPE_CHECKING:
    from .tracking_id import VehicleTracker


VEHICLE_LABELS = {"car", "motorcycle", "bus", "truck"}

# How float32 maths runs on the GPU:
#   fp32 - strict IEEE float32. Closest match to CPU results. Default.
#   tf32 - float32 range with a 10-bit mantissa on tensor cores (RTX 30xx and newer).
#          PyTorch enables this for convolutions by default, which is one reason
#          GPU scores differ slightly from CPU scores.
#   fp16 - half precision. Fastest, largest drift from CPU results.
PRECISIONS = ("fp32", "tf32", "fp16")


class ModelLoadError(RuntimeError):
    """Raised when a configured checkpoint cannot be loaded or validated."""


def configure_gpu_precision(precision: str) -> None:
    """Apply one float32 policy to every PyTorch model in this process.

    PyTorch silently runs cuDNN convolutions in TF32 on modern NVIDIA GPUs. TF32
    keeps float32 range but rounds the mantissa to 10 bits, so detections close
    to the confidence threshold can flip between CPU and GPU. ``fp32`` turns
    that off so the GPU computes the same way the CPU does.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}; received {precision!r}.")
    mode = "tf32" if precision == "tf32" else "ieee"
    conv_backend = getattr(torch.backends.cudnn, "conv", None)
    if conv_backend is not None and hasattr(conv_backend, "fp32_precision"):
        conv_backend.fp32_precision = mode
        torch.backends.cuda.matmul.fp32_precision = mode
    else:  # PyTorch releases before the fp32_precision API.
        torch.backends.cudnn.allow_tf32 = mode == "tf32"
        torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"


@dataclass(frozen=True)
class DetectionSettings:
    smoke_confidence: float = 0.50
    vehicle_confidence: float = 0.25
    iou_threshold: float = 0.60
    image_size: int = 640
    precision: str = "fp32"

    def __post_init__(self) -> None:
        for name in ("smoke_confidence", "vehicle_confidence", "iou_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1; received {value}.")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32 pixels.")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}; received {self.precision!r}.")


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class FrameDetections:
    smoke: tuple[Detection, ...]
    vehicles: tuple[Detection, ...]


class DetectionPipeline:
    """Loads the existing checkpoints once and runs both detectors per frame.

    Ultralytics predictors keep per-call state, so one model instance must not
    run two frames at the same time. Every model call made through this class
    (and through trackers it creates) holds ``self.lock``. Live cameras and the
    Video testing page can therefore share the loaded models safely.
    """

    def __init__(
        self,
        project_root: str | Path,
        settings: DetectionSettings | None = None,
        device: str | int | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.settings = settings or DetectionSettings()
        self.device = device
        self.smoke_model: YOLO | None = None
        self.vehicle_model: YOLO | None = None
        self.lock = threading.RLock()
        self._smoke_class_ids: list[int] = []
        self._vehicle_class_ids: list[int] = []

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def half(self) -> bool:
        return self.settings.precision == "fp16"

    def predict_options(self) -> dict[str, Any]:
        """Keyword arguments shared by every detector call, so all paths match."""
        return {
            "imgsz": self.settings.image_size,
            "device": self.device,
            # ``quantize`` replaced ``half`` in Ultralytics 8.4. 32 = float32, 16 = float16.
            "quantize": 16 if self.half else 32,
            "verbose": False,
        }

    def load(self) -> None:
        """Load and validate both local YOLO checkpoints."""
        with self.lock:
            if self.smoke_model is not None and self.vehicle_model is not None:
                return
            smoke_path = self.models_dir / "smoke_detector.pt"
            vehicle_path = self.models_dir / "vehicle_detector.pt"
            for path in (smoke_path, vehicle_path):
                if not path.is_file():
                    raise ModelLoadError(f"Required model checkpoint is missing: {path}")

            configure_gpu_precision(self.settings.precision)
            try:
                smoke_model = YOLO(str(smoke_path))
                vehicle_model = YOLO(str(vehicle_path))
            except Exception as exc:
                raise ModelLoadError(f"Could not load a YOLO checkpoint: {exc}") from exc

            smoke_names = self._names(smoke_model)
            smoke_class_ids = [
                class_id for class_id, label in smoke_names.items() if label.lower() == "smoke"
            ]
            if not smoke_class_ids:
                raise ModelLoadError(
                    "smoke_detector.pt does not expose the expected 'smoke' class. "
                    f"Checkpoint classes: {list(smoke_names.values())}"
                )

            vehicle_names = self._names(vehicle_model)
            vehicle_class_ids = [
                class_id for class_id, label in vehicle_names.items() if label.lower() in VEHICLE_LABELS
            ]
            if not vehicle_class_ids:
                raise ModelLoadError(
                    "vehicle_detector.pt does not contain a supported vehicle class "
                    f"({', '.join(sorted(VEHICLE_LABELS))})."
                )

            self._smoke_class_ids = smoke_class_ids
            self._vehicle_class_ids = vehicle_class_ids
            self.smoke_model = smoke_model
            self.vehicle_model = vehicle_model

    @staticmethod
    def _names(model: YOLO) -> dict[int, str]:
        names: Any = model.names
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        return {index: str(value) for index, value in enumerate(names)}

    def create_vehicle_tracker(self, algorithm: str = "botsort") -> VehicleTracker:
        """Create independent tracker state that reuses the loaded vehicle model."""
        from .tracking_id import VehicleTracker

        if self.vehicle_model is None:
            raise RuntimeError("Detection models are not loaded. Call load() first.")
        return VehicleTracker(
            self.vehicle_model,
            tracker=algorithm,
            confidence=self.settings.vehicle_confidence,
            iou_threshold=self.settings.iou_threshold,
            image_size=self.settings.image_size,
            half=self.half,
            device=self.device,
            lock=self.lock,
        )

    def process_frame(self, frame_bgr: np.ndarray) -> FrameDetections:
        """Run smoke and vehicle detection on one OpenCV BGR frame."""
        if self.smoke_model is None or self.vehicle_model is None:
            raise RuntimeError("Detection models are not loaded. Call load() first.")
        self._validate_frame(frame_bgr)
        with self.lock:
            smoke_detections = self.detect_smoke(frame_bgr)
            vehicle_results = self.vehicle_model.predict(
                source=frame_bgr,
                conf=self.settings.vehicle_confidence,
                iou=self.settings.iou_threshold,
                classes=self._vehicle_class_ids,
                **self.predict_options(),
            )

        return FrameDetections(
            smoke=smoke_detections,
            vehicles=self._convert_results(vehicle_results, self._names(self.vehicle_model)),
        )

    def detect_smoke(self, frame_bgr: np.ndarray) -> tuple[Detection, ...]:
        """Run only the smoke detector, for use alongside tracked vehicle inference."""
        if self.smoke_model is None:
            raise RuntimeError("Smoke model is not loaded. Call load() first.")
        self._validate_frame(frame_bgr)
        with self.lock:
            results = self.smoke_model.predict(
                source=frame_bgr,
                conf=self.settings.smoke_confidence,
                iou=self.settings.iou_threshold,
                classes=self._smoke_class_ids,
                **self.predict_options(),
            )
        return self._convert_results(results, self._names(self.smoke_model))

    @staticmethod
    def _validate_frame(frame_bgr: np.ndarray) -> None:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a color image as a three-channel OpenCV BGR frame.")
        if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
            raise ValueError("Cannot process an empty video frame.")

    @staticmethod
    def _convert_results(results: list[Any], names: dict[int, str]) -> tuple[Detection, ...]:
        if not results or results[0].boxes is None:
            return ()

        converted: list[Detection] = []
        for box in results[0].boxes:
            class_id = int(box.cls.item())
            xyxy = tuple(int(round(value)) for value in box.xyxy[0].tolist())
            converted.append(
                Detection(
                    label=names.get(class_id, f"class_{class_id}"),
                    confidence=float(box.conf.item()),
                    xyxy=xyxy,  # type: ignore[arg-type]
                )
            )
        return tuple(converted)
