"""Temporal confirmation: report smoke only when it persists across analyzed frames."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from .detection_pipeline import Detection


def overlap_of_smaller(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection divided by the smaller box's area.

    Smoke plumes grow and drift, so IoU between consecutive boxes is often low
    even for the same plume. Measuring against the smaller box tolerates that.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    smaller = min(max(0, ax2 - ax1) * max(0, ay2 - ay1), max(0, bx2 - bx1) * max(0, by2 - by1))
    return (inter_w * inter_h) / smaller if smaller > 0 else 0.0


class SmokeConfirmer:
    """Confirm a smoke box once it appears in ``min_hits`` of the last ``window`` analyzed frames.

    Most false alarms last a single analyzed frame: a reflection, headlight
    glare, a brief compression artefact. Exhaust smoke from a vehicle stays
    visible for longer. At 5 analyzed frames per second, the default 2-of-3
    rule adds at most 0.4 s before an event and removes one-frame flickers.
    ``min_hits=1`` turns confirmation off.
    """

    def __init__(self, min_hits: int = 2, window: int = 3, min_overlap: float = 0.30) -> None:
        if window < 1:
            raise ValueError("window must be at least 1.")
        if not 1 <= min_hits <= window:
            raise ValueError("min_hits must be between 1 and window.")
        if not 0.0 < min_overlap <= 1.0:
            raise ValueError("min_overlap must be greater than 0 and at most 1.")
        self.min_hits = min_hits
        self.window = window
        self.min_overlap = min_overlap
        self._history: deque[tuple[Detection, ...]] = deque(maxlen=max(0, window - 1))

    def update(self, detections: Sequence[Detection]) -> tuple[Detection, ...]:
        """Add one analyzed frame and return the detections that are confirmed."""
        current = tuple(detections)
        confirmed = tuple(
            detection for detection in current
            if 1 + sum(
                any(overlap_of_smaller(detection.xyxy, past.xyxy) >= self.min_overlap for past in frame)
                for frame in self._history
            ) >= self.min_hits
        )
        if self._history.maxlen:
            self._history.append(current)
        return confirmed

    def skip(self) -> None:
        """Record an analyzed frame that was not run through the detector."""
        if self._history.maxlen:
            self._history.append(())

    def reset(self) -> None:
        self._history.clear()
