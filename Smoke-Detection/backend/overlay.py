"""Detection boxes for display: drawing, scaling, and interpolation between analyzed frames.

The AI analyzes only some frames (about ``analysis_fps`` per second). Frames in
between still need boxes. Reusing the last result makes boxes trail behind
moving vehicles, so boxes are interpolated between the analyzed frame before
and the analyzed frame after: vehicles by track ID, smoke by overlap.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import cv2
import numpy as np

from .detection_pipeline import Detection
from .tracking_id import TrackedVehicle


VEHICLE_BOX_COLOUR = (220, 150, 40)    # BGR: blue
SMOKE_BOX_COLOUR = (40, 60, 230)       # BGR: red, confirmed smoke
PENDING_SMOKE_COLOUR = (40, 170, 240)  # BGR: amber, seen once and awaiting confirmation

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Overlay:
    """Boxes to draw on one frame. ``confirmed`` is the subset of ``smoke`` that passed confirmation."""

    vehicles: tuple[TrackedVehicle, ...] = ()
    smoke: tuple[Detection, ...] = ()
    confirmed: tuple[Detection, ...] = ()


EMPTY_OVERLAY = Overlay()


@dataclass(frozen=True)
class AnalysisPoint:
    """The boxes found on one analyzed frame. ``position`` is that frame's number."""

    position: int
    overlay: Overlay


def draw_detections(
    frame: np.ndarray,
    vehicles: Sequence[TrackedVehicle],
    smoke: Sequence[Detection],
    confirmed: Sequence[Detection] | None = None,
) -> np.ndarray:
    """Return a copy of ``frame`` with vehicle and smoke boxes drawn on it."""
    output = frame.copy()
    confirmed_set = set(smoke if confirmed is None else confirmed)
    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle.xyxy
        cv2.rectangle(output, (x1, y1), (x2, y2), VEHICLE_BOX_COLOUR, 2)
        cv2.putText(output, f"{vehicle.label} | ID {vehicle.track_id}", (x1, max(18, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, VEHICLE_BOX_COLOUR, 2, cv2.LINE_AA)
    for detection in smoke:
        x1, y1, x2, y2 = detection.xyxy
        is_confirmed = detection in confirmed_set
        colour = SMOKE_BOX_COLOUR if is_confirmed else PENDING_SMOKE_COLOUR
        label = f"Smoke {detection.confidence:.2f}" if is_confirmed else f"Smoke? {detection.confidence:.2f}"
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, 2 if is_confirmed else 1)
        cv2.putText(output, label, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)
    return output


def draw_overlay(frame: np.ndarray, overlay: Overlay) -> np.ndarray:
    return draw_detections(frame, overlay.vehicles, overlay.smoke, overlay.confirmed)


def _lerp_box(start: Box, end: Box, weight: float) -> Box:
    return tuple(int(round(a + (b - a) * weight)) for a, b in zip(start, end))  # type: ignore[return-value]


def _overlap(a: Box, b: Box) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _pair_smoke(
    earlier: Sequence[Detection], later: Sequence[Detection], min_overlap: float = 0.1
) -> list[tuple[Detection, Detection]]:
    """Greedily pair smoke boxes that overlap between two analyzed frames."""
    candidates = sorted(
        ((_overlap(a.xyxy, b.xyxy), i, j) for i, a in enumerate(earlier) for j, b in enumerate(later)),
        reverse=True,
    )
    used_earlier: set[int] = set()
    used_later: set[int] = set()
    pairs = []
    for overlap, i, j in candidates:
        if overlap < min_overlap:
            break
        if i in used_earlier or j in used_later:
            continue
        used_earlier.add(i)
        used_later.add(j)
        pairs.append((earlier[i], later[j]))
    return pairs


def interpolate_overlay(before: AnalysisPoint | None, after: AnalysisPoint | None, position: int) -> Overlay:
    """Boxes for frame ``position`` from the analyzed frames around it.

    A vehicle seen in both analyses moves linearly between its two boxes. A box
    seen in only one of them is shown on the half of the gap nearest to that
    analysis. Labels, scores, and the confirmed state come from the nearer one.
    """
    if before is None:
        return after.overlay if after is not None else EMPTY_OVERLAY
    if after is None or after.position <= before.position:
        return before.overlay
    span = after.position - before.position
    weight = min(1.0, max(0.0, (position - before.position) / span))
    use_after = weight >= 0.5
    nearest = after.overlay if use_after else before.overlay

    later_vehicles = {vehicle.track_id: vehicle for vehicle in after.overlay.vehicles}
    earlier_ids = set()
    vehicles: list[TrackedVehicle] = []
    for vehicle in before.overlay.vehicles:
        earlier_ids.add(vehicle.track_id)
        later = later_vehicles.get(vehicle.track_id)
        if later is not None:
            source = later if use_after else vehicle
            vehicles.append(replace(source, xyxy=_lerp_box(vehicle.xyxy, later.xyxy, weight)))
        elif not use_after:
            vehicles.append(vehicle)
    if use_after:
        vehicles.extend(vehicle for vehicle in after.overlay.vehicles if vehicle.track_id not in earlier_ids)

    nearest_confirmed = set(nearest.confirmed)
    smoke: list[Detection] = []
    confirmed: list[Detection] = []
    paired_nearest = set()
    for earlier, later in _pair_smoke(before.overlay.smoke, after.overlay.smoke):
        source = later if use_after else earlier
        paired_nearest.add(source)
        moved = replace(source, xyxy=_lerp_box(earlier.xyxy, later.xyxy, weight))
        smoke.append(moved)
        if source in nearest_confirmed:
            confirmed.append(moved)
    for detection in nearest.smoke:
        if detection not in paired_nearest:
            smoke.append(detection)
            if detection in nearest_confirmed:
                confirmed.append(detection)
    return Overlay(tuple(vehicles), tuple(smoke), tuple(confirmed))


def scale_overlay(overlay: Overlay, factor: float) -> Overlay:
    """Scale every box, for drawing on a resized frame."""
    if factor == 1.0:
        return overlay

    def scale(box: Box) -> Box:
        return tuple(int(round(value * factor)) for value in box)  # type: ignore[return-value]

    smoke = {detection: replace(detection, xyxy=scale(detection.xyxy)) for detection in overlay.smoke}
    for detection in overlay.confirmed:
        smoke.setdefault(detection, replace(detection, xyxy=scale(detection.xyxy)))
    return Overlay(
        tuple(replace(vehicle, xyxy=scale(vehicle.xyxy)) for vehicle in overlay.vehicles),
        tuple(smoke[detection] for detection in overlay.smoke),
        tuple(smoke[detection] for detection in overlay.confirmed),
    )
