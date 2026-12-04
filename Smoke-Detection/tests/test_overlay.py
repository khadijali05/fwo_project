from backend.detection_pipeline import Detection
from backend.overlay import AnalysisPoint, Overlay, interpolate_overlay, scale_overlay
from backend.tracking_id import TrackedVehicle


def car(track_id, x):
    return TrackedVehicle(track_id, "car", 0.9, (x, 100, x + 50, 140))


def smoke(x, score=0.7):
    return Detection("smoke", score, (x, 50, x + 40, 90))


def test_vehicle_moves_linearly_between_analyses():
    before = AnalysisPoint(10, Overlay(vehicles=(car(1, 0),)))
    after = AnalysisPoint(20, Overlay(vehicles=(car(1, 100),)))
    for position, expected_x in ((10, 0), (12, 20), (15, 50), (19, 90), (20, 100)):
        (vehicle,) = interpolate_overlay(before, after, position).vehicles
        assert vehicle.xyxy[0] == expected_x
        assert vehicle.track_id == 1


def test_tracks_seen_once_switch_at_the_midpoint():
    before = AnalysisPoint(0, Overlay(vehicles=(car(1, 0), car(2, 300))))
    after = AnalysisPoint(10, Overlay(vehicles=(car(1, 10), car(3, 500))))
    early = {v.track_id for v in interpolate_overlay(before, after, 4).vehicles}
    late = {v.track_id for v in interpolate_overlay(before, after, 6).vehicles}
    assert early == {1, 2}
    assert late == {1, 3}


def test_smoke_follows_overlap_and_keeps_its_confirmed_state():
    start, end = smoke(100), smoke(120)
    before = AnalysisPoint(0, Overlay(smoke=(start,), confirmed=(start,)))
    after = AnalysisPoint(4, Overlay(smoke=(end,), confirmed=()))
    first_half = interpolate_overlay(before, after, 1)
    assert first_half.smoke[0].xyxy[0] == 105
    assert first_half.confirmed == first_half.smoke  # nearer analysis had it confirmed
    second_half = interpolate_overlay(before, after, 3)
    assert second_half.smoke[0].xyxy[0] == 115
    assert second_half.confirmed == ()


def test_missing_analyses_hold_what_is_known():
    point = AnalysisPoint(5, Overlay(vehicles=(car(7, 40),)))
    assert interpolate_overlay(point, None, 9) == point.overlay
    assert interpolate_overlay(None, point, 1) == point.overlay
    assert interpolate_overlay(None, None, 1) == Overlay()


def test_scaling_keeps_confirmed_boxes_in_the_smoke_set():
    detection = smoke(200)
    scaled = scale_overlay(Overlay(vehicles=(car(1, 100),), smoke=(detection,), confirmed=(detection,)), 0.5)
    assert scaled.vehicles[0].xyxy == (50, 50, 75, 70)
    assert scaled.smoke[0].xyxy == (100, 25, 120, 45)
    assert scaled.confirmed[0] in set(scaled.smoke)
