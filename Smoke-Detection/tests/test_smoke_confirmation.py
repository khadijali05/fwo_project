import pytest

from backend.detection_pipeline import Detection
from backend.smoke_confirmation import SmokeConfirmer, overlap_of_smaller


def smoke(x1, y1, x2, y2, conf=0.8):
    return Detection("smoke", conf, (x1, y1, x2, y2))


def test_single_frame_flicker_is_not_confirmed():
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    assert confirmer.update([smoke(100, 100, 200, 200)]) == ()
    assert confirmer.update([]) == ()
    assert confirmer.update([]) == ()


def test_persistent_smoke_is_confirmed_on_second_hit():
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    first = smoke(100, 100, 200, 200)
    second = smoke(110, 105, 215, 210)
    assert confirmer.update([first]) == ()
    assert confirmer.update([second]) == (second,)


def test_hit_may_skip_one_frame_within_window():
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    confirmer.update([smoke(100, 100, 200, 200)])
    confirmer.update([])
    again = smoke(105, 100, 205, 200)
    assert confirmer.update([again]) == (again,)


def test_hit_outside_window_does_not_count():
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    confirmer.update([smoke(100, 100, 200, 200)])
    confirmer.update([])
    confirmer.update([])
    assert confirmer.update([smoke(100, 100, 200, 200)]) == ()


def test_growing_plume_counts_as_same_smoke():
    # IoU here is only 0.25, but the small box lies inside the large one.
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    confirmer.update([smoke(100, 100, 150, 150)])
    grown = smoke(100, 100, 200, 200)
    assert confirmer.update([grown]) == (grown,)


def test_smoke_elsewhere_is_not_confirmed():
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    confirmer.update([smoke(0, 0, 50, 50)])
    assert confirmer.update([smoke(400, 400, 450, 450)]) == ()


def test_min_hits_one_disables_confirmation():
    confirmer = SmokeConfirmer(min_hits=1, window=1)
    detection = smoke(1, 1, 10, 10)
    assert confirmer.update([detection]) == (detection,)


def test_reset_clears_history():
    confirmer = SmokeConfirmer(min_hits=2, window=3)
    confirmer.update([smoke(100, 100, 200, 200)])
    confirmer.reset()
    assert confirmer.update([smoke(100, 100, 200, 200)]) == ()


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        SmokeConfirmer(min_hits=4, window=3)
    with pytest.raises(ValueError):
        SmokeConfirmer(min_hits=0, window=3)


def test_overlap_of_smaller():
    assert overlap_of_smaller((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert overlap_of_smaller((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert overlap_of_smaller((0, 0, 10, 10), (0, 0, 100, 100)) == 1.0
    assert overlap_of_smaller((0, 0, 0, 0), (0, 0, 10, 10)) == 0.0
