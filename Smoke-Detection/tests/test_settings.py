import pytest

from backend.settings import ApplicationSettings, SettingsError


def test_defaults_use_strict_fp32_and_two_of_three_confirmation(monkeypatch):
    for name in ("SMOKE_DETECTION_PRECISION", "SMOKE_DETECTION_CONFIRM_HITS", "SMOKE_DETECTION_CONFIRM_WINDOW"):
        monkeypatch.delenv(name, raising=False)
    settings = ApplicationSettings.from_environment()
    assert settings.precision == "fp32"
    assert (settings.confirm_hits, settings.confirm_window) == (2, 3)
    assert settings.detection_settings().precision == "fp32"


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("SMOKE_DETECTION_PRECISION", "FP16")
    monkeypatch.setenv("SMOKE_DETECTION_CONFIRM_HITS", "3")
    monkeypatch.setenv("SMOKE_DETECTION_CONFIRM_WINDOW", "5")
    settings = ApplicationSettings.from_environment()
    assert settings.precision == "fp16"
    assert (settings.confirm_hits, settings.confirm_window) == (3, 5)


@pytest.mark.parametrize("kwargs", [
    {"precision": "fp8"},
    {"confirm_hits": 4, "confirm_window": 3},
    {"confirm_hits": 0},
    {"device": "cpu"},
])
def test_invalid_values_are_rejected(kwargs):
    with pytest.raises((SettingsError, ValueError)):
        ApplicationSettings(**kwargs)


@pytest.mark.parametrize("env, expected", [
    ({"SMOKE_DETECTION_CONFIRM_WINDOW": "1"}, (1, 1)),  # confirmation off
    ({"SMOKE_DETECTION_CONFIRM_WINDOW": "5"}, (2, 5)),
    ({"SMOKE_DETECTION_CONFIRM_HITS": "4"}, (4, 4)),
    ({"SMOKE_DETECTION_CONFIRM_HITS": "1"}, (1, 3)),
])
def test_setting_one_confirmation_value_fits_the_other(monkeypatch, env, expected):
    for name in ("SMOKE_DETECTION_CONFIRM_HITS", "SMOKE_DETECTION_CONFIRM_WINDOW"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    settings = ApplicationSettings.from_environment()
    assert (settings.confirm_hits, settings.confirm_window) == expected
