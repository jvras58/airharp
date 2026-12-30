"""Settings validation and environment overrides."""

import pytest
from pydantic import ValidationError

from airharp.config.settings import HarpSettings, Settings


def test_environment_overrides_nested_values(monkeypatch):
    monkeypatch.setenv("AIRHARP_CAMERA__INDEX", "2")
    monkeypatch.setenv("AIRHARP_SYNTH__DECAY", "0.998")
    settings = Settings()
    assert settings.camera.index == 2
    assert settings.synth.decay == 0.998


def test_pinch_release_must_exceed_start():
    with pytest.raises(ValidationError):
        HarpSettings(pinch_start=0.5, pinch_release=0.4)
