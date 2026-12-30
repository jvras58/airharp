"""Shared fixtures: settings and synthetic hands, so nothing needs a camera or sound card."""

import numpy as np
import pytest

from airharp.config.settings import Settings
from airharp.instrument.harp import Harp
from airharp.tracking.hands import Hand


def make_hand(side: str, center: tuple[float, float], pinched: bool) -> Hand:
    points = np.tile(np.array(center, dtype=float), (21, 1))
    points[9] += (0, -100)
    points[4] += (-5, 0) if pinched else (-60, 0)
    points[8] += (5, 0) if pinched else (60, 0)
    return Hand(side=side, points=points)


def make_fist(side: str, center: tuple[float, float]) -> Hand:
    """Fingertips curled back toward the wrist, closer to it than their middle joints."""
    points = np.tile(np.array(center, dtype=float), (21, 1))
    points[0] += (0, 100)
    points[[6, 10, 14, 18]] += (0, -50)
    points[[8, 12, 16, 20]] += (0, -10)
    return Hand(side=side, points=points)


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def eraser_harp(strung_harp: Harp) -> Harp:
    strung_harp.eraser_on = True
    return strung_harp


@pytest.fixture
def strung_harp(settings: Settings) -> Harp:
    """A harp with one horizontal string from (200, 300) to (900, 300)."""
    harp = Harp(settings.harp, longest=1280)
    harp.update([make_hand("Left", (200, 300), True), make_hand("Right", (900, 300), True)], 0.0)
    harp.update([], 0.03)
    return harp
