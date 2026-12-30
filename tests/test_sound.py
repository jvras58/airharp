"""Karplus-Strong output: pitch, level and decay."""

import numpy as np
import pytest

from airharp.instrument.scale import note_frequency
from airharp.sound.synth import pluck


def fundamental(signal: np.ndarray, sample_rate: int) -> float:
    window = signal[:8192].astype(float)
    correlation = np.correlate(window, window, mode="full")[len(window) - 1 :]
    shortest = sample_rate // 2000
    return sample_rate / (shortest + np.argmax(correlation[shortest : sample_rate // 40]))


@pytest.mark.parametrize("note", [0, 7, 12, 23])
def test_pluck_has_the_right_pitch(settings, note):
    frequency = note_frequency(note, settings.harp)
    measured = fundamental(pluck(frequency, 0.8, settings.synth), settings.synth.sample_rate)
    assert measured == pytest.approx(frequency, rel=0.03)


def test_pluck_is_bounded_and_dies_out(settings):
    note = pluck(220.0, 1.0, settings.synth)
    assert note.dtype == np.float32
    assert np.abs(note).max() <= 1.0
    assert np.abs(note[-1000:]).max() < 0.01


def test_faster_flick_is_louder(settings):
    loud = np.abs(pluck(330.0, 1.0, settings.synth)).max()
    soft = np.abs(pluck(330.0, 0.1, settings.synth)).max()
    assert loud > soft
