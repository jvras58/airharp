"""Timbres: pitch, level and decay."""

import numpy as np
import pytest

from airharp.instrument.scale import note_frequency
from airharp.sound.synth import TIMBRES, next_timbre, pluck, times
from scripts.naruto import MELODY, TEMPO, render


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


def strongest(signal: np.ndarray, sample_rate: int, start: float) -> float:
    """Frequency of the loudest partial from start on, once the attack has settled."""
    tail = signal[int(start * sample_rate) :].astype(float)
    spectrum = np.abs(np.fft.rfft(tail * np.hanning(len(tail))))
    return float(np.fft.rfftfreq(len(tail), 1 / sample_rate)[np.argmax(spectrum)])


@pytest.mark.parametrize(("timbre", "start"), [("keys", 0.5), ("bell", 2.0), ("marimba", 0.1)])
@pytest.mark.parametrize("note", [0, 12, 23])
def test_every_timbre_sounds_the_note(settings, timbre, start, note):
    frequency = note_frequency(note, settings.harp)
    signal = TIMBRES[timbre](frequency, 0.8, settings.synth)
    measured = strongest(signal, settings.synth.sample_rate, start)
    assert measured == pytest.approx(frequency, rel=0.02)


@pytest.mark.parametrize("timbre", TIMBRES)
def test_every_timbre_is_bounded_and_follows_velocity(settings, timbre):
    loud, soft = (TIMBRES[timbre](330.0, velocity, settings.synth) for velocity in (1.0, 0.1))
    assert loud.dtype == np.float32
    assert np.abs(loud).max() <= 1.0
    assert np.abs(loud).max() > np.abs(soft).max()
    assert len(loud) <= (settings.synth.max_seconds + 0.05) * settings.synth.sample_rate


def test_timbres_cycle_back_to_the_harp():
    name = "harp"
    for _ in TIMBRES:
        name = next_timbre(name)
    assert name == "harp"


def test_timbres_render_in_float32_to_stay_fast(settings):
    assert times(1.0, settings.synth).dtype == np.float32


def test_naruto_script_renders_every_note_of_the_melody(settings):
    song = render(MELODY, TIMBRES["harp"], settings)
    beats = sum(beats for _, beats in MELODY)
    assert len(song) > beats * 60 / TEMPO * settings.synth.sample_rate
    assert 0 < np.abs(song).max() <= 1
