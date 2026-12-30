"""Timbres rendered with numpy, no samples: each turns a frequency and a velocity into a note.

The harp is a Karplus-Strong plucked string (1983). The keys and the bell use FM synthesis
(Chowning, 1973), the keys after the Yamaha DX7 electric piano. The marimba is modal: a few
decaying sine waves at the bar's inharmonic mode frequencies.
"""

from collections.abc import Callable

import numpy as np

from airharp.config.settings import SynthSettings

RNG = np.random.default_rng()
MARIMBA_MODES = ((1.0, 1.0, 3.0), (3.9, 0.4, 9.0), (9.2, 0.15, 20.0))


def excitation(period: int, brightness: float) -> np.ndarray:
    """A noise burst one period long; darker bursts are smoothed with a wider box filter."""
    noise = RNG.uniform(-1.0, 1.0, period)
    width = 1 + round((1 - brightness) * 10)
    burst = np.convolve(noise, np.ones(width) / width, mode="same")
    burst -= burst.mean()
    return burst / max(np.abs(burst).max(), 1e-9)


def pluck(frequency: float, velocity: float, settings: SynthSettings) -> np.ndarray:
    """Render one note: the burst loops through a delay line with an averaging low-pass.

    Each period is computed from the one before it in a single vector step, using
    y[n] = decay * (y[n - N] + y[n - N - 1]) / 2. The averaging adds half a sample of
    delay, so the loop is N + 0.5 samples long and N is chosen to match.
    """
    rate = settings.sample_rate
    period = max(2, round(rate / frequency - 0.5))
    periods = min(
        int(settings.max_seconds * rate / period),
        int(np.log(settings.silence) / np.log(settings.decay)),
    )
    signal = np.zeros(1 + period * (periods + 1))
    signal[1 : 1 + period] = excitation(period, velocity)
    for start in range(1 + period, len(signal), period):
        previous = signal[start - period : start]
        shifted = signal[start - period - 1 : start - 1]
        signal[start : start + period] = settings.decay * 0.5 * (previous + shifted)
    return (signal[1:] * loudness(velocity, settings)).astype(np.float32)


def loudness(velocity: float, settings: SynthSettings) -> float:
    return settings.min_volume + (1 - settings.min_volume) * velocity


def times(seconds: float, settings: SynthSettings) -> np.ndarray:
    """Sample times for a note, cut at max_seconds.

    They are float32, which makes the sines several times faster to compute; notes are rendered
    on the main loop, so a sweep across many strings must stay well under a frame.
    """
    rate = settings.sample_rate
    return np.arange(int(min(seconds, settings.max_seconds) * rate), dtype=np.float32) / rate


def finish(signal: np.ndarray, velocity: float, settings: SynthSettings) -> np.ndarray:
    """Scale the note so its peak matches the velocity, with a quick fade-in against clicks."""
    fade = 0.002 * settings.sample_rate
    head = signal[: int(10 * fade)]
    head *= 1 - np.exp(-np.arange(len(head)) / fade)
    peak = max(np.abs(signal).max(), 1e-9)
    return (signal / peak * loudness(velocity, settings)).astype(np.float32)


def keys(frequency: float, velocity: float, settings: SynthSettings) -> np.ndarray:
    """Electric piano: a 1:1 FM pair whose modulation fades, so the attack is bright and the
    tail mellow, plus a short metallic tine; harder hits are brighter."""
    t = times(3.0, settings)
    phase = 2 * np.pi * frequency * t
    body = np.sin(phase + (1 + 2 * velocity) * np.exp(-3 * t) * np.sin(phase))
    tine = np.sin(phase + 1.5 * np.sin(14 * phase)) * np.exp(-25 * t)
    return finish((body + 0.3 * velocity * tine) * np.exp(-1.2 * t), velocity, settings)


def bell(frequency: float, velocity: float, settings: SynthSettings) -> np.ndarray:
    """Chowning's FM bell: a 1:1.4 ratio gives inharmonic partials that fade into the pure
    carrier as the modulation dies away."""
    t = times(settings.max_seconds, settings)
    phase = 2 * np.pi * frequency * t
    index = (2 + 6 * velocity) * np.exp(-2 * t)
    return finish(
        np.sin(phase + index * np.sin(1.4 * phase)) * np.exp(-0.9 * t), velocity, settings
    )


def marimba(frequency: float, velocity: float, settings: SynthSettings) -> np.ndarray:
    """A struck bar: its modes as decaying sines, the upper ones brighter on harder hits and
    left out above the Nyquist frequency."""
    t = times(2.0, settings)
    signal = np.zeros_like(t)
    for ratio, weight, decay in MARIMBA_MODES:
        if ratio * frequency < settings.sample_rate / 2:
            strength = weight if ratio == 1 else weight * (0.5 + velocity)
            signal += strength * np.exp(-decay * t) * np.sin(2 * np.pi * ratio * frequency * t)
    return finish(signal, velocity, settings)


Timbre = Callable[[float, float, SynthSettings], np.ndarray]
TIMBRES: dict[str, Timbre] = {"harp": pluck, "keys": keys, "bell": bell, "marimba": marimba}


def next_timbre(name: str) -> str:
    names = list(TIMBRES)
    return names[(names.index(name) + 1) % len(names)]
