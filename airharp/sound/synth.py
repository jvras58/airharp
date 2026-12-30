"""Karplus-Strong plucked strings (1983), rendered with numpy. No samples."""

import numpy as np

from airharp.config.settings import SynthSettings

RNG = np.random.default_rng()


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
    volume = settings.min_volume + (1 - settings.min_volume) * velocity
    return (signal[1:] * volume).astype(np.float32)
