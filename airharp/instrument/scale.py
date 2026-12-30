"""Pitch: 24 notes from one five-note scale (C, D, Eb, G, Ab), picked by string length."""

import numpy as np

from airharp.config.settings import HarpSettings


def note_frequency(note: int, settings: HarpSettings) -> float:
    """Note 0 is the base frequency; each octave holds the notes of the scale."""
    octave, degree = divmod(note, len(settings.scale))
    return settings.base_frequency * 2 ** ((12 * octave + settings.scale[degree]) / 12)


def note_for_length(length: float, longest: float, settings: HarpSettings) -> int:
    """Longer strings play lower notes."""
    span = np.clip((length - settings.min_length) / (longest - settings.min_length), 0.0, 1.0)
    return round((1 - span) * (settings.note_count - 1))
