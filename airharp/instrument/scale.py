"""Pitch: 24 notes from one five-note scale (C, D, Eb, G, Ab), picked by string length."""

import numpy as np

from airharp.config.settings import HarpSettings

NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def note_frequency(note: int, settings: HarpSettings) -> float:
    """Note 0 is the base frequency; each octave holds the notes of the scale."""
    octave, degree = divmod(note, len(settings.scale))
    return settings.base_frequency * 2 ** ((12 * octave + settings.scale[degree]) / 12)


def note_for_length(length: float, longest: float, settings: HarpSettings) -> int:
    """Longer strings play lower notes."""
    span = np.clip((length - settings.min_length) / (longest - settings.min_length), 0.0, 1.0)
    return round((1 - span) * (settings.note_count - 1))


def length_for_note(note: int, longest: float, settings: HarpSettings) -> float:
    """The string length that note_for_length maps back to this note."""
    span = 1 - note / (settings.note_count - 1)
    return settings.min_length + span * (longest - settings.min_length)


def note_name(frequency: float) -> str:
    """Scientific pitch name of the nearest equal-tempered note, such as Eb3."""
    midi = round(69 + 12 * np.log2(frequency / 440))
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"
