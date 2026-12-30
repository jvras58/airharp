"""Plays the sad theme from Naruto on the harp's synth, without the camera.

Run from the project root, optionally naming a timbre (harp, keys, bell or marimba):

    uv run python -m scripts.naruto keys

Every note fits the harp's scale; ringing notes overlap as they would on real strings.
"""

import argparse

import numpy as np
import sounddevice as sd

from airharp.config.settings import Settings
from airharp.instrument.scale import note_frequency, note_name
from airharp.sound.synth import TIMBRES, Timbre

TEMPO = 72
VELOCITY = 0.7
OPENING = [("G4", 1), ("Eb4", 1), ("C4", 2), ("Eb4", 1), ("G4", 1), ("Ab4", 1), ("G4", 2)]
MELODY = [
    *OPENING,
    *[("G4", 1), ("G4", 1), ("Ab4", 1), ("G4", 1), ("Eb4", 1), ("C4", 1), ("G3", 3)],
    *OPENING,
    *[("G4", 1), ("G4", 1), ("Ab4", 1), ("G4", 1), ("Eb4", 1), ("D4", 1), ("C4", 4)],
]


def render(melody: list[tuple[str, float]], timbre: Timbre, settings: Settings) -> np.ndarray:
    """Mix the melody into one buffer: each note starts after the beats of the one before."""
    harp, synth = settings.harp, settings.synth
    frequencies = {
        note_name(note_frequency(note, harp)): note_frequency(note, harp)
        for note in range(harp.note_count)
    }
    beat, rate = 60 / TEMPO, synth.sample_rate
    song = np.zeros(int((sum(beats for _, beats in melody) * beat + synth.max_seconds) * rate))
    start = 0.0
    for name, beats in melody:
        note = timbre(frequencies[name], VELOCITY, synth)
        at = int(start * rate)
        song[at : at + len(note)] += note
        start += beats * beat
    return np.tanh(song).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("timbre", nargs="?", default="harp", choices=TIMBRES)
    settings = Settings()
    sd.play(
        render(MELODY, TIMBRES[parser.parse_args().timbre], settings), settings.synth.sample_rate
    )
    sd.wait()


if __name__ == "__main__":
    main()
