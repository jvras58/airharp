"""Live output: mixes overlapping notes into one sound card stream."""

import threading

import numpy as np
import sounddevice as sd

from airharp.config.settings import SynthSettings


class Voice:
    def __init__(self, samples: np.ndarray) -> None:
        self.samples = samples
        self.position = 0


class Mixer:
    """Plays any number of overlapping notes through one output stream."""

    def __init__(self, settings: SynthSettings) -> None:
        self.voices: list[Voice] = []
        self.lock = threading.Lock()
        self.stream = sd.OutputStream(
            samplerate=settings.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=settings.block_size,
            latency="low",
            callback=self.fill,
        )

    def __enter__(self) -> "Mixer":
        self.stream.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stream.close()

    def play(self, samples: np.ndarray) -> None:
        with self.lock:
            self.voices.append(Voice(samples))

    def fill(self, output: np.ndarray, frames: int, time: object, status: sd.CallbackFlags) -> None:
        mix = np.zeros(frames, dtype=np.float32)
        with self.lock:
            for voice in self.voices:
                chunk = voice.samples[voice.position : voice.position + frames]
                mix[: len(chunk)] += chunk
                voice.position += frames
            self.voices = [v for v in self.voices if v.position < len(v.samples)]
        output[:, 0] = np.tanh(mix)
