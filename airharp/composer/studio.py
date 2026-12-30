"""Shared ground between the main loop and the composer agent, which runs on its own thread.

The agent only reads snapshots and queues commands; the main loop applies them every frame,
so the harp is never touched from two threads at once. A phrase also puts up strings for any of
its notes missing on screen, so the player always sees what the agent plays.
"""

import queue
import threading
from collections import deque

import numpy as np

from airharp.composer.phrase import NoteInfo, Phrase, PlayedNote, StringLayout
from airharp.config.settings import ComposerSettings, HarpSettings
from airharp.instrument.harp import Harp
from airharp.instrument.scale import length_for_note, note_frequency, note_name

LAYOUT_TOP, LAYOUT_BOTTOM = 0.15, 0.85
AGENT_VELOCITY = 0.6


class Studio:
    def __init__(self, harp: HarpSettings, composer: ComposerSettings, height: float) -> None:
        self.harp_settings = harp
        self.composer_settings = composer
        self.height = height
        self.lock = threading.Lock()
        self.played: deque[tuple[float, int]] = deque(maxlen=composer.recent_notes)
        self.strings: tuple[int, ...] = ()
        self.commands: queue.Queue[Phrase | StringLayout] = queue.Queue()
        self.timeline: list[tuple[float, int]] = []

    def info(self, note: int) -> NoteInfo:
        return NoteInfo(note=note, name=note_name(note_frequency(note, self.harp_settings)))

    def record(self, note: int, now: float) -> None:
        with self.lock:
            self.played.append((now, note))

    def recent(self, now: float) -> list[PlayedNote]:
        with self.lock:
            played = list(self.played)
        return [
            PlayedNote(**self.info(note).model_dump(), seconds_ago=round(now - at, 2))
            for at, note in played
        ]

    def step(self, harp: Harp, now: float) -> list[int]:
        """Main-loop side: apply queued commands and return the notes due to sound now."""
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            if isinstance(command, Phrase):
                on_screen = {string.note for string in harp.strings}
                missing = sorted({step.note for step in command.notes} - on_screen)
                if missing:
                    self.lay_out(harp, StringLayout(notes=missing, replace=False))
                self.timeline.extend(command.timeline(now))
            else:
                self.lay_out(harp, command)
        self.strings = tuple(string.note for string in harp.strings)
        due = [note for at, note in self.timeline if at <= now]
        self.timeline = [(at, note) for at, note in self.timeline if at > now]
        for string in harp.strings:
            if string.note in due:
                string.plucked_at, string.velocity = now, AGENT_VELOCITY
        return due

    def lay_out(self, harp: Harp, layout: StringLayout) -> None:
        """Horizontal strings centred on screen, highest note on top."""
        if layout.replace:
            harp.strings.clear()
        notes = sorted(layout.notes, reverse=True)
        rows = np.linspace(LAYOUT_TOP * self.height, LAYOUT_BOTTOM * self.height, len(notes))
        if len(notes) == 1:
            rows = [self.height / 2]
        for note, y in zip(notes, rows, strict=True):
            length = length_for_note(note, harp.longest, self.harp_settings)
            left = (harp.longest - length) / 2
            harp.add_string(np.array([left, y]), np.array([left + length, y]))
