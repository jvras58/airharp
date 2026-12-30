"""The harp: strings drawn by pinching with both hands, plucked by fingertips, erased by a fist.

The fist only erases while eraser mode is on, so a hand misread as a fist does no harm.
Fingertips and fists are matched between frames by hand side; when the tracker labels two hands
with the same side that match is lost, so such frames neither pluck nor erase by motion.
"""

import numpy as np
from pydantic import BaseModel, ConfigDict

from airharp.config.settings import HarpSettings
from airharp.instrument.geometry import crossing, distance_to_segment
from airharp.instrument.scale import note_for_length, note_frequency
from airharp.tracking.hands import FINGERTIPS, Hand


def sides_clash(hands: list[Hand]) -> bool:
    return len({hand.side for hand in hands}) < len(hands)


class String(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    start: np.ndarray
    end: np.ndarray
    note: int
    frequency: float
    plucked_at: float = -1e9
    velocity: float = 0.0


class Pluck(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    string: String
    speed: float
    velocity: float


class Harp:
    """Turns tracked hands into strings and plucks, frame by frame."""

    def __init__(self, settings: HarpSettings, longest: float) -> None:
        self.settings = settings
        self.longest = longest
        self.strings: list[String] = []
        self.draft: tuple[np.ndarray, np.ndarray] | None = None
        self.fingertips: dict[tuple[str, int], np.ndarray] = {}
        self.fists: dict[str, np.ndarray] = {}
        self.erasers: list[tuple[np.ndarray, float]] = []
        self.eraser_on = False
        self.erased: list[String] = []
        self.last_time: float | None = None

    def update(self, hands: list[Hand], now: float) -> list[Pluck]:
        self.update_draft(hands)
        self.erase(hands)
        plucks = self.detect_plucks(hands, now)
        self.last_time = now
        return plucks

    def update_draft(self, hands: list[Hand]) -> None:
        settings = self.settings
        threshold = settings.pinch_start if self.draft is None else settings.pinch_release
        pinching = [hand.pinch_ratio < threshold and not self.is_eraser(hand) for hand in hands]
        if len(hands) == 2 and all(pinching):
            self.draft = (hands[0].pinch_point, hands[1].pinch_point)
        elif self.draft is not None:
            self.add_string(*self.draft)
            self.draft = None

    def add_string(self, start: np.ndarray, end: np.ndarray) -> None:
        length = float(np.linalg.norm(end - start))
        if length < self.settings.min_length:
            return
        note = note_for_length(length, self.longest, self.settings)
        frequency = note_frequency(note, self.settings)
        self.strings.append(String(start=start, end=end, note=note, frequency=frequency))

    def is_eraser(self, hand: Hand) -> bool:
        return self.eraser_on and hand.is_fist

    def erase(self, hands: list[Hand]) -> None:
        """A fist in eraser mode removes the strings it touches or sweeps across."""
        fists = [hand for hand in hands if self.is_eraser(hand)]
        radius = self.settings.eraser_radius
        self.erasers = [(fist.palm_center, fist.palm_size * radius) for fist in fists]
        previous, self.fists = self.fists, {fist.side: fist.palm_center for fist in fists}
        if sides_clash(fists):
            self.fists = {}
        sweeps = [
            (previous[side], center) for side, center in self.fists.items() if side in previous
        ]
        kept, self.erased = [], []
        for string in self.strings:
            touched = any(
                distance_to_segment(center, string.start, string.end) < size
                for center, size in self.erasers
            ) or any(crossing(a, b, string.start, string.end) is not None for a, b in sweeps)
            (self.erased if touched else kept).append(string)
        self.strings = kept

    def detect_plucks(self, hands: list[Hand], now: float) -> list[Pluck]:
        previous = self.fingertips
        players = [hand for hand in hands if not self.is_eraser(hand)]
        self.fingertips = {
            (hand.side, tip): hand.points[tip] for hand in players for tip in FINGERTIPS
        }
        if sides_clash(players):
            self.fingertips = {}
        if self.last_time is None or now <= self.last_time:
            return []
        elapsed = now - self.last_time
        edge = self.settings.string_edge
        fastest: dict[int, float] = {}
        for key, tip in self.fingertips.items():
            if key not in previous:
                continue
            speed = float(np.linalg.norm(tip - previous[key]) / elapsed)
            if speed < self.settings.min_speed:
                continue
            for index, string in enumerate(self.strings):
                where = crossing(previous[key], tip, string.start, string.end)
                if where is not None and edge < where < 1 - edge:
                    fastest[index] = max(speed, fastest.get(index, 0.0))
        plucks = []
        for index, speed in fastest.items():
            string = self.strings[index]
            string.plucked_at = now
            string.velocity = min(speed / self.settings.full_speed, 1.0)
            plucks.append(Pluck(string=string, speed=speed, velocity=string.velocity))
        return plucks
