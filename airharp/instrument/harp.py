"""The harp: strings drawn by pinching, plucked by fingertips, erased by a fist.

Both hands pinch to stretch a string. In one-hand mode only the builder hand pinches and drags,
while the other hand only plays. The draft is already a live string: its note follows its length
and any hand not holding it can pluck it.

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
    note: int = 0
    frequency: float = 0.0
    plucked_at: float = -1e9
    velocity: float = 0.0

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))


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
        self.draft: String | None = None
        self.grips: dict[str, int] = {}
        self.held_at: dict[str, float] = {}
        self.fingertips: dict[tuple[str, int], np.ndarray] = {}
        self.fists: dict[str, np.ndarray] = {}
        self.erasers: list[tuple[np.ndarray, float]] = []
        self.eraser_on = False
        self.one_hand = False
        self.erased: list[String] = []
        self.last_time: float | None = None

    def update(self, hands: list[Hand], now: float) -> list[Pluck]:
        self.update_draft(hands, now)
        self.erase(hands)
        plucks = self.detect_plucks(hands, now)
        self.last_time = now
        return plucks

    @property
    def live(self) -> list[String]:
        return self.strings if self.draft is None else [*self.strings, self.draft]

    def update_draft(self, hands: list[Hand], now: float) -> None:
        """Pinching hands hold the ends of the draft, keyed by hand side to the end they hold.

        A draft starts when both hands pinch, or in one-hand mode when the builder hand pinches,
        anchoring one end and dragging the other. It is kept as soon as a holding hand lets go.
        A hand keeps its grip until it opens past pinch_release or is lost by the tracker for
        longer than release_delay, so a frame or two of bad tracking does not drop the string.
        Frames where two pinching hands share a side count as no pinch, like for plucks.
        """
        settings = self.settings
        needed = 1 if self.one_hand else 2
        pinching = [
            hand
            for hand in hands
            if not self.is_eraser(hand)
            and (not self.one_hand or hand.side == settings.builder_hand)
            and hand.pinch_ratio
            < (settings.pinch_release if hand.side in self.grips else settings.pinch_start)
        ]
        if sides_clash(pinching):
            pinching = []
        pinches = {hand.side: hand.pinch_point for hand in pinching}
        self.held_at.update(dict.fromkeys(pinches, now))
        self.grips = {
            side: end
            for side, end in self.grips.items()
            if now - self.held_at[side] <= settings.release_delay
        }
        if self.draft is not None and len(self.grips) < needed:
            self.keep(self.draft)
            self.draft, self.grips = None, {}
        if self.draft is None:
            if len(pinches) != needed:
                return
            sides = sorted(pinches)
            self.grips = {side: end for end, side in enumerate(sides, start=2 - needed)}
            self.draft = String(start=pinches[sides[0]], end=pinches[sides[-1]])
        ends = [self.draft.start, self.draft.end]
        for side, end in self.grips.items():
            if side in pinches:
                ends[end] = pinches[side]
        self.draft.start, self.draft.end = ends
        self.tune(self.draft)

    def tune(self, string: String) -> String:
        """Longer strings are lower."""
        string.note = note_for_length(string.length, self.longest, self.settings)
        string.frequency = note_frequency(string.note, self.settings)
        return string

    def keep(self, string: String) -> None:
        if string.length >= self.settings.min_length:
            self.strings.append(string)

    def add_string(self, start: np.ndarray, end: np.ndarray) -> None:
        self.keep(self.tune(String(start=start, end=end)))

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
        live = self.live
        fastest: dict[int, float] = {}
        for key, tip in self.fingertips.items():
            if key not in previous:
                continue
            speed = float(np.linalg.norm(tip - previous[key]) / elapsed)
            if speed < self.settings.min_speed:
                continue
            for index, string in enumerate(live):
                if string is self.draft and key[0] in self.grips:
                    continue
                where = crossing(previous[key], tip, string.start, string.end)
                if where is not None and edge < where < 1 - edge:
                    fastest[index] = max(speed, fastest.get(index, 0.0))
        plucks = []
        for index, speed in fastest.items():
            string = live[index]
            string.plucked_at = now
            string.velocity = min(speed / self.settings.full_speed, 1.0)
            plucks.append(Pluck(string=string, speed=speed, velocity=string.velocity))
        return plucks
