"""Composes a frame: bloom from strings and sparks, crisp strings on top, then the overlay."""

from collections import deque

import cv2
import numpy as np

from airharp.config.settings import DisplaySettings, ParticleSettings
from airharp.graphics import overlay, strings
from airharp.graphics.particles import ParticleSystem
from airharp.instrument.harp import Harp, Pluck
from airharp.tracking.hands import Hand

BLOOM = 9
DRAFT_COLOR = (255, 255, 255)


def bloom(layer: np.ndarray) -> np.ndarray:
    """Blur at half size and scale back up: same soft glow for a quarter of the work."""
    small = cv2.resize(layer, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), BLOOM / 2)
    return cv2.resize(blurred, (layer.shape[1], layer.shape[0]), interpolation=cv2.INTER_LINEAR)


class Scene:
    def __init__(
        self, settings: ParticleSettings, display: DisplaySettings, log_size: int = 10
    ) -> None:
        self.settings = settings
        self.show_hands = display.show_hands
        self.show_panel = display.show_panel
        self.show_menu = display.show_menu
        self.timbre = "harp"
        self.agent_enabled = False
        self.agent_busy = False
        self.agent_caption = ""
        self.talk: str | None = None
        self.particles = ParticleSystem(settings)
        self.log: deque[str] = deque(maxlen=log_size)
        self.last_time: float | None = None

    def update(self, harp: Harp, plucks: list[Pluck], now: float) -> None:
        elapsed = 0.0 if self.last_time is None else now - self.last_time
        self.last_time = now
        for pluck in plucks:
            string = pluck.string
            count = round(self.settings.per_pluck * pluck.velocity)
            color = strings.string_color(string)
            self.particles.emit_along(string.start, string.end, count, color, pluck.velocity + 0.3)
            self.log.append(f"flick {pluck.speed:.0f} px/s")
        for string in harp.erased:
            color = strings.string_color(string)
            self.particles.emit_along(string.start, string.end, self.settings.per_pluck, color)
            self.log.append(f"erase {string.frequency:.0f} Hz")
        for string in harp.strings:
            color = strings.string_color(string)
            self.particles.emit_rate(
                string.start, string.end, self.settings.idle_rate, elapsed, color
            )
        if harp.draft is not None:
            draft = harp.draft
            self.particles.emit_rate(
                draft.start, draft.end, self.settings.draft_rate, elapsed, DRAFT_COLOR
            )
        self.particles.update(elapsed)

    def draw(self, frame: np.ndarray, hands: list[Hand], harp: Harp, now: float) -> None:
        sparks = np.zeros_like(frame)
        self.particles.draw(sparks)
        glow = sparks.copy()
        strings.draw_glow(glow, harp.live, now)
        frame[:] = cv2.add(frame, bloom(glow))
        strings.draw_core(frame, harp.live, now)
        frame[:] = cv2.add(frame, sparks)
        strings.draw_names(frame, harp.live)
        if harp.eraser_on:
            overlay.draw_eraser_badge(frame)
            overlay.draw_erasers(frame, harp.erasers)
        if self.show_hands:
            overlay.draw_hands(frame, hands)
        if self.show_panel:
            overlay.draw_panel(frame, hands, self.log)
        overlay.draw_talk(frame, self.talk, self.agent_caption, self.show_panel)
        if self.show_menu:
            overlay.draw_menu(frame, self.menu(harp))

    def menu(self, harp: Harp) -> list[tuple[str, str, bool]]:
        """Key, label and whether its feature is on, matching the keys handled in main.py.

        The agent keys show only when a composer model is configured: t lights while the talk
        box is open, a while the agent works.
        """
        return [
            ("e", "eraser", harp.eraser_on),
            ("o", "one hand", harp.one_hand),
            ("s", self.timbre, True),
            ("c", "clear", True),
            ("h", "hands", self.show_hands),
            ("p", "panel", self.show_panel),
            ("m", "menu", True),
            *(
                [("t", "talk", self.talk is not None), ("a", "agent", self.agent_busy)]
                if self.agent_enabled
                else []
            ),
            ("q", "quit", True),
        ]
