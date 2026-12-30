"""Strings drawn as polylines that bend into a fading standing wave after each pluck."""

import cv2
import numpy as np

from airharp.instrument.geometry import normal
from airharp.instrument.harp import String

COLORS = ((255, 190, 225), (120, 235, 255), (225, 170, 255), (255, 235, 160), (190, 255, 200))
WHITE = (255, 255, 255)
SEGMENTS = 48


def string_color(string: String) -> tuple[int, int, int]:
    return COLORS[string.note % len(COLORS)]


def string_points(string: String, now: float) -> np.ndarray:
    along = np.linspace(0.0, 1.0, SEGMENTS)[:, None]
    line = string.start + (string.end - string.start) * along
    age = now - string.plucked_at
    amplitude = 16 * string.velocity * np.exp(-5 * age) * np.sin(2 * np.pi * 14 * age)
    return line + normal(string.start, string.end) * amplitude * np.sin(np.pi * along)


def draw_glow(layer: np.ndarray, strings: list[String], now: float) -> None:
    for string in strings:
        points = string_points(string, now).astype(np.int32)
        cv2.polylines(layer, [points], False, string_color(string), 14, cv2.LINE_AA)


def draw_draft(layer: np.ndarray, draft: tuple[np.ndarray, np.ndarray]) -> None:
    start, end = (point.astype(np.int32) for point in draft)
    cv2.line(layer, start, end, WHITE, 6, cv2.LINE_AA)


def draw_core(frame: np.ndarray, strings: list[String], now: float) -> None:
    for string in strings:
        points = string_points(string, now).astype(np.int32)
        cv2.polylines(frame, [points], False, string_color(string), 3, cv2.LINE_AA)
        cv2.polylines(frame, [points], False, WHITE, 1, cv2.LINE_AA)
        for end in (points[0], points[-1]):
            cv2.circle(frame, end, 5, WHITE, -1, cv2.LINE_AA)
