"""Strings drawn as polylines that bend into a fading standing wave after each pluck, each named
by its note so the player can tell which one they stretched."""

import cv2
import numpy as np

from airharp.instrument.geometry import normal
from airharp.instrument.harp import String
from airharp.instrument.scale import note_name

COLORS = ((255, 190, 225), (120, 235, 255), (225, 170, 255), (255, 235, 160), (190, 255, 200))
WHITE = (255, 255, 255)
SEGMENTS = 48
FONT = cv2.FONT_HERSHEY_SIMPLEX
NAME_GAP = 14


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


def draw_core(frame: np.ndarray, strings: list[String], now: float) -> None:
    for string in strings:
        points = string_points(string, now).astype(np.int32)
        cv2.polylines(frame, [points], False, string_color(string), 3, cv2.LINE_AA)
        cv2.polylines(frame, [points], False, WHITE, 1, cv2.LINE_AA)
        for end in (points[0], points[-1]):
            cv2.circle(frame, end, 5, WHITE, -1, cv2.LINE_AA)


def draw_names(frame: np.ndarray, strings: list[String]) -> None:
    """The note name centred just above each string, outlined so it reads over the camera."""
    for string in strings:
        up = normal(string.start, string.end)
        if up[1] > 0:
            up = -up
        name = note_name(string.frequency)
        (width, height), _ = cv2.getTextSize(name, FONT, 0.6, 2)
        center = (string.start + string.end) / 2 + up * NAME_GAP
        corner = (int(center[0] - width / 2), int(center[1] + height / 2))
        cv2.putText(frame, name, corner, FONT, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, name, corner, FONT, 0.6, string_color(string), 2, cv2.LINE_AA)
