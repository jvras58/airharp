"""Overlay: hand skeletons, eraser badge and rings, the live tracking panel, the key menu and
the talk box.

OpenCV fonts only draw ASCII, so text is shown without accents.
"""

import textwrap
import unicodedata
from collections.abc import Iterable

import cv2
import numpy as np

from airharp.tracking.hands import CONNECTIONS, Hand

BONE = (40, 40, 230)
JOINT = (80, 230, 80)
TITLE = (255, 255, 255)
TEXT = (200, 200, 200)
ERASER = (90, 90, 255)
KEY_ON = (225, 170, 255)
DIM = (130, 130, 130)
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_WIDTH, ROW = 300, 22
MENU_HEIGHT, KEY_SIZE, KEY_GAP, ITEM_GAP, PADDING = 36, 22, 6, 18, 10
TALK_ROW, TALK_LINES, TALK_CHAR = 24, 4, 9


def draw_hands(frame: np.ndarray, hands: Iterable[Hand]) -> None:
    for hand in hands:
        points = hand.points.astype(np.int32)
        for a, b in CONNECTIONS:
            cv2.line(frame, points[a], points[b], BONE, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 4, JOINT, -1, cv2.LINE_AA)


def draw_erasers(frame: np.ndarray, erasers: Iterable[tuple[np.ndarray, float]]) -> None:
    for center, radius in erasers:
        cv2.circle(frame, center.astype(np.int32), int(radius), ERASER, 2, cv2.LINE_AA)


def draw_eraser_badge(frame: np.ndarray) -> None:
    cv2.rectangle(frame, (10, 10), (150, 44), ERASER, -1, cv2.LINE_AA)
    cv2.putText(frame, "eraser on (e)", (22, 33), FONT, 0.6, TITLE, 2, cv2.LINE_AA)


def draw_panel(frame: np.ndarray, hands: list[Hand], log: Iterable[str]) -> None:
    lines = [f"hands {len(hands)}   points {21 * len(hands)}", *(f"> {line}" for line in log)]
    height = ROW * (len(lines) + 1) + 10
    x, y = frame.shape[1] - PANEL_WIDTH - 10, frame.shape[0] - height - 10
    panel = frame[y : y + height, x : x + PANEL_WIDTH]
    panel[:] = (panel * 0.3).astype(np.uint8)
    cv2.putText(frame, "live tracking", (x + 10, y + ROW), FONT, 0.5, TITLE, 1, cv2.LINE_AA)
    for row, line in enumerate(lines, start=2):
        cv2.putText(frame, line, (x + 10, y + ROW * row), FONT, 0.45, TEXT, 1, cv2.LINE_AA)


def draw_menu(frame: np.ndarray, items: list[tuple[str, str, bool]]) -> None:
    """Key hints along the bottom-left edge; keys whose feature is on are lit."""
    labels = [cv2.getTextSize(label, FONT, 0.5, 1)[0][0] for _, label, _ in items]
    width = sum(KEY_SIZE + KEY_GAP + w for w in labels) + ITEM_GAP * (len(items) - 1)
    x, y = 10, frame.shape[0] - MENU_HEIGHT - 10
    bar = frame[y : y + MENU_HEIGHT, x : x + width + 2 * PADDING]
    bar[:] = (bar * 0.3).astype(np.uint8)
    left, top = x + PADDING, y + (MENU_HEIGHT - KEY_SIZE) // 2
    for (key, label, active), label_width in zip(items, labels, strict=True):
        corner = (left + KEY_SIZE, top + KEY_SIZE)
        if active:
            cv2.rectangle(frame, (left, top), corner, KEY_ON, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (left, top), corner, DIM, 1, cv2.LINE_AA)
        key_color = (40, 40, 40) if active else DIM
        cv2.putText(frame, key, (left + 6, top + 16), FONT, 0.5, key_color, 2, cv2.LINE_AA)
        text_x = left + KEY_SIZE + KEY_GAP
        label_color = TITLE if active else DIM
        cv2.putText(frame, label, (text_x, top + 16), FONT, 0.5, label_color, 1, cv2.LINE_AA)
        left = text_x + label_width + ITEM_GAP


def plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def draw_talk(frame: np.ndarray, typing: str | None, reply: str, beside_panel: bool) -> None:
    """The request being typed and the last lines of the agent's reply, above the key menu.

    The box stops short of the tracking panel when it is shown, and wraps text to its width at
    about TALK_CHAR pixels per character.
    """
    right = frame.shape[1] - 10 - (PANEL_WIDTH + 10 if beside_panel else 0)
    wrap = max(1, (right - 10 - 2 * PADDING) // TALK_CHAR)
    lines = [(line, TEXT) for line in textwrap.wrap(plain(reply), wrap)[-TALK_LINES:]]
    if typing is not None:
        lines.append((f"> {plain(typing)}_", KEY_ON))
    if not lines:
        return
    height = len(lines) * TALK_ROW + PADDING
    bottom = frame.shape[0] - MENU_HEIGHT - 20
    box = frame[bottom - height : bottom, 10:right]
    box[:] = (box * 0.3).astype(np.uint8)
    for index, (line, color) in enumerate(lines):
        y = bottom - height + (index + 1) * TALK_ROW
        cv2.putText(frame, line, (10 + PADDING, y), FONT, 0.55, color, 1, cv2.LINE_AA)
