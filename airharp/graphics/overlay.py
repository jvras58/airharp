"""Tracking overlay: hand skeletons, eraser badge and rings, and the live tracking panel."""

from collections.abc import Iterable

import cv2
import numpy as np

from airharp.tracking.hands import CONNECTIONS, Hand

BONE = (40, 40, 230)
JOINT = (80, 230, 80)
TITLE = (255, 255, 255)
TEXT = (200, 200, 200)
ERASER = (90, 90, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_WIDTH, ROW = 300, 22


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
