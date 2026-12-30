"""Hand tracking with the MediaPipe Hand Landmarker: 21 points per hand, in pixels."""

import urllib.request
from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from pydantic import BaseModel, ConfigDict

from airharp.config.settings import TrackingSettings

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_BASE = 0, 4, 8, 9
FINGERTIPS = (4, 8, 12, 16, 20)
PALM = (0, 5, 9, 13, 17)
FINGER_JOINTS = ((8, 6), (12, 10), (16, 14), (20, 18))
CONNECTIONS = tuple((c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS)


class Hand(BaseModel):
    """One detected hand: its side and 21 landmarks as (x, y) pixels."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    side: Literal["Left", "Right"]
    points: np.ndarray

    @property
    def palm_size(self) -> float:
        return float(np.linalg.norm(self.points[WRIST] - self.points[MIDDLE_BASE]))

    @property
    def palm_center(self) -> np.ndarray:
        return self.points[list(PALM)].mean(axis=0)

    @property
    def is_fist(self) -> bool:
        """All four fingers curled: each tip is closer to the wrist than its middle joint."""
        wrist = self.points[WRIST]
        return all(
            np.linalg.norm(self.points[tip] - wrist) < np.linalg.norm(self.points[joint] - wrist)
            for tip, joint in FINGER_JOINTS
        )

    @property
    def pinch_ratio(self) -> float:
        """Thumb-to-index distance relative to palm size, so it works at any distance."""
        distance = np.linalg.norm(self.points[THUMB_TIP] - self.points[INDEX_TIP])
        return float(distance / self.palm_size)

    @property
    def pinch_point(self) -> np.ndarray:
        return (self.points[THUMB_TIP] + self.points[INDEX_TIP]) / 2


def download_model(url: str, path: Path) -> Path:
    """Fetch the hand landmarker model on first run.

    It downloads to a side file and is renamed only when complete, so an interrupted download
    is retried on the next run instead of leaving a broken model in place.
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    return path


class HandTracker:
    """Runs the landmarker in video mode on BGR frames."""

    def __init__(self, settings: TrackingSettings) -> None:
        model = download_model(settings.model_url, settings.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=settings.max_hands,
            min_hand_detection_confidence=settings.detection_confidence,
            min_tracking_confidence=settings.tracking_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame: np.ndarray, timestamp: float) -> list[Hand]:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, int(timestamp * 1000))
        return [
            Hand(
                side=side[0].category_name,
                points=np.array([(p.x * width, p.y * height) for p in landmarks]),
            )
            for landmarks, side in zip(result.hand_landmarks, result.handedness, strict=True)
        ]

    def close(self) -> None:
        self.landmarker.close()
