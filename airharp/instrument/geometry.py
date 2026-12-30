"""2D segment math for detecting a fingertip crossing a string."""

import numpy as np


def crossing(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float | None:
    """Where segment ab crosses segment cd, as a fraction along cd, or None."""
    ab, cd, ac = b - a, d - c, c - a
    denominator = ab[0] * cd[1] - ab[1] * cd[0]
    if denominator == 0:
        return None
    along_ab = (ac[0] * cd[1] - ac[1] * cd[0]) / denominator
    along_cd = (ac[0] * ab[1] - ac[1] * ab[0]) / denominator
    if 0 <= along_ab <= 1 and 0 <= along_cd <= 1:
        return float(along_cd)
    return None


def distance_to_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    along = np.clip(np.dot(point - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(point - (a + ab * along)))


def normal(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Unit vector perpendicular to the segment."""
    direction = end - start
    return np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
