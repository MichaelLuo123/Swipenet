"""Common keyboard and time coordinates for recorded and generated swipes."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAMES = 64
PITCH = np.array([10.0, 3.0])  # Convert normalized offsets to key widths and row heights.
Keyboard = dict[str, np.ndarray]


def load_keyboard(path: Path) -> Keyboard:
    layout = json.loads(path.read_text())
    keys = {k["letter"]: k for k in layout["keys"]}
    if layout["name"] != "qwerty" or len(keys) != 26 or len(layout["keys"]) != 26:
        raise ValueError("Expected the FUTO English QWERTY layout")
    # Check row order, stagger and key sizes. Keep the published sub-pixel offsets.
    for i, (row, start) in enumerate([("qwertyuiop", 0.5), ("asdfghjkl", 1), ("zxcvbnm", 2)]):
        for j, letter in enumerate(row):
            key = keys[letter]
            actual = [key["cx"], key["cy"], key["rx"], key["ry"]]
            expected = [(start + j) / 10, (i + 0.5) / 3, 0.05, 1 / 6]
            if not np.allclose(actual, expected, atol=0.001):
                raise ValueError(f"Unexpected geometry for {letter}")
    return {c: np.array([k["cx"], k["cy"]]) for c, k in keys.items()}


class Rejected(ValueError):
    """A data-quality rejection with a non-identifying reason."""


@dataclass
class Swipe:
    word: str
    xy: np.ndarray
    duration_ms: float


def valid_word(word: str) -> bool:
    if not re.fullmatch("[a-z]{2,}", word):
        return False
    # A CTC path needs a blank between equal adjacent labels.
    return len(word) + sum(a == b for a, b in zip(word, word[1:])) <= FRAMES


def normalize(word: str, points: np.ndarray) -> Swipe:
    """Resample (t_ms, x, y) at fixed time fractions while retaining absolute key positions."""
    if not valid_word(word):
        raise Rejected("unsupported_label")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise Rejected("too_short")
    if not np.isfinite(points).all():
        raise Rejected("nonfinite")
    t, x, y = points.T
    if np.any(np.diff(t) < 0):
        raise Rejected("backwards_time")
    if t[-1] == t[0]:
        raise Rejected("zero_duration")
    # Touches may slide just outside the canvas. Never min-max scale a single gesture.
    if np.any((points[:, 1:] < -0.2) | (points[:, 1:] > 1.2)):
        raise Rejected("outside_canvas")
    # Keep the last event at each millisecond so interpolation has strictly increasing knots.
    keep = np.r_[np.diff(t) > 0, True]
    elapsed = t[keep] - t[0]
    grid = np.linspace(0, elapsed[-1], FRAMES)
    xy = np.column_stack([np.interp(grid, elapsed, v[keep]) for v in (x, y)])
    xy = np.clip(xy, 0, 1).astype(np.float32)
    if np.all(xy == xy[0]):
        raise Rejected("stationary")
    return Swipe(word, xy, float(elapsed[-1]))
