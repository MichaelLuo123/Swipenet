"""Seeded English QWERTY gestures, generated independently of validation labels."""

from itertools import islice

import numpy as np
from wordfreq import iter_wordlist

from .trajectory import PITCH, Keyboard, Swipe, normalize, valid_word


def vocabulary(count: int = 5000) -> list[str]:
    words = list(islice(filter(valid_word, iter_wordlist("en")), count))
    if len(set(words)) != count:
        raise ValueError("Insufficient distinct English words")
    return words


def generate(word: str, keyboard: Keyboard, rng: np.random.Generator) -> Swipe:
    """Draw a curved, time-varying path in key units and sample it like a touch device."""
    if not valid_word(word):
        raise ValueError("Unsupported word")
    targets = np.array([keyboard[c] for c in word]) * PITCH
    # Approximate training-set offsets in key units. Drift is shared by the gesture.
    targets += rng.normal([-0.05, 0.08], [0.12, 0.09])
    jitter = rng.normal(size=targets.shape) * [0.22, 0.13]
    jitter[-1] *= 1.35
    for i in range(1, len(word)):
        if word[i] == word[i - 1]:
            jitter[i] = 0.75 * jitter[i - 1] + 0.25 * jitter[i]
    targets += jitter

    pace = rng.lognormal(0, 0.26)
    if len(word) == 3:
        pace *= 0.88
    elif len(word) >= 6:
        pace *= 1.06
    segments = []
    for i, (a, b) in enumerate(zip(targets, targets[1:])):
        repeat = word[i] == word[i + 1]
        distance = np.linalg.norm(b - a)
        base_ms = 140 if repeat else 190 + 35 * distance
        steps = max(6, round(base_ms * pace * rng.uniform(0.8, 1.2) / 10))
        u = np.arange(steps)[:, None] / steps
        eased = u + rng.uniform(0.25, 0.75) * (u * u * (3 - 2 * u) - u)
        segment = a + eased * (b - a)
        if repeat:
            # Linger near the same key or draw a small loop without losing the second label.
            if rng.random() < 0.55:
                angle = rng.choice([-1, 1]) * 2 * np.pi * u
                segment += rng.uniform(0.09, 0.22) * np.hstack((np.sin(angle), 1 - np.cos(angle)))
        else:
            normal = np.array([a[1] - b[1], b[0] - a[0]]) / max(distance, 1e-6)
            segment += np.sin(np.pi * u) * rng.normal(0, 0.14) * normal
        segments.append(segment)

    xy = np.vstack([*segments, targets[-1]])
    # Round corners over a brief window, then add correlated motor noise and sensor jitter.
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    padded = np.pad(xy, ((6, 6), (0, 0)), mode="edge")
    xy = np.column_stack([np.convolve(v, kernel / kernel.sum(), "valid") for v in padded.T])
    knots = np.arange(0, len(xy), 7)
    time = np.arange(len(xy))
    for axis in xy.T:
        axis += np.interp(time, knots, rng.normal(0, 0.035, len(knots)))
    xy += rng.normal(0, 0.009, xy.shape)
    return normalize(word, np.column_stack([time * 10, np.clip(xy / PITCH, 0, 1)]))
