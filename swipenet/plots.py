"""Trajectory previews. Only the all-synthetic figure is suitable for version control."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("data/.matplotlib").resolve()))

from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from .trajectory import PITCH, Keyboard, Swipe

INK = "#142D44"
TEAL = "#008478"
ORANGE = "#E75A28"
SPECTRUM = LinearSegmentedColormap.from_list("path", [TEAL, "#266ACE", "#7D4AB7", ORANGE])


def panel(ax, swipe: Swipe, keyboard: Keyboard) -> None:
    ax.set(xlim=(-0.05, 10.05), ylim=(3.05, -0.05), aspect="equal")
    ax.set_axis_off()
    for letter, center in keyboard.items():
        x, y = center * PITCH
        active = letter in swipe.word
        ax.add_patch(FancyBboxPatch(
            (x - 0.465, y - 0.46), 0.93, 0.92, boxstyle="round,pad=0,rounding_size=.12",
            facecolor="#E0EAF5" if active else "#F1F4F7", edgecolor="none",
        ))
        ax.text(x - 0.22, y - 0.20, letter.upper(), ha="center", va="center", fontsize=10,
                color=INK if active else "#728599", weight="bold" if active else "normal")

    xy = swipe.xy * PITCH
    segments = list(zip(xy, xy[1:]))
    ax.add_collection(LineCollection(segments, array=list(range(len(segments))), cmap=SPECTRUM,
                                     linewidth=2.7, capstyle="round", zorder=4))
    for i, marker, color in [(0, "o", TEAL), (-1, "s", ORANGE)]:
        ax.scatter(*xy[i], s=72, marker=marker, color=color, edgecolors="white", linewidths=1.5,
                   zorder=5)


def preview(path: Path, keyboard: Keyboard, synthetic: list[Swipe],
            train: list[Swipe] | None = None) -> None:
    generated = {s.word: s for s in synthetic}
    if train is None:
        title = "Synthetic swipe trajectories"
        rows = [[generated[a], generated[b]] for a, b in [("water", "coffee"), ("music", "school")]]
    else:
        title = "Recorded and synthetic trajectories"
        recorded = {s.word: s for s in reversed(train)}
        rows = [[recorded[w], generated[w]] for w in ("water", "music", "school")]
    fig = Figure(figsize=(12, 1.3 + 2.4 * len(rows)), facecolor="white")
    height = fig.get_figheight()
    fig.text(0.04, 1 - 0.37 / height, "SWIPENET    /    ENGLISH QWERTY", color=TEAL,
             fontsize=10, weight="bold")
    fig.text(0.04, 1 - 0.84 / height, title, color=INK, fontsize=22, weight="bold")
    for x, label, color in [(0.81, "●  Start", TEAL), (0.90, "■  End", ORANGE)]:
        fig.text(x, 1 - 0.80 / height, label, color=color, fontsize=11, weight="bold")
    for r, pair in enumerate(rows):
        for c, swipe in enumerate(pair):
            left = 0.04 + c * 0.48
            top = 1 - (1.38 + r * 2.4) / height
            tag = "" if train is None else ("  /  FUTO train" if c == 0 else "  /  Synthetic")
            fig.text(left, top, swipe.word + tag, fontsize=13, weight="bold", color=INK)
            fig.text(left + 0.44, top, f"{swipe.duration_ms / 1000:.2f} s",
                     ha="right", fontsize=11, color="#536980")
            ax = fig.add_axes([left, top - 1.76 / height, 0.44, 1.60 / height])
            panel(ax, swipe, keyboard)
    fig.savefig(path, dpi=160)
