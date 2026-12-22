"""Plot the development history without touching any swipe records."""

import csv

from .plots import INK, TEAL, Figure
from .prepare import RUN
from .validate import read_json

SERIES = {
    "synthetic": ("Synthetic only", "#8454AE"),
    "mixed_small": ("Mix with 4,404 real", "#2C6FCC"),
    "mixed_large": ("Mix with 29,129 real", TEAL),
}


def main():
    validation = read_json(RUN / "validation.json")
    fig = Figure(figsize=(11, 7.2))
    fig.text(.07, .94, "SwipeNet   /   Training and validation", size=21, color=INK, weight="bold")
    fig.text(.07, .89, "Each run used 196 updates per epoch. Circles mark the selected checkpoints.",
             size=11, color="#50677D")
    accuracy = fig.add_axes([.075, .475, .80, .285])
    training = fig.add_axes([.075, .09, .37, .25])
    dev = fig.add_axes([.56, .09, .37, .25])
    for ax, title in [(accuracy, "Validation top-1 accuracy"), (training, "Training CTC loss"),
                      (dev, "Validation CTC loss")]:
        ax.set_title(title, loc="left", fontsize=12, color=INK, weight="bold", pad=10)
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.set_xlim(1, 12)
        ax.set_xlabel("Epoch", fontsize=9, color="#50677D")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors="#50677D", pad=6)
        ax.grid(axis="y", color="#E1E8EC")
    accuracy.set_ylim(57.5, 75.5)
    accuracy.set_yticks([58, 62, 66, 70, 74])
    accuracy.yaxis.set_major_formatter("{x:.0f}%")
    baseline = 100 * validation["baseline"]["top1"]
    accuracy.axhline(baseline, ls="--", lw=1.4, color="#6D7883")
    accuracy.text(12.18, baseline, f"{baseline:.2f}%  Geometry", va="center",
                  color="#50677D", size=9)
    data = []
    for name, (label, color) in SERIES.items():
        history = read_json(RUN / name / "validation.json")
        for row in history:
            data.append({"run": name, **row})
        epochs = [row["epoch"] for row in history]
        for ax, key in [(training, "train_ctc"), (dev, "validation_ctc")]:
            ax.plot(epochs, [row[key] for row in history], lw=2, color=color)
        accuracy.plot(epochs, [100 * row["top1"] for row in history], lw=2.4, color=color,
                      label=label)
        selected = validation["selected"][name]
        best = selected["top1"] * 100
        accuracy.scatter(selected["epoch"], best, color=color, edgecolor="white", s=75,
                         linewidth=1.4, zorder=4, clip_on=False)
        accuracy.text(12.18, best, f"{best:.2f}%  best", color=color, size=9, va="center")
    fig.legend(loc="upper left", bbox_to_anchor=(.06, .869), ncol=3, frameon=False,
               labelcolor=INK, fontsize=10)
    fig.savefig(RUN / "curves.png", dpi=150)
    with (RUN / "history.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
