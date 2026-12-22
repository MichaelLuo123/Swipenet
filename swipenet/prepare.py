"""Extend the training sets without changing the original development split."""

import json
from pathlib import Path

import numpy as np

from .preprocess import OUT, SEED, describe, save, summarize
from .fetch import FILES, RAW, fetch
from .futo import check_splits, read_prefix
from .synthetic import generate, vocabulary
from .trajectory import load_keyboard

TRAIN = {
    "train192.prefix": (
        "train.jsonl", 192 * 1024**2,
        "d3b64024dd3768b63b867fb174680967b4bc7543f0138bf548c028e92d127938",
    )
}
REPEATS = 10
RUN = Path("artifacts")


def main():
    fetch(files={**FILES, **TRAIN})
    keyboard = load_keyboard(RAW / "qwerty.json")
    real = read_prefix(RAW / "train192.prefix")
    dev = read_prefix(RAW / "dev.prefix")
    check_splits(real, dev)
    rng = np.random.default_rng(SEED)
    words = vocabulary()
    synthetic = [generate(w, keyboard, rng) for _ in range(REPEATS) for w in words]
    traces = {s.xy.tobytes() for s in synthetic}
    if len(traces) != len(synthetic) or any(
        s.xy.tobytes() in traces for split in (real, dev) for s in split.swipes
    ):
        raise ValueError("Repeated synthetic trajectory")
    save(OUT / "expanded.npz", real.swipes)
    save(OUT / "augmented.npz", synthetic)
    RUN.mkdir(exist_ok=True)
    report = {
        "real": describe(real, keyboard),
        "synthetic": summarize(synthetic, keyboard),
        "shared_sessions": len(real.sessions & dev.sessions),
        "variants_per_word": REPEATS,
    }
    body = json.dumps(report, indent=2)
    (RUN / "data.json").write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
