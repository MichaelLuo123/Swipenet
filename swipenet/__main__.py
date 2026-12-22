"""Build local arrays, a data-quality report and previews without accessing the network."""

import json
from pathlib import Path

import numpy as np

from .fetch import FILES, RAW, REVISION, verify
from .futo import Split, check_splits, read_prefix
from .plots import preview
from .synthetic import generate, vocabulary
from .trajectory import FRAMES, PITCH, Keyboard, Swipe, load_keyboard

OUT = Path("data/processed")
SEED = 42


def summarize(swipes: list[Swipe], keyboard: Keyboard) -> dict:
    def endpoint_error(i: int) -> float:
        offsets = [(s.xy[i] - keyboard[s.word[i]]) * PITCH for s in swipes]
        return round(float(np.median(np.linalg.norm(offsets, axis=1))), 3)

    return {
        "swipes": len(swipes),
        "unique_words": len({s.word for s in swipes}),
        "with_adjacent_repeat": sum(
            any(a == b for a, b in zip(s.word, s.word[1:])) for s in swipes
        ),
        "median_duration_ms": float(np.median([s.duration_ms for s in swipes])),
        "median_start_error_keys": endpoint_error(0),
        "median_end_error_keys": endpoint_error(-1),
    }


def describe(split: Split, keyboard: Keyboard) -> dict:
    return {
        "complete_records": len(split.swipes) + split.rejected.total(),
        "discarded_partial_tail": split.partial_tail,
        "sessions_seen": len(split.sessions),
        "sessions_kept": len(split.accepted_sessions),
        "rejected": dict(split.rejected),
        **summarize(split.swipes, keyboard),
    }


def save(path: Path, swipes: list[Swipe]) -> None:
    # Explicit allowlist. No source identifiers, absolute timestamps or device metadata.
    np.savez_compressed(
        path,
        xy=np.stack([s.xy for s in swipes]),
        word=np.array([s.word for s in swipes]),
        duration_ms=np.array([s.duration_ms for s in swipes], dtype=np.float32),
    )


def main() -> None:
    for name in FILES:
        verify(RAW / name)
    keyboard = load_keyboard(RAW / "qwerty.json")
    train = read_prefix(RAW / "train.prefix")
    validation = read_prefix(RAW / "dev.prefix")
    check_splits(train, validation)
    if len(train.swipes) < 100:
        raise ValueError("Insufficient usable FUTO training swipes")

    rng = np.random.default_rng(SEED)
    synthetic = [generate(word, keyboard, rng) for word in vocabulary()]
    report = {
        "futo_revision": REVISION,
        "frames": FRAMES,
        "synthetic_seed": SEED,
        "shared_sessions": len(train.sessions & validation.sessions),
        "real_train": describe(train, keyboard),
        "real_validation": describe(validation, keyboard),
        "synthetic_train": summarize(synthetic, keyboard),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "real_train.npz", train.swipes)
    save(OUT / "real_validation.npz", validation.swipes)
    save(OUT / "synthetic_train.npz", synthetic)
    preview(OUT / "synthetic.png", keyboard, synthetic)
    preview(OUT / "comparison.png", keyboard, synthetic, train.swipes)
    summary = json.dumps(report, indent=2)
    (OUT / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
