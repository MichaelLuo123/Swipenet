"""Produce local-only ONNX references for the browser check. No test access."""

import json
from pathlib import Path

import numpy as np
import torch

from .fetch import RAW
from .predict import Predictor
from .ranking import Dictionary, metrics
from .synthetic import vocabulary
from .trajectory import load_keyboard
from .validate import candidates_for, rank_batches

CACHE = Path("artifacts/web")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = Predictor()
    with np.load("data/processed/real_validation.npz", allow_pickle=False) as data:
        xy = torch.from_numpy(data["xy"])
        words = data["word"]
    keyboard = load_keyboard(RAW / "qwerty.json")
    reference = {"xy": xy.flatten().tolist(), "runs": []}
    for n in (5000, 20000):
        lexicon = vocabulary(n)
        dictionary = Dictionary(lexicon, keyboard)
        candidates = candidates_for(dictionary, xy)
        ranked = rank_batches(model.logits, dictionary, xy, candidates)
        scores = metrics(ranked, words, dictionary)
        print(n, scores)
        (CACHE / f"{n}.txt").write_text("\n".join(lexicon) + "\n")
        reference["runs"].append(dict(size=n, scores=scores, ranked=ranked.tolist()))
    (CACHE / "validation.json").write_text(json.dumps(reference))


if __name__ == "__main__":
    main()
