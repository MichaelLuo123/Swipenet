"""Select checkpoints on the development prefix only."""

import json
from pathlib import Path

import numpy as np
import torch

from .fetch import RAW
from .network import SwipeNet
from .prepare import RUN
from .ranking import Dictionary, SHORTLIST, metrics
from .synthetic import vocabulary
from .train import EPOCHS, SOURCES, load_data
from .trajectory import load_keyboard

BATCH_EVAL = 64


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_model(path, keyboard):
    model = SwipeNet(keyboard)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def candidates_for(dictionary, xy):
    return torch.cat([dictionary.retrieve(batch.numpy()) for batch in xy.split(BATCH_EVAL)])


@torch.inference_mode()
def rank_batches(model, dictionary, xy, candidates):
    results = []
    for batch, ids in zip(xy.split(BATCH_EVAL), candidates.split(BATCH_EVAL), strict=True):
        results.append(dictionary.rerank(model(batch), ids)[:, :3])
    return dictionary.words[torch.cat(results).numpy()]


def score(row):
    return row["top1_correct"], row["top3_correct"]


def main():
    torch.set_num_threads(4)
    keyboard = load_keyboard(RAW / "qwerty.json")
    dictionary = Dictionary(vocabulary(), keyboard)
    xy, words = load_data("real_validation")
    candidates = candidates_for(dictionary, xy)
    baseline = metrics(dictionary.words[candidates[:, :3].numpy()], words, dictionary)
    print("geometric", baseline, flush=True)
    selected = {}
    for name in SOURCES:
        folder = RUN / name
        history = read_json(folder / "history.json")
        if len(history) != EPOCHS:
            raise RuntimeError("Incomplete training run")
        for row in history:
            model = load_model(folder / f"{row['epoch']}.pt", keyboard)
            preds = rank_batches(model, dictionary, xy, candidates)
            row.update(metrics(preds, words, dictionary))
            print(f"{name} {row['epoch']:02} {row['top1']:.4f} {row['top3']:.4f}", flush=True)
        write_json(folder / "validation.json", history)
        selected[name] = max(history, key=score)
    mixed = max(("mixed_small", "mixed_large"), key=lambda n: score(selected[n]))
    winner = max(("synthetic", mixed), key=lambda n: score(selected[n]))
    report = dict(dictionary_size=len(dictionary.words), shortlist=SHORTLIST, baseline=baseline,
                  selected=selected, mixed=mixed, best_neural=winner)
    write_json(RUN / "validation.json", report)
    print("Selected:", mixed, winner)


if __name__ == "__main__":
    main()
