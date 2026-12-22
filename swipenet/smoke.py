"""Overfit a tiny training batch before committing to longer runs."""

from time import perf_counter

import numpy as np
import torch

from .preprocess import OUT
from .fetch import RAW
from .network import SwipeNet, encode, update
from .trajectory import load_keyboard


def smoke(device):
    torch.manual_seed(42)
    model = SwipeNet(load_keyboard(RAW / "qwerty.json"))
    with np.load(OUT / "synthetic_train.npz") as data:
        words = data["word"][:32]
        xy = torch.from_numpy(data["xy"][:32])
    features = model.features(xy).to(device)
    labels, lengths = encode(words)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    start = perf_counter()
    for i in range(120):
        loss = update(model, optimizer, features, labels, lengths)
        if i == 0:
            first = loss
    with torch.no_grad():
        paths = model.logits(features).argmax(-1).cpu()
        decoded = ["".join(chr(k + 96) for k in p.unique_consecutive().tolist() if k) for p in paths]
    correct = int(np.sum(decoded == words))
    print(device, "CTC", round(first, 4), "->", round(loss, 4), "greedy", correct,
          "/32 in", round(perf_counter() - start, 2), "s", flush=True)
    if loss >= first * 0.2 or correct < 28:
        raise RuntimeError("Overfit check failed")
    x = features.repeat(8, 1, 1)
    y, n = labels.repeat(8, 1), lengths.repeat(8)
    for i in range(13):
        if i == 3:
            start = perf_counter()
        update(model, optimizer, x, y, n)
    print(device, "batch 256 ms", round(100 * (perf_counter() - start), 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    smoke("cpu")
    if torch.backends.mps.is_available():
        smoke("mps")
