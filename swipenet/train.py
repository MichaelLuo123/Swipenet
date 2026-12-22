"""Equal-budget CTC experiments on synthetic only and two sizes of real-data mix."""

import argparse
import json
import platform
from time import perf_counter

import numpy as np
import torch

from .preprocess import OUT, SEED
from .fetch import RAW
from .network import HIDDEN, STEPS, SwipeNet, ctc, encode, update
from .prepare import RUN
from .trajectory import load_keyboard

SOURCES = {"synthetic": None, "mixed_small": "real_train", "mixed_large": "expanded"}
BATCH = 256
UPDATES = 196
EPOCHS = 12
LR = 0.004


def batches(size, count, rng):
    """Cycle shuffled indices without discarding the end of any permutation."""
    remaining = np.empty(0, dtype=np.int64)
    while True:
        if len(remaining) < count:
            remaining = np.concatenate([remaining, rng.permutation(size)])
        yield remaining[:count]
        remaining = remaining[count:]


def load_data(name):
    with np.load(OUT / f"{name}.npz", allow_pickle=False) as data:
        return torch.from_numpy(data["xy"]), data["word"]


def cache(model, name):
    xy, words = load_data(name)
    features = torch.cat([model.features(chunk) for chunk in xy.split(512)])
    return features, words


def train(name, device, keyboard, synthetic, dev):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = SwipeNet(keyboard)
    x, words = synthetic
    size = len(x)
    source = SOURCES[name]
    if source:
        real, labels = cache(model, source)
        x = torch.cat([x, real])
        words = np.concatenate([words, labels])
        real_ids = batches(len(real), BATCH // 2, np.random.default_rng(SEED + 1))
    synth_ids = batches(size, BATCH // 2 if source else BATCH, rng)
    targets, lengths = encode(words)
    x = x.to(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * UPDATES, eta_min=0.0003)
    dev_x, dev_y, dev_n = dev
    history = []
    directory = RUN / name
    directory.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start = perf_counter()
        total = 0
        for _ in range(UPDATES):
            indices = next(synth_ids)
            if source:
                indices = np.concatenate([indices, size + next(real_ids)])
            ids = torch.from_numpy(indices.copy())
            batch = x.index_select(0, ids.to(device))
            total += update(model, optimizer, batch, targets[ids], lengths[ids])
            schedule.step()
        if device == "mps":
            torch.mps.synchronize()
        seconds = perf_counter() - start
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model.logits(b).cpu() for b in dev_x.split(BATCH)])
            dev_loss = ctc(logits, dev_y, dev_n).item()
        if not np.isfinite([dev_loss, total]).all():
            raise ValueError("Nonfinite loss")
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, directory / f"{epoch}.pt")
        record = dict(epoch=epoch, train_ctc=total / UPDATES, validation_ctc=dev_loss,
                      seconds=seconds, final_lr=schedule.get_last_lr()[0])
        history.append(record)
        (directory / "history.json").write_text(json.dumps(history, indent=2))
        print(f"{name} {epoch:02} train {total / UPDATES:.4f} dev {dev_loss:.4f} {seconds:.2f}s",
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    device = parser.parse_args().device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    keyboard = load_keyboard(RAW / "qwerty.json")
    model = SwipeNet(keyboard)
    synthetic = cache(model, "augmented")
    dx, words = cache(model, "real_validation")
    dev = (dx.to(device), *encode(words))
    config = dict(seed=SEED, torch=str(torch.__version__), python=platform.python_version(),
                  numpy=np.__version__, os=platform.platform(), device=device, threads=4,
                  batch_size=BATCH, updates_per_epoch=UPDATES, epochs=EPOCHS,
                  optimizer="AdamW", learning_rate=LR, min_lr=0.0003, schedule="cosine",
                  clip_norm=5, steps=STEPS, hidden=HIDDEN, layers=1, bidirectional=True,
                  classes=27, parameters=sum(p.numel() for p in model.parameters()),
                  real_fraction={"synthetic": 0, "mixed_small": 0.5, "mixed_large": 0.5})
    (RUN / "config.json").write_text(json.dumps(config, indent=2))
    for name in SOURCES:
        train(name, device, keyboard, synthetic, dev)


if __name__ == "__main__":
    main()
