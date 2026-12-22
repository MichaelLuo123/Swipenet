"""Warm, CPU-only, batch-one latency from normalized xy to three ranked words."""

from time import perf_counter_ns

import numpy as np
import torch

from .export import checkpoint, session
from .fetch import RAW
from .prepare import RUN
from .preprocess import SEED
from .ranking import Dictionary
from .synthetic import vocabulary
from .train import SOURCES, load_data
from .trajectory import load_keyboard
from .validate import load_model, read_json, write_json


def measure(predict, inputs):
    elapsed = []
    for i, xy in enumerate(inputs):
        start = perf_counter_ns()
        predict(xy[None])
        if i >= 32:
            elapsed.append((perf_counter_ns() - start) / 1e6)
    return dict(n=len(elapsed), median_ms=float(np.median(elapsed)),
                p95_ms=float(np.percentile(elapsed, 95)), mean_ms=float(np.mean(elapsed)))


def main():
    torch.set_num_threads(1)
    xy, _ = load_data("real_validation")
    indices = np.random.default_rng(SEED).permutation(len(xy))[:544]
    inputs = xy.numpy()[indices]
    keyboard = load_keyboard(RAW / "qwerty.json")
    dictionary = Dictionary(vocabulary(), keyboard)
    report = read_json(RUN / "validation.json")
    shared = dictionary.templates.nbytes + dictionary.norms.nbytes
    result = dict(cpu_threads=1, batch_size=1, warmup=32, template_bytes=shared,
                  words_bytes=dictionary.words.nbytes,
                  neural_target_bytes=dictionary.labels.nbytes + dictionary.lengths.nbytes,
                  geometric=measure(dictionary.predict, inputs))
    for name in SOURCES:
        ckpt = checkpoint(name, report)
        model = load_model(ckpt, keyboard)
        history = read_json(RUN / name / "history.json")
        epoch = report["selected"][name]["epoch"]
        result[name] = dict(
            **measure(lambda x: dictionary.predict(x, model), inputs),
            checkpoint_bytes=ckpt.stat().st_size,
            full_training_seconds=sum(row["seconds"] for row in history),
            selected_training_seconds=sum(row["seconds"] for row in history[:epoch]),
        )
    runtime = session(RUN / "swipenet.onnx")

    def onnx_encoder(batch):
        return torch.from_numpy(runtime.run(["logits"], {"xy": batch.numpy()})[0])

    result["onnx"] = measure(lambda x: dictionary.predict(x, onnx_encoder), inputs)
    write_json(RUN / "benchmark.json", result)
    print(result)


if __name__ == "__main__":
    main()
