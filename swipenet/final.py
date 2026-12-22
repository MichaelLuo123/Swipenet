"""Verify the final evaluation procedure on validation, then run it once on test."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .export import checkpoint
from .fetch import FILES, RAW, REVISION, fetch, verify
from .futo import check_splits, read_prefix
from .prepare import RUN, TRAIN
from .ranking import Dictionary, SHORTLIST, metrics
from .synthetic import vocabulary
from .trajectory import load_keyboard
from .validate import candidates_for, load_model, rank_batches, read_json, write_json

TEST = {
    "test.jsonl": (
        "test.jsonl", 269612671,
        "d4e42e34ced1cae925a5ec94672bdaf48b4532598a1e39d72884f9c7b588721e",
    )
}
LOCK = RUN / "frozen.json"
RESULT = RUN / "test.json"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def manifest(report, words):
    sources = Path(__file__).parent
    files = ["futo.py", "trajectory.py", "network.py", "ranking.py", "validate.py", "final.py"]
    names = ["synthetic", report["mixed"]]
    return {
        "revision": REVISION,
        "test_sha256": TEST["test.jsonl"][2],
        "dictionary_sha256": hashlib.sha256("\n".join(words).encode()).hexdigest(),
        "shortlist": SHORTLIST,
        "source_sha256": {file: digest(sources / file) for file in files},
        "run_sha256": {file: digest(RUN / file) for file in
                       ["config.json", "validation.json", "swipenet.onnx"]},
        "models": {name: dict(epoch=report["selected"][name]["epoch"],
                              sha256=digest(checkpoint(name, report))) for name in names},
    }


def evaluate(split, dictionary, models):
    xy = torch.from_numpy(np.stack([s.xy for s in split.swipes]))
    words = np.array([s.word for s in split.swipes])
    ids = candidates_for(dictionary, xy)
    scores = {"geometric": metrics(dictionary.words[ids[:, :3].numpy()], words, dictionary)}
    for name, model in models.items():
        preds = rank_batches(model, dictionary, xy, ids)
        scores[name] = metrics(preds, words, dictionary)
    return dict(complete_records=len(words) + split.rejected.total(), rejected=dict(split.rejected),
                sessions_seen=len(split.sessions), sessions_kept=len(split.accepted_sessions),
                distinct_words=len(set(words)), scores=scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "test"))
    stage = parser.parse_args().stage
    if RESULT.exists():
        raise SystemExit("Official evaluation already recorded. Refusing to rerun.")
    torch.set_num_threads(4)
    for files in (FILES, TRAIN):
        for name in files:
            verify(RAW / name, files)
    report = read_json(RUN / "validation.json")
    words = vocabulary()
    config = manifest(report, words)
    keyboard = load_keyboard(RAW / "qwerty.json")
    dictionary = Dictionary(words, keyboard)
    models = {name: load_model(checkpoint(name, report), keyboard) for name in config["models"]}
    train = read_prefix(RAW / "train192.prefix")
    dev = read_prefix(RAW / "dev.prefix")
    check_splits(train, dev)
    if stage == "freeze":
        # Dry run the same path, including loading the chosen checkpoint files.
        validation = evaluate(dev, dictionary, models)
        for name, scores in validation["scores"].items():
            prior = report["baseline"] if name == "geometric" else report["selected"][name]
            if any(prior[key] != value for key, value in scores.items()):
                raise ValueError("Validation could not be reproduced")
        write_json(LOCK, config)
        print("Validation reproduced. Frozen settings:", LOCK)
        return
    if not LOCK.exists() or read_json(LOCK) != config:
        raise SystemExit("Missing or changed evaluation settings. Test access blocked.")
    fetch(files=TEST)
    test = read_prefix(RAW / "test.jsonl", complete=True)
    check_splits(train, test)
    check_splits(dev, test)
    result = evaluate(test, dictionary, models)
    result["shared_sessions"] = len(test.sessions & (train.sessions | dev.sessions))
    result["frozen_sha256"] = digest(LOCK)
    write_json(RESULT, result)
    print(result)


if __name__ == "__main__":
    main()
