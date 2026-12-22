"""Rank words from the packaged ONNX encoder and the shared local dictionary."""

from pathlib import Path

import numpy as np
import torch

from .export import session
from .fetch import RAW
from .ranking import Dictionary
from .synthetic import vocabulary
from .trajectory import FRAMES, load_keyboard

MODEL = Path(__file__).resolve().parents[1] / "results/milestone2/swipenet.onnx"


class Predictor:
    def __init__(self, model: Path = MODEL):
        self.runtime = session(model)
        self.dictionary = Dictionary(vocabulary(), load_keyboard(RAW / "qwerty.json"))

    def logits(self, xy):
        out = self.runtime.run(["logits"], {"xy": xy.numpy()})[0]
        return torch.from_numpy(out)

    def top3(self, xy):
        """Predict a single trajectory with 64 normalized (x, y) samples."""
        xy = np.asarray(xy, dtype=np.float32)
        if xy.shape != (FRAMES, 2) or not ((xy >= 0) & (xy <= 1)).all():
            raise ValueError("Expected a finite [64, 2] trajectory in [0, 1]")
        return self.dictionary.predict(xy[None], self.logits)[0].tolist()
