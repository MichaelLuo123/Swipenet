"""Geometric retrieval and exact CTC scoring within a fixed word shortlist."""

import numpy as np
import torch

from .network import ctc, encode
from .trajectory import PITCH, Keyboard

SAMPLES = 32
SHORTLIST = 64


def arc(path: np.ndarray) -> np.ndarray:
    """Interpolate uniformly by distance travelled, in key units."""
    xy = path * PITCH
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    grid = np.linspace(0, distance[-1], SAMPLES)
    return np.column_stack([np.interp(grid, distance, v) for v in xy.T])


def vectors(paths):
    points = np.stack([arc(p) for p in paths]).astype(np.float32)
    # Weight each endpoint as four ordinary samples in squared-distance space.
    points[:, [0, -1]] *= 2
    return torch.from_numpy(points.reshape(len(points), -1))


class Dictionary:
    def __init__(self, words: list[str], keyboard: Keyboard):
        self.words = np.array(words)
        self.templates = vectors([np.stack([keyboard[c] for c in w]) for w in words])
        self.norms = self.templates.square().sum(1)
        self.labels, self.lengths = encode(words)

    def retrieve(self, xy: np.ndarray) -> torch.Tensor:
        q = vectors(xy)
        # The query's squared norm is constant across candidates.
        errors = self.norms - 2 * (q @ self.templates.T)
        # Stable ties favor the higher frequency rank, e.g. "of" vs "off".
        return errors.argsort(dim=1, stable=True)[:, :SHORTLIST].contiguous()

    def rerank(self, logits: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Sum all CTC alignments per candidate, including required blanks for doubles."""
        n, k = candidates.shape
        ids = candidates.flatten()
        cost = ctc(logits.repeat_interleave(k, dim=0), self.labels[ids],
                   self.lengths[ids], reduction="none").view(n, k)
        return candidates.gather(1, cost.argsort(dim=1, stable=True))

    @torch.inference_mode()
    def predict(self, xy: np.ndarray, model=None, k=3) -> np.ndarray:
        """Return ranked words for a batch of [64, 2] normalized gestures."""
        ids = self.retrieve(xy)
        if model is not None:
            ids = self.rerank(model(torch.as_tensor(xy, dtype=torch.float32)), ids)
        return self.words[ids[:, :k].numpy()]


def metrics(predictions, words, dictionary):
    known = np.isin(words, dictionary.words)
    hits = predictions[:, :3] == words[:, None]
    one = int(hits[:, 0].sum())
    three = int(hits.any(axis=1).sum())
    n = len(words)
    covered = int(known.sum())
    return dict(count=n, in_vocabulary=covered, coverage=covered / n,
                top1_correct=one, top3_correct=three, top1=one / n, top3=three / n,
                iv_top1=one / covered if covered else None,
                iv_top3=three / covered if covered else None)
