"""Small English swipe encoder. Class 0 is the CTC blank, 1..26 are a..z."""

import string

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .trajectory import FRAMES, PITCH, Keyboard

STEPS = FRAMES // 2
HIDDEN = 64


def encode(words) -> tuple[torch.Tensor, torch.Tensor]:
    seq = [[ord(c) - 96 for c in w] for w in words]
    lengths = torch.tensor([len(s) for s in seq])
    padded = np.zeros((len(seq), int(lengths.max())), dtype=np.int64)
    for i, s in enumerate(seq):
        required = len(s) + sum(a == b for a, b in zip(s, s[1:]))
        if not s or min(s) < 1 or max(s) > 26 or required > STEPS:
            raise ValueError("Invalid CTC target")
        padded[i, :len(s)] = s
    return torch.from_numpy(padded), lengths


class SwipeNet(nn.Module):
    def __init__(self, keyboard: Keyboard, hidden: int = HIDDEN):
        super().__init__()
        centers = np.stack([keyboard[c] for c in string.ascii_lowercase]) * PITCH
        self.register_buffer("centers", torch.tensor(centers, dtype=torch.float32))
        self.register_buffer("pitch", torch.tensor(PITCH, dtype=torch.float32))
        self.lstm = nn.LSTM(32, hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(2 * hidden, 27)
        with torch.no_grad():
            self.classifier.bias[0] = 3.0

    def features(self, xy):
        # Pool pairs of adjacent frames. Key distances use the keyboard's aspect ratio.
        pos = (xy[:, ::2] + xy[:, 1::2]) * 0.5
        scaled = pos * self.pitch
        dist2 = (scaled.unsqueeze(2) - self.centers).square().sum(-1)
        proximity = 4 * torch.exp(-1.8 * dist2)
        velocity = scaled[:, 1:] - scaled[:, :-1]
        prev = F.pad(velocity, (0, 0, 1, 0))
        nxt = F.pad(velocity, (0, 0, 0, 1))
        return torch.cat([proximity, pos * 2 - 1, prev, nxt], dim=-1)

    def logits(self, features):
        return self.classifier(self.lstm(features)[0])

    def forward(self, xy):
        return self.logits(self.features(xy))


def ctc(logits, labels, lengths, reduction="mean"):
    # CPU loss works with MPS encoders too. The device copy remains differentiable.
    batch, steps, _ = logits.shape
    scores = logits.cpu().log_softmax(-1).transpose(0, 1)
    return F.ctc_loss(scores, labels, torch.full((batch,), steps), lengths, reduction=reduction)


def update(model, optimizer, features, labels, lengths):
    optimizer.zero_grad(set_to_none=True)
    logits = model.logits(features)
    loss = ctc(logits, labels, lengths)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()
