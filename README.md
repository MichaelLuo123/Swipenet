# SwipeNet

SwipeNet ranks English words from a single QWERTY swipe. A geometric search finds plausible words, then a 53,659-parameter bidirectional LSTM scores their character sequences with CTC. The [ONNX encoder](results/milestone2/swipenet.onnx) accepts normalized coordinates. Dictionary search and CTC decoding currently run in Python.

## Does adding real data help?

In this experiment, mixing real gestures into training improved top-1 accuracy by **7.75 percentage points** over synthetic-only training and **11.29 points** over geometric matching on unseen sessions.

| Method | Test top-1 | Test top-3 | In-vocabulary top-1 | Median latency | P95 latency | Training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometric matching | 62.43% | 73.43% | 77.08% | 0.37 ms | 0.42 ms | No training |
| BiLSTM · synthetic | 65.98% | 77.10% | 81.45% | 1.34 ms | 1.51 ms | 33.35 s |
| BiLSTM · synthetic + real | **73.72%** | **78.91%** | **91.02%** | 1.36 ms | 1.61 ms | 34.30 s |

All methods used the same fixed 5,000-word dictionary. It covered **38,822 of 47,930** eligible test swipes (81.00%). The first two accuracy columns count every out-of-vocabulary swipe as a miss. Those 9,108 swipes account for 72.3% of the mixed model's 12,594 top-1 errors. Metrics are per gesture, so longer sessions contribute more weight.

The [official FUTO swipe-1 test file](https://huggingface.co/datasets/futo-org/swipe.futo.org) contained 49,970 records. The preprocessing rules excluded 2,040 before scoring. The remaining gestures span 675 sessions. All 697 observed test session IDs were disjoint from the training and validation samples. [FUTO groups by session](https://arxiv.org/html/2606.25247v1#S3.SS6), so one person could appear in multiple sessions. These results come from one seed and one evaluation of the frozen configurations.

[Official test counts](results/milestone2/test.json) · [Frozen configuration and hashes](results/milestone2/frozen.json) · [Latency and sizes](results/milestone2/benchmark.json)

## Training and selection

We generated ten distinct gestures for each word, with variable speeds, key offsets, curved paths, motor noise and repeated-letter motion. The generator uses approximate timing and offsets from real training data. The synthetic-only network saw no recorded trajectories during optimization. All runs used real validation data for checkpoint selection.

| Training set | Kept real sessions | Selected epoch | Validation top-1 | Validation top-3 |
| --- | ---: | ---: | ---: | ---: |
| Geometry only | — | — | 59.59% | 71.62% |
| 50,000 synthetic | — | 4 | 65.09% | 76.81% |
| Synthetic + 4,404 real | 48 | 10 | 70.52% | 78.14% |
| Synthetic + 29,129 real | 328 | 11 | **73.51%** | **79.72%** |

Expanding the training prefix from 32 MiB to 192 MiB improved validation top-1 by 2.99 points. Each mix used 128 synthetic and 128 real examples per update, so expanding the pool increased diversity at a fixed budget. Validation used the same 1,272 swipes from 25 sessions throughout. Checkpoints were selected by top-1, breaking ties by top-3 and then earlier epoch. Only the better of the two mixed runs progressed to the official test.

![Training and validation curves for all three neural runs](results/milestone2/curves.png)

- **Geometry.** Resample each trace and each word's key-center polyline at 32 equal arc-length intervals in key units. Rank by squared distance with fourfold endpoint weights. Exact ties favor word frequency order.
- **Encoder.** Pool adjacent pairs of the 64 input points. Each of the 32 frames contains two coordinates, incoming and outgoing velocity, and proximity to 26 keys. One bidirectional LSTM layer with 64 hidden units per direction predicts 27 logits per frame, including blank.
- **Decoding.** Both neural models rerank the same 64 geometric candidates by total CTC alignment probability. This limits computation and prevents recovery of a correct word omitted by retrieval. No evaluation labels were added to the dictionary.
- **Optimization.** Seed 42, 12 epochs of 196 updates, batch size 256, AdamW, cosine learning rate from 0.004 to 0.0003 and gradient clipping at 5. Every run used 2,352 updates. The M2 Pro ran the encoder on Metal and the differentiable CTC loss on CPU. Full-run times sum the optimization loops and exclude data preparation, validation and checkpoint writes. Hardware and software changes may affect timings and exact weights.

[Run settings](results/milestone2/config.json) · [Data counts](results/milestone2/data.json) · [Per-epoch metrics](results/milestone2/history.csv) · [Validation results](results/milestone2/validation.json)

## Inference and export

Latency covers one normalized swipe through ranked words, including retrieval and CTC where applicable. The benchmark used one CPU thread on an Apple M2 Pro, 32 warm-ups and 512 validation swipes. The table uses PyTorch for both neural rows. With the ONNX Runtime CPU encoder and the same Python decoder, the winning pipeline measured **0.84 ms median** and **1.00 ms P95**. Browser performance remains unmeasured.

The winning PyTorch checkpoint is 218,597 bytes and the synthetic checkpoint is 218,515 bytes. The exported ONNX graph is **223,185 bytes**. All methods also use 1,300,000 bytes of template vectors and norms plus a 300,000-byte word array. Neural ranking uses another 640,000 bytes of encoded targets. These figures exclude runtime and object overhead.

The ONNX input is float32 `xy` of shape `[batch, 64, 2]`. Output `logits` has shape `[batch, 32, 27]`, with blank at 0 and a–z at 1–26. [Export verification](results/milestone2/export.json) matched all three ordered predictions on all 1,272 validation swipes. Maximum absolute logit difference was 0.00000954.

## Run locally

Use Python 3.12 and curl from the repository root. The first commands prepare the original sample and keyboard. No model training is required to try the checked-in encoder.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m swipenet.fetch
python -m swipenet
```

```python
import numpy as np
from swipenet.predict import Predictor

decoder = Predictor()
with np.load("data/processed/synthetic_train.npz") as data:
    swipe = data["xy"][data["word"] == "school"][0]
print(decoder.top3(swipe))  # ['school', 'soil', 'al']
```

To reproduce the development experiment, run the following commands in order. The smoke check overfits 32 examples. Training automatically selects Metal where available and accepts `--device cpu`. Outputs stay in the ignored `artifacts/` directory, separate from the published snapshot.

```sh
python -m swipenet.prepare
python -m swipenet.smoke
python -m swipenet.train
python -m swipenet.validate
python -m swipenet.export
python -m swipenet.benchmark
python -m swipenet.curves
python -m unittest discover -s tests -v
```

The development commands never request test data. [The final evaluator](swipenet/final.py) reproduced validation scores and froze the chosen weights, code, dictionary and export hashes before fetching the pinned test file. It refuses a repeat when the local test report exists. Use the saved test report for this milestone.

See [data preparation and credits](docs/data.md) for filtering, visualization, [FUTO's MIT license](https://huggingface.co/datasets/futo-org/swipe.futo.org/blob/main/LICENSE) and wordfreq attribution. Raw recordings, identifiers, derived arrays and per-example results stay out of Git.
