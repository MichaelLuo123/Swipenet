# SwipeNet

SwipeNet prepares English QWERTY gestures for word recognition. This first milestone puts recorded and simulated swipes into the same coordinate and time format. A classical baseline, bidirectional LSTM with CTC decoding, and browser inference with ONNX are future work.

![Four synthetic swipe paths for water, coffee, music and school. Green circles mark the start and orange squares mark the end.](docs/synthetic.png)

## Reproduce the sample

Run from the repository root with Python 3.12 and curl. The data pipeline needs no Node.js packages or GPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m swipenet.fetch
python -m swipenet
python -m unittest discover -s tests -v
```

The fetcher downloads 32 MiB of training JSONL and 8 MiB of validation JSONL, plus the keyboard and license. It checks the SHA-256 of every file against [the pinned manifest](swipenet/fetch.py). Subsequent runs use the local cache. The build and tests run offline. Three snapshot tests require the build outputs and skip if the output directory is absent.

## Verified sample

| Split | Complete source rows | Kept swipes | Distinct words | Kept sessions | With adjacent repeats |
| --- | ---: | ---: | ---: | ---: | ---: |
| FUTO training | 5,796 | 4,404 | 2,050 | 48 | 454 |
| FUTO validation | 1,512 | 1,272 | 731 | 25 | 110 |
| Synthetic training | — | 5,000 | 5,000 | — | 821 |

These are **consecutive prefixes** of the two files. Session sizes vary widely, so these measurements describe only this sample. The reader drops a partial line at each range boundary. Of the complete records, 1,433 had FUTO's potentially invalid sentence flag, 195 had unsupported labels, two were too short and two exceeded the coordinate tolerance.

**Split integrity.** [FUTO swipe-1](https://huggingface.co/datasets/futo-org/swipe.futo.org) uses [session-disjoint partitions](https://arxiv.org/html/2606.25247v1#S3.SS6). SwipeNet checks all 52 observed training sessions against all 26 validation sessions before exporting. There were zero shared sessions and zero duplicate normalized paths across the exports. A person can contribute under multiple sessions. Words can recur across splits. Synthetic examples are training-only, with vocabulary drawn independently of the swipe files. The fetcher has no test-file entry.

**Geometry and timing.** Each JSONL record supplies a word, session and ordered touch events. FUTO records millisecond timestamps and already-normalized x and y coordinates, with the origin at the top left. The loader checks the positions and sizes of all 26 keys in the [published layout](https://huggingface.co/datasets/futo-org/swipe.futo.org/blob/main/swipe-5/layouts/qwerty.json), including the staggered rows. For the real training sample, median distances to the first and last target keys were 0.259 and 0.306 in key units. Synthetic medians were 0.261 and 0.315. Distances use 10 key widths horizontally and three row heights vertically.

**Simulation.** The generator uses seed 42 and the first 5,000 eligible English entries in wordfreq. It varies pace, bends segments, smooths corners and adds gesture offsets, key targeting errors, correlated motion noise and sensor jitter. Repeated letters introduce a dwell or small loop. Parameters approximate training-set timing and offsets. The median word length was six letters for synthetic swipes and five for real training swipes. Overall median durations were 1,600 ms synthetic and 1,064.5 ms recorded in training. For five-letter words they were 1,210 ms and 1,195.5 ms respectively. Similar medians alone cannot establish realism.

## Data contract

- Lowercase the label and strip edge punctuation. Require at least two ASCII letters. Reserve enough CTC frames for a blank between identical neighboring letters.
- Reject missing sessions, malformed data, nonfinite points, backwards time, zero duration and stationary gestures. Keep the last event at each tied timestamp. Reject coordinates outside `[-0.2, 1.2]` and clip smaller excursions after interpolation.
- Interpolate x and y at 64 uniformly spaced fractions of elapsed time. This retains pauses and absolute key locations. No statistics are fitted across splits.
- Keep all raw files, derived arrays, session information and plots of real gestures under Git-ignored `data/`. Only synthetic trajectories appear in the repository preview.

The build writes `real_train.npz`, `real_validation.npz` and `synthetic_train.npz` under `data/processed/`. Each contains only `xy` (float32, N × 64 × 2 in [0, 1]), `duration_ms` (float32, N) and `word` (Unicode, N). The same folder contains `summary.json`, `synthetic.png` and `comparison.png`. The comparison pairs training gestures with synthetic examples of the same words.

```python
import numpy as np

with np.load("data/processed/real_train.npz", allow_pickle=False) as train:
    print(train["xy"].shape)  # (4404, 64, 2)
```

## Data credits

FUTO publishes the swipe data and keyboard geometry under the [MIT license](https://huggingface.co/datasets/futo-org/swipe.futo.org/blob/main/LICENSE), copyright 2025 FUTO. The fetcher stores a copy in `data/raw/FUTO-LICENSE`. See [FUTO Swipe](https://arxiv.org/abs/2606.25247) for the collection process and limitations.

The frequency ranking comes from Robyn Speer's [wordfreq](https://doi.org/10.5281/zenodo.7199437) 3.1.1. Its [license and source credits](https://pypi.org/project/wordfreq/3.1.1/#license) cover Apache-2.0 code and CC BY-SA 4.0 data, including OpenSubtitles and the freely available SUBTLEX resources by Marc Brysbaert and colleagues. The word list is generated locally.
