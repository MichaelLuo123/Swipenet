"""Offline checks on the pinned sample after running python -m swipenet."""

import json
import unittest
from pathlib import Path

import numpy as np

from swipenet.fetch import RAW
from swipenet.futo import check_splits, read_prefix
from swipenet.trajectory import FRAMES, load_keyboard, valid_word

OUT = Path("data/processed")


@unittest.skipUnless(OUT.is_dir(), "Run python -m swipenet to build the snapshot")
class SnapshotTests(unittest.TestCase):
    def test_real_session_isolation(self):
        train = read_prefix(RAW / "train.prefix")
        dev = read_prefix(RAW / "dev.prefix")
        check_splits(train, dev)
        self.assertTrue(train.sessions.isdisjoint(dev.sessions))
        self.assertEqual((len(train.accepted_sessions), len(dev.accepted_sessions)), (48, 25))

    def test_geometry_and_train_alignment(self):
        keys = load_keyboard(RAW / "qwerty.json")
        self.assertEqual(len(keys), 26)
        np.testing.assert_allclose(keys["q"], [0.05, 1 / 6])
        np.testing.assert_allclose(keys["m"], [0.80046729, 5 / 6])
        with np.load(OUT / "real_train.npz", allow_pickle=False) as train:
            xy, words = train["xy"], train["word"]
            for i in (0, -1):
                error = xy[:, i] - [keys[w[i]] for w in words]
                self.assertLess(np.median(np.linalg.norm(error * [10, 3], axis=1)), 0.5)

    def test_export_schema_counts_and_uniqueness(self):
        report = json.loads((OUT / "summary.json").read_text())
        seen = set()
        for name, n in [("real_train", 4404), ("real_validation", 1272), ("synthetic_train", 5000)]:
            with self.subTest(name=name), np.load(OUT / f"{name}.npz", allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"word", "xy", "duration_ms"})
                xy, words, times = data["xy"], data["word"], data["duration_ms"]
                self.assertEqual(xy.shape, (n, FRAMES, 2))
                self.assertEqual(xy.dtype, np.float32)
                self.assertTrue(((xy >= 0) & (xy <= 1)).all())
                self.assertTrue((np.isfinite(times) & (times > 0)).all())
                self.assertEqual(len(words), len(times))
                self.assertEqual(len(words), n)
                self.assertTrue(all(valid_word(w) for w in words))
                self.assertEqual(report[name]["swipes"], n)
                if name == "synthetic_train":
                    self.assertEqual(len(set(words)), n)
                else:
                    self.assertEqual(n + sum(report[name]["rejected"].values()),
                                     report[name]["complete_records"])
                traces = {x.tobytes() for x in xy}
                self.assertEqual(len(traces), n)
                self.assertTrue(seen.isdisjoint(traces))
                seen.update(traces)
