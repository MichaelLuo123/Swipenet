"""Small invented fixtures, independent of FUTO downloads."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from swipenet.fetch import verify
from swipenet.futo import Split, check_splits, parse, read_prefix
from swipenet.synthetic import generate, vocabulary
from swipenet.trajectory import FRAMES, PITCH, Rejected, normalize, valid_word


def fixture(session="one", word="Go.", end=0.85):
    return {
        "word": word,
        "session": session,
        "potentially_invalid_sentence": False,
        "canvas_width": 400,
        "canvas_height": 180,
        "data": [
            {"t": 1000, "x": 0.5, "y": 0.5},
            {"t": 1100, "x": end, "y": 0.15},
        ],
    }


class NormalizationTests(unittest.TestCase):
    def test_preserves_keyboard_frame_and_duration(self):
        s = parse(fixture())
        self.assertEqual(s.word, "go")
        self.assertEqual(s.xy.shape, (FRAMES, 2))
        self.assertEqual(s.xy.dtype, np.float32)
        self.assertEqual(s.duration_ms, 100)
        np.testing.assert_allclose(s.xy[[0, -1]], [[0.5, 0.5], [0.85, 0.15]])

    def test_dwell_and_tied_timestamps(self):
        events = np.array([[10, 0.2, 0.5], [60, 0.8, 0.5], [60, 0.2, 0.5], [110, 0.8, 0.5]])
        s = normalize("al", events)
        np.testing.assert_allclose(s.xy[:FRAMES // 2, 0], 0.2)
        self.assertGreater(s.xy[-1, 0], 0.7)

    def test_small_overshoot_is_clipped_and_pixels_are_rejected(self):
        self.assertEqual(parse(fixture(end=1.01)).xy[-1, 0], 1)
        with self.assertRaisesRegex(Rejected, "outside_canvas"):
            parse(fixture(end=340))

    def test_bad_events(self):
        for t, end, reason in [
            (999, 0.8, "backwards_time"),
            (1000, 0.8, "zero_duration"),
            (1100, float("nan"), "nonfinite"),
            (1100, 0.5, "stationary"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(Rejected, reason):
                row = fixture(end=end)
                row["data"][1].update(t=t, y=0.5)
                parse(row)

    def test_label_and_ctc_budget(self):
        for word in ["", "a", "co-op", "3d", "it's", "über", "a" * 33]:
            with self.subTest(word=word):
                self.assertFalse(valid_word(word))
        self.assertTrue(valid_word("a" * 32))
        self.assertEqual(parse(fixture(word="BOOK!")).word, "book")


class SplitTests(unittest.TestCase):
    def test_partial_tail_flagged_missing_and_duplicate_rows(self):
        records = [
            fixture(),
            fixture("two", end=0.8) | {"potentially_invalid_sentence": True},
            fixture(""),
            fixture("three"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.prefix"
            path.write_text("".join(json.dumps(r) + "\n" for r in records) + "bad\n{")
            split = read_prefix(path)
        self.assertTrue(split.partial_tail)
        self.assertEqual(len(split.swipes), 1)
        self.assertEqual(len(split.sessions), 3)
        self.assertEqual(len(split.accepted_sessions), 1)
        self.assertEqual(split.rejected, {
            "flagged_sentence": 1, "missing_session": 1, "duplicate_trace": 1, "bad_schema": 1
        })

    def test_reject_session_leak_even_for_distinct_paths(self):
        train = Split([parse(fixture())], {"one"})
        dev = Split([parse(fixture(end=0.75))], {"one"})
        with self.assertRaisesRegex(ValueError, "Session overlap"):
            check_splits(train, dev)
        dev.sessions = {"two"}
        check_splits(train, dev)  # Word overlap is expected.

    def test_reject_trace_leak_even_for_distinct_sessions(self):
        train = Split([parse(fixture())], {"one"})
        dev = Split([parse(fixture("two"))], {"two"})
        with self.assertRaisesRegex(ValueError, "Duplicate trajectory"):
            check_splits(train, dev)

    def test_corrupt_download_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.prefix"
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify(path)


class GeneratorTests(unittest.TestCase):
    keys = {"g": np.array([0.5, 0.5]), "o": np.array([0.85, 1 / 6])}

    def test_frequency_list(self):
        words = vocabulary()
        self.assertEqual(len(set(words)), 5000)
        self.assertIn("coffee", words)
        self.assertTrue(all(valid_word(w) for w in words))

    def test_seeded_curves_offsets_and_variation(self):
        def draw(seed):
            return generate("go", self.keys, np.random.default_rng(seed)).xy

        xy = draw(42)
        np.testing.assert_array_equal(xy, draw(42))
        self.assertFalse(np.array_equal(xy, draw(43)))
        self.assertFalse(np.allclose(xy[0], self.keys["g"]))
        # Depart from the straight line connecting the observed endpoints.
        dx, dy = (xy[-1] - xy[0]) * PITCH
        deviation = (xy - xy[0]) * PITCH @ np.array([-dy, dx]) / np.hypot(dx, dy)
        self.assertGreater(np.abs(deviation).max(), 0.02)

    def test_repeated_key_keeps_label_and_local_motion(self):
        swipe = generate("oo", self.keys, np.random.default_rng(42))
        self.assertEqual(swipe.word, "oo")
        self.assertGreater(swipe.duration_ms, 0)
        self.assertGreater(np.ptp(swipe.xy, axis=0).max(), 0)
        self.assertLess(np.max(np.abs((swipe.xy - self.keys["o"]) * PITCH)), 1)
