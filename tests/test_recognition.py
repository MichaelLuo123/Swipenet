"""Check CTC, retrieval, reporting, and the local export without opening the test set."""

import unittest

import numpy as np
import torch

from swipenet.export import checkpoint, compare, session
from swipenet.fetch import RAW
from swipenet.network import STEPS, SwipeNet, ctc, encode
from swipenet.prepare import RUN
from swipenet.ranking import Dictionary, arc, metrics
from swipenet.synthetic import vocabulary
from swipenet.train import batches, load_data
from swipenet.trajectory import FRAMES, load_keyboard
from swipenet.validate import load_model, read_json, score


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.keys = {"a": np.array([0.1, 0.5]), "b": np.array([0.6, 0.83]),
                     "c": np.array([0.4, 0.83])}
        self.dictionary = Dictionary(["ab", "abb", "ac", "ba"], self.keys)

    def test_arc_is_speed_invariant_and_handles_repeats(self):
        a, b = self.keys["a"], self.keys["b"]
        np.testing.assert_allclose(arc([a, b]), arc([a, a * 0.8 + b * 0.2, b, b]))
        self.assertTrue(np.isfinite(arc([a, a])).all())

    def test_direction_and_rank_ties(self):
        a, b = self.keys["a"], self.keys["b"]
        paths = np.stack([np.linspace(a, b, FRAMES), np.linspace(b, a, FRAMES)])
        ranked = self.dictionary.predict(paths)
        self.assertEqual(list(ranked[0, :2]), ["ab", "abb"])
        self.assertEqual(ranked[1, 0], "ba")

    def test_ctc_needs_blank_to_repeat(self):
        candidates = torch.tensor([[0, 1], [0, 1]])
        peaks = torch.tensor([[1, 2, 2, 0], [1, 2, 0, 2]])
        logits = torch.nn.functional.one_hot(peaks, 27).float() * 20
        ranked = self.dictionary.rerank(logits, candidates)
        self.assertEqual(ranked[:, 0].tolist(), [0, 1])

    def test_ctc_alignment_sum_and_gradient(self):
        logits = torch.zeros(1, 3, 27, requires_grad=True)
        # Valid paths for "ab" are _ab, a_b, ab_, aab and abb.
        loss = ctc(logits, *encode(["ab"]), reduction="none")
        self.assertAlmostEqual(loss.item(), -np.log(5 / 27**3), places=5)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.norm(), 0)

    def test_pooled_frame_budget(self):
        with self.assertRaises(ValueError):
            encode(["a" * (STEPS // 2 + 1)])

    def test_oov_counts_as_miss_and_tiebreak(self):
        preds = np.array([["ab", "ba", "ac"]] * 3)
        scores = metrics(preds, np.array(["ab", "ac", "zz"]), self.dictionary)
        self.assertEqual(scores["top1"], 1 / 3)
        self.assertEqual(scores["top3"], 2 / 3)
        self.assertEqual(scores["coverage"], 2 / 3)
        self.assertEqual(scores["iv_top1"], 0.5)
        self.assertGreater(score(scores), score(scores | {"top3_correct": 1}))

    def test_shuffled_cycles_are_complete(self):
        sampler = batches(7, 3, np.random.default_rng(42))
        samples = np.concatenate([next(sampler) for _ in range(7)]).reshape(3, 7)
        for cycle in samples:
            self.assertEqual(sorted(cycle), list(range(7)))


@unittest.skipUnless((RUN / "validation.json").exists(), "Requires trained checkpoints")
class LocalExperimentTests(unittest.TestCase):
    def test_equal_budget_and_selection(self):
        report = read_json(RUN / "validation.json")
        config = read_json(RUN / "config.json")
        for name, row in report["selected"].items():
            history = read_json(RUN / name / "validation.json")
            self.assertEqual(len(history), config["epochs"])
            self.assertEqual(max(history, key=score), row)
            self.assertLess(history[-1]["train_ctc"], history[0]["train_ctc"])

    def test_expansion_and_typing_variants(self):
        _, words = load_data("augmented")
        counts = np.unique(words, return_counts=True)[1]
        self.assertEqual(len(counts), 5000)
        self.assertTrue((counts == 10).all())
        small, w1 = load_data("real_train")
        large, w2 = load_data("expanded")
        self.assertTrue(torch.equal(small, large[:len(small)]))
        np.testing.assert_array_equal(w1, w2[:len(w1)])

    def test_export_parity_batch_one_and_many(self):
        keyboard = load_keyboard(RAW / "qwerty.json")
        report = read_json(RUN / "validation.json")
        model = load_model(checkpoint(report["best_neural"], report), keyboard)
        self.assertIsInstance(model, SwipeNet)
        dictionary = Dictionary(vocabulary(), keyboard)
        xy, _ = load_data("real_validation")
        # 65 rows exercises a full batch followed by one row.
        result = compare(model, session(RUN / "swipenet.onnx"), dictionary, xy[:65])
        self.assertEqual(result["ordered_top3_matches"], 65)


class PublishedModelTests(unittest.TestCase):
    def test_bundle_integrity(self):
        from swipenet.final import digest
        from swipenet.predict import MODEL

        frozen = MODEL.parent / "frozen.json"
        record = read_json(frozen)
        for filename, expected in record["run_sha256"].items():
            self.assertEqual(digest(MODEL.parent / filename), expected)
        aggregate = read_json(MODEL.parent / "test.json")
        self.assertEqual(digest(frozen), aggregate["frozen_sha256"])
        self.assertEqual(aggregate["shared_sessions"], 0)
        kept = aggregate["complete_records"] - sum(aggregate["rejected"].values())
        for scores in aggregate["scores"].values():
            self.assertEqual(kept, scores["count"])
            self.assertEqual(scores["top1"], scores["top1_correct"] / kept)
            self.assertEqual(scores["top3"], scores["top3_correct"] / kept)

    @unittest.skipUnless((RAW / "qwerty.json").exists(), "Requires local QWERTY layout")
    def test_packaged_predictor(self):
        from swipenet.predict import Predictor
        from swipenet.synthetic import generate

        predictor = Predictor()
        keys = load_keyboard(RAW / "qwerty.json")
        xy = generate("school", keys, np.random.default_rng(42)).xy
        result = predictor.top3(xy)
        self.assertEqual(len(set(result)), 3)
        self.assertEqual(result[0], "school")
        with self.assertRaises(ValueError):
            predictor.top3(xy[:-1])
        with self.assertRaises(ValueError):
            predictor.top3(xy * np.nan)
