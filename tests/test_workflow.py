"""Regression checks use temporary fixtures, never the team's stored data or model."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from features import HAND_WIDTH, SHAPE, extract_clip, has_hand
from project import LABELS, OTHER, phrase
from recognition import Recognizer
from training.dataset import Sample, load_samples, save_sample
from training.evaluate_model import evaluate
from training.train_model import train


class WorkflowTests(unittest.TestCase):
    def test_vocabulary(self):
        self.assertEqual(len(set(LABELS)), 18)
        self.assertEqual(phrase("HELP_ME"), "I need help.")
        self.assertEqual(phrase("AGAIN"), "Please repeat that.")
        self.assertEqual(phrase("0"), "0")
        self.assertEqual(phrase("0", spoken=True), "zero")

    def test_real_tracker_rejects_empty_scene(self):
        blank = np.zeros((120, 160, 3), np.uint8)
        sequence = extract_clip([(i / 10, blank) for i in range(20)])
        self.assertEqual(sequence.shape, SHAPE)
        self.assertFalse(has_hand(sequence))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                save_sample(sequence, "0", "A", "day1", folder)
            save_sample(sequence, OTHER, "A", "day1", folder)
            sample, = load_samples(folder)
            self.assertEqual((sample.signer, sample.session, sample.label), ("a", "day1", OTHER))

    def test_train_reload_evaluate_all_labels(self):
        # The goal here is to exercise saved artifacts and splits, not assess accuracy.
        rng = np.random.default_rng(42)
        rows = []
        for signer in ("a", "b", "c", "d"):
            for label in (*LABELS, OTHER):
                seq = rng.normal(0, .1, SHAPE).astype("float32")
                seq[:, 0], seq[:, HAND_WIDTH] = 1, 0
                rows.append(Sample(seq, label, signer, "test-fixture"))
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            artifact = folder / "test.keras"
            train(rows, LABELS, "c", "d", 1, artifact)
            predictor = Recognizer(artifact)
            self.assertEqual(predictor.labels, list(LABELS))
            self.assertEqual(predictor.config["train_signers"], ["a", "b"])
            self.assertEqual(predictor.predict(np.zeros(SHAPE, np.float32)), (None, 0.0))
            report = evaluate(predictor, rows, folder)
            self.assertIn("Held-out signer: d", (report / "summary.txt").read_text())
            self.assertEqual(len((report / "attempts.csv").read_text().splitlines()), 20)


if __name__ == "__main__":
    unittest.main()
