"""Regression checks use temporary fixtures, never the team's stored data or model."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import numpy as np

from features import HAND_WIDTH, SHAPE, extract_clip, frame_features, has_hand
from project import LABELS, OTHER, phrase
from recognition import Recognizer
from training.dataset import Sample, load_samples, save_sample
from training.evaluate_model import evaluate
from training.train_model import calibrate, train


class WorkflowTests(unittest.TestCase):
    def test_both_detected_hands_survive_ambiguous_handedness(self):
        def hand(x):
            return [SimpleNamespace(x=x, y=i / 100, z=0) for i in range(21)]

        result = SimpleNamespace(
            handedness=[[SimpleNamespace(category_name="Left", score=score)] for score in (.58, .95)],
            hand_landmarks=[hand(.68), hand(.27)],
        )
        slots = frame_features(result).reshape(2, HAND_WIDTH)
        np.testing.assert_array_equal(slots[:, 0], [1, 1])
        np.testing.assert_allclose(slots[:, 1], [.27, .68])
        result.handedness.reverse()
        next_slots = frame_features(result, slots.ravel()).reshape(2, HAND_WIDTH)
        np.testing.assert_allclose(next_slots[:, 1], [.27, .68])

    def test_threshold_separates_low_confidence_correct_signs_from_other(self):
        labels = ["0", "1", "2", "3"]
        seq = np.zeros(SHAPE, np.float32)
        seq[:, 0] = 1
        rows = [Sample(seq, label, "c", "session") for label in [*labels, OTHER]]
        probs = np.full((5, 4), .23, np.float32)
        np.fill_diagonal(probs[:4], .31)
        probs[-1] = .25
        threshold = calibrate(labels, rows, probs)
        np.testing.assert_array_equal(probs.max(axis=1) >= threshold, [True] * 4 + [False])

    def test_bad_samples_are_reported_and_nonfinite_samples_never_saved(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            seq = np.zeros(SHAPE, np.float32)
            seq[0, 1] = np.nan
            with self.assertRaisesRegex(ValueError, "coordinates"):
                save_sample(seq, OTHER, "A", "test", folder)
            self.assertEqual(list(folder.iterdir()), [])
            np.savez(folder / "partial.npz", schema=1)
            with self.assertRaisesRegex(ValueError, "partial.npz"):
                load_samples(folder)

    def test_classifier_with_missing_metadata_reports_the_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "damaged.keras"
            with ZipFile(path, "w"):
                pass
            with self.assertRaisesRegex(ValueError, "damaged.keras"):
                Recognizer(path)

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
