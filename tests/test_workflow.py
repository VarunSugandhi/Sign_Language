"""Regression checks use temporary fixtures, never the team's stored data or model."""
import contextlib
import io
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import numpy as np

from camera_preview import FINGERS, draw_hands
from features import HAND_WIDTH, SHAPE, extract_clip, frame_features, has_hand
from project import CLASSIFIER, DEMO_LABELS, LABELS, OTHER, TRACKER_ASSET, digest, phrase, sign_name
from recognition import Recognizer, model_update
from training.dataset import Sample, load_samples, save_sample
from training.dialog import recording_rows
from training.evaluate_model import evaluate
from training.train_model import calibrate, expand_vocabulary, train


class WorkflowTests(unittest.TestCase):
    def test_preview_draws_both_hand_skeletons_and_leaves_empty_frames_clear(self):
        canvas = np.zeros((201, 401, 3), np.uint8)
        draw_hands(canvas, [])
        self.assertFalse(canvas.any())
        hands = []
        for dx in (0, 200):
            points = [(dx + 80, 165)]
            for finger in range(5):
                points.extend((dx + 20 + 30 * finger, 125 - 24 * joint) for joint in range(4))
            hands.append([SimpleNamespace(x=x / 400, y=y / 200) for x, y in points])
        draw_hands(canvas, hands)
        for dx in (0, 200):
            for finger, (_, color) in enumerate(FINGERS):
                x = dx + 20 + 30 * finger
                np.testing.assert_array_equal(canvas[53, x], color)  # fingertip
                np.testing.assert_array_equal(canvas[65, x], color)  # connecting line
            np.testing.assert_array_equal(canvas[165, dx + 80], [241, 78, 76])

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

    def test_extending_classifier_copies_every_existing_output_column(self):
        current = Recognizer()
        remaining = [label for label in LABELS if label not in current.labels]
        if not remaining:
            self.assertIs(expand_vocabulary(current.model, current.labels, current.labels), current.model)
            return
        expanded = expand_vocabulary(current.model, current.labels, [*current.labels, remaining[0]])
        before, bias = current.model.layers[-1].get_weights()
        after, offsets = expanded.layers[-1].get_weights()
        np.testing.assert_array_equal(after[:, :len(bias)], before)
        np.testing.assert_array_equal(offsets[:len(bias)], bias)
        self.assertIs(expanded.layers[1], current.model.layers[1])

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
        self.assertEqual(len(set(LABELS)), 29)
        self.assertEqual(DEMO_LABELS, ("HI", "THUMBS_UP", "THUMBS_DOWN"))
        for label, text in (("HI", "Hi."), ("THUMBS_UP", "Thumbs up."), ("THUMBS_DOWN", "Thumbs down."),
                            ("STOP", "Stop."), ("FINISHED", "Finished.")):
            self.assertIn(label, LABELS)
            self.assertEqual(phrase(label, spoken=True), text)
        self.assertEqual(phrase("HELP_ME"), "I need help.")
        self.assertEqual(sign_name("FOOD"), "Food / Eat")
        self.assertEqual(phrase("FOOD"), "Food / Eat.")
        self.assertEqual(phrase("FOOD", spoken=True), "Food.")
        for label in ("PLEASE", "SORRY", "GOODBYE", "WATER", "OKAY"):
            self.assertEqual(phrase(label, spoken=True), label.capitalize() + ".")
        self.assertEqual(phrase("AGAIN"), "Please repeat that.")
        for label, name in (("THUMBS_UP", "Thumbs Up / Like"), ("THUMBS_DOWN", "Thumbs Down / Dislike")):
            self.assertEqual(sign_name(label), name)
            self.assertEqual(phrase(label), name + ".")
        self.assertEqual(phrase("0"), "0")
        self.assertEqual(phrase("0", spoken=True), "zero")

    def test_training_checklist_keeps_people_separate(self):
        counts = Counter({("57", "HI"): 3, ("a", "HI"): 1, ("c", "HI"): 2,
                          ("d", "THUMBS_UP"): 7, ("a", OTHER): 4, ("c", OTHER): 5})
        self.assertEqual(recording_rows(counts, DEMO_LABELS, "c", "d"),
                         [("HI", 4, 2, 0), ("THUMBS_UP", 0, 0, 7),
                          ("THUMBS_DOWN", 0, 0, 0), (OTHER, None, 5, 0)])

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

    def test_failed_or_stale_update_keeps_installed_model(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.keras"
            shutil.copyfile(CLASSIFIER, path)
            current = Recognizer(path)
            original = digest(path)
            with self.assertRaisesRegex(ValueError, "validation failed"):
                with model_update(current.model, current.config, original, path):
                    raise ValueError("validation failed")
            with self.assertRaisesRegex(ValueError, "Another training run"):
                with model_update(current.model, current.config, "outdated", path):
                    pass
            self.assertEqual(digest(path), original)
            self.assertEqual(list(path.parent.glob("*.keras")), [path])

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
            shutil.copyfile(CLASSIFIER, artifact)
            original = Recognizer(artifact)
            train(rows, LABELS, "c", "d", 1, artifact, replay_folder=None)
            predictor = Recognizer(artifact)
            self.assertEqual(predictor.labels, list(dict.fromkeys([*original.labels, *LABELS])))
            self.assertEqual(predictor.config["updates"], original.config["updates"])
            self.assertEqual(len(list(folder.glob("*.keras"))), 1)
            with ZipFile(CLASSIFIER) as original_bundle, ZipFile(artifact) as updated_bundle:
                self.assertEqual(updated_bundle.read(TRACKER_ASSET), original_bundle.read(TRACKER_ASSET))
            self.assertEqual(predictor.config["train_signers"], ["a", "b"])
            self.assertEqual(predictor.predict(np.zeros(SHAPE, np.float32)), (None, 0.0))
            report = evaluate(predictor, rows, folder)
            self.assertIn("Held-out signer: d", (report / "summary.txt").read_text())
            self.assertEqual(len((report / "attempts.csv").read_text().splitlines()), len(LABELS) + 2)


if __name__ == "__main__":
    unittest.main()
