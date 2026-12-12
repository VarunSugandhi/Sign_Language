import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from features import SCHEMA, SHAPE
from training.train_public_model import read_splits
from training.update_model import load_examples, metrics


class ModelUpdateTests(unittest.TestCase):
    def test_new_public_recordings_keep_source_and_split_when_reused(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for manifest in ("manifest.json", "five-manifest.json"):
                (folder / manifest).write_text("[]")
            for archive, label, split in (("sparsh-clips.npz", "THUMBS_UP", "train"),
                                          ("google-asl-clips.npz", "YES", "test")):
                np.savez(folder / archive, features=np.zeros((1, *SHAPE)), labels=[label],
                         ids=["clip1"], splits=[split])
            parts = read_splits(folder)
            self.assertEqual([s.session for s in parts["train"]], ["sparsh-clip1"])
            self.assertEqual([s.session for s in parts["test"]], ["popsign-clip1"])
            self.assertFalse(parts["val"])

    def test_identical_poses_stay_in_one_partition_and_labels_keep_model_order(self):
        frames = np.zeros((150, SHAPE[1]), dtype=np.float32)
        frames[:, 0] = 1
        frames[:, 2] = np.linspace(.2, .8, len(frames))
        labels = ["HELLO", "5"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "photos.npz"
            np.savez(path, features=np.repeat(frames, 2, axis=0),
                     labels=np.full(2 * len(frames), "5"), schema=SCHEMA)
            batch = load_examples(path, labels)
            self.assertEqual(len(batch.y) + len(batch.val_y), 300)
            self.assertEqual(set(batch.y), {1})
            self.assertFalse(set(batch.x[:, 0, 2]) & set(batch.val_x[:, 0, 2]))
            full = load_examples(path, labels, include_reserved=True)
            self.assertEqual(len(full.val_x), 0)
            self.assertEqual(len(full.val_y), 0)
            np.testing.assert_array_equal(np.sort(full.x[:, 0, 2]),
                                          np.sort(np.concatenate([batch.x, batch.val_x])[:, 0, 2]))
            np.testing.assert_array_equal(full.y, np.full(300, 1))
            with self.assertRaisesRegex(ValueError, "labels"):
                load_examples(path, ["HELLO"])

    def test_held_out_metrics_include_missed_hands_and_unrelated_gestures(self):
        probs = np.array([[.1, .9], [.9, .1], [.8, .2], [.5, .5]])
        actual = np.array([1, 0, -1, -1])
        seen = np.array([True, False, True, True])
        result = metrics(probs, actual, seen, .7, ["HELLO", "1"])
        self.assertEqual(result["digits"]["correct"], 1)
        self.assertEqual(result["words"], dict(correct=0, total=1, retry=1))
        self.assertEqual(result["unrelated"], dict(correct=1, total=2, retry=1))
