"""Regression tests for the default hands-free capture flow."""
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import preferences
from app import SignApp
from continuous import ContinuousCapture
from features import HAND_WIDTH, SHAPE, WIDTH
from project import CLASSIFIER, RECORDING_TIPS
from recognition import is_horizontal_swipe, read_config
from sign_guide import CATEGORIES, examples


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.stream = ContinuousCapture()
        self.hand = np.zeros(WIDTH, np.float32)
        self.hand[HAND_WIDTH] = 1
        self.empty = np.zeros_like(self.hand)

    def test_hold_then_release_then_repeat(self):
        accepted = []
        for i in range(80):
            vec = self.empty if 30 <= i < 36 else self.hand
            window = self.stream.feed(i/10, vec)
            if window is not None:
                self.assertEqual(window.shape, SHAPE)
                if self.stream.confirm("1", .999):
                    accepted.append(i)
        self.assertEqual(len(accepted), 2)
        self.assertLess(accepted[0], 30)
        self.assertGreater(accepted[1], 36)

    def test_different_guesses_and_uncertainty_do_not_add(self):
        for guess in ("HELLO", "HI", None, None, "HI"):
            self.assertIsNone(self.stream.confirm(guess, .99))
        self.assertEqual(self.stream.confirm("HI", .96), ("HI", .96))

    def test_short_sign_gets_one_complete_window_on_release(self):
        for i in range(7):
            self.assertIsNone(self.stream.feed(i/10, self.hand))
        self.assertIsNone(self.stream.feed(.7, self.empty))
        clip = self.stream.feed(1.0, self.empty)
        self.assertEqual(clip.shape, SHAPE)
        self.assertEqual(self.stream.confirm("YES", .99), ("YES", .99))
        self.assertIsNone(self.stream.feed(1.1, self.empty))
        self.assertFalse(self.stream.locked)

    def test_no_hand_or_brief_detection_does_not_predict(self):
        self.stream.feed(0, self.hand)
        self.stream.feed(.1, self.hand)
        for t in range(1, 4):
            self.assertIsNone(self.stream.feed(t, self.empty))
        self.assertIsNone(self.stream.last_seen)

    def test_swipe_guard_allows_waves_and_two_hands(self):
        seq = np.tile(self.hand, (SHAPE[0], 1))
        seq[:, HAND_WIDTH+1] = np.linspace(.12, .88, SHAPE[0])
        self.assertTrue(is_horizontal_swipe(seq))
        seq[:, 0] = 1
        self.assertFalse(is_horizontal_swipe(seq))
        seq[:, 0] = 0
        seq[12:] = seq[11::-1]
        self.assertFalse(is_horizontal_swipe(seq))

    def test_busy_worker_and_tracking_dropout(self):
        for i in range(12):
            self.assertIsNone(self.stream.feed(i/10, self.hand, busy=True))
        self.assertIsNone(self.stream.feed(1.25, self.empty))
        self.assertIsNotNone(self.stream.feed(1.3, self.hand))
        self.assertIsNone(self.stream.feed(1.8, self.empty, busy=True))
        self.assertIsNotNone(self.stream.feed(1.9, self.empty))

    def test_stop_discards_late_result_and_preserves_camera(self):
        app = Mock(spec=SignApp)
        app.state = "live_review"
        app.stream = self.stream
        app.camera = Mock()
        app.status = app.progress = app.review_bar = Mock()
        job = app.live_job = Future()
        job.set_running_or_notify_cancel()
        SignApp.stop_stream(app)
        job.set_result(("HELLO", 1.0))
        SignApp.check_live(app)
        self.assertFalse(app.streaming)
        self.assertIsNone(app.live_job)
        self.assertEqual(app.state, "idle")
        app.camera.release.assert_not_called()
        app.add_sign.assert_not_called()

    def test_library_covers_the_installed_vocabulary(self):
        grouped = [sign for group in CATEGORIES.values() for sign in group]
        essentials = {"PLEASE", "HELP_ME", "SORRY", "GOODBYE", "WATER", "FOOD", "OKAY"}
        self.assertEqual(set(CATEGORIES["Essentials"]), essentials)
        self.assertEqual(set(read_config(CLASSIFIER)["labels"]), set(grouped))
        for sign in read_config(CLASSIFIER)["labels"]:
            self.assertEqual(grouped.count(sign), 1)
            self.assertIn(sign, RECORDING_TIPS)
            self.assertIsNotNone(next(examples(sign), None))

    def test_settings_roundtrip_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(preferences, "PATH", Path(folder)/"settings.json"):
            self.assertEqual(preferences.read_options()["mode"], "Continuous")
            preferences.save_options(dict(mode="Single sign", rate=33, confirm=True, camera=4, voice="David"))
            result = preferences.read_options()
            self.assertEqual(result["mode"], "Single sign")
            self.assertTrue(result["confirm"])
            self.assertEqual(result["rate"], 0)
            self.assertNotIn("camera", result)
            self.assertNotIn("voice", result)
