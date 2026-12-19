import sqlite3
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from PIL import Image

from app import SignApp
from features import SHAPE
from project import GUIDE_VIDEOS, ROOT
from recognition import needs_confirmation
from webcam_test import TRIALS, WebcamTest


class SignToolsTests(unittest.TestCase):
    @staticmethod
    def handle_prediction(label, score, *, confirm=False, testing=False):
        app = SignApp.__new__(SignApp)
        app.pending = Future()
        app.pending.set_result((label, score))
        app.state = "processing"
        app.speaking = None
        app.collect = False
        app.test = testing
        app.confirm_every_sign = Mock()
        app.confirm_every_sign.get.return_value = confirm
        app.status, app.result, app.review_bar = Mock(), Mock(), Mock()
        app.add_sign, app.update_controls, app.capture = Mock(), Mock(), Mock()
        app.show_trial = Mock()
        app.status.get.return_value = "Next attempt."
        app.check_worker()
        return app

    def test_help_needs_confirmation_even_at_full_confidence(self):
        self.assertTrue(needs_confirmation("HELP_ME", 1.0))
        app = self.handle_prediction("HELP_ME", 1.0)
        self.assertEqual(app.state, "review")
        self.assertIn("I need help", app.status.set.call_args.args[0])
        app.add_sign.assert_not_called()
        app.review(None)
        app.add_sign.assert_not_called()
        app.capture.assert_not_called()

    def test_confident_sign_can_require_review(self):
        app = self.handle_prediction("HELLO", .999, confirm=True)
        self.assertEqual(app.state, "review")
        app.add_sign.assert_not_called()
        app = self.handle_prediction("HELLO", .999)
        self.assertEqual(app.state, "idle")
        app.add_sign.assert_called_once_with("HELLO")

    def test_retry_feedback_distinguishes_tracking_from_uncertain_prediction(self):
        for score, reason in ((0.0, "long enough to track"), (.51, "model was unsure")):
            for testing in (False, True):
                with self.subTest(score=score, testing=testing):
                    app = self.handle_prediction(None, score, testing=testing)
                    self.assertIn(reason, app.status.set.call_args.args[0])
                    app.add_sign.assert_not_called()
                    self.assertEqual(app.state, "idle")

    def test_review_requires_explicit_acceptance(self):
        for accept in (True, False):
            app = self.handle_prediction("HELLO", .95)
            self.assertEqual(app.state, "review")
            app.add_sign.assert_not_called()
            app.review(accept)
            if accept:
                app.add_sign.assert_called_once_with("HELLO")
            else:
                app.add_sign.assert_not_called()
            self.assertEqual(app.capture.called, not accept)
        self.assertFalse(needs_confirmation(None, .8))
        self.assertFalse(needs_confirmation("HELLO", .98))

    def test_webcam_suite_resumes_without_overwriting_any_attempt(self):
        self.assertEqual(len(set(TRIALS)), 96)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = folder / "fixture"
            model.write_bytes(b"fixture model version")
            run = WebcamTest(folder, model)
            for trial in TRIALS:
                run.save(trial, None, 0., np.zeros(SHAPE))
            self.assertEqual(WebcamTest(folder, model).results(), dict.fromkeys(TRIALS))
            with self.assertRaises(sqlite3.IntegrityError):
                run.save(TRIALS[0], "0", 1., np.zeros(SHAPE))
            model.write_bytes(b"updated version")
            self.assertFalse(WebcamTest(folder, model).results())

    def test_all_offline_guides_have_animation(self):
        for sign in GUIDE_VIDEOS:
            with Image.open(ROOT / "assets" / "sign-guide" / (sign + ".gif")) as clip:
                self.assertGreater(clip.n_frames, 5)
                for index in range(clip.n_frames):
                    clip.seek(index)
                    clip.load()
