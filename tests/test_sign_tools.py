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
from project import ROOT
from recognition import needs_confirmation
from sign_guide import SIGNS
from webcam_test import TRIALS, WebcamTest


class SignToolsTests(unittest.TestCase):
    def test_review_requires_explicit_acceptance(self):
        for accept in (True, False):
            app = Mock(spec=SignApp)
            app.pending = Future()
            app.pending.set_result(("HELLO", .95))
            app.speaking = app.test = None
            app.collect = False
            app.status = Mock()
            app.review_bar = Mock()
            app.state = "processing"
            app.entries = []
            SignApp.check_worker(app)
            self.assertEqual((app.entries, app.state), ([], "review"))
            SignApp.review(app, accept)
            self.assertEqual(app.entries, ["HELLO"] if accept else [])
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
        for sign in SIGNS:
            with Image.open(ROOT / "assets" / "sign-guide" / (sign + ".gif")) as clip:
                self.assertGreater(clip.n_frames, 5)
                for index in range(clip.n_frames):
                    clip.seek(index)
                    clip.load()
