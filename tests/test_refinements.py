import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from concurrent.futures import Future

from app import SignApp

import numpy as np

from continuous import ContinuousCapture
from features import SHAPE, frame_features, mirrored_rgb
from project import append_token
from recognition import Recognizer, framing_checks, has_wave


class Refinements(unittest.TestCase):
    def test_queue_and_cancel_capture_while_loading(self):
        app = Mock(spec=SignApp)
        app.state, app.test, app.collect = "idle", False, False
        app.streaming, app.model_ready = False, False
        app.loading, app.camera, app.hand_preview = Future(), Mock(), Mock()
        app.stream = Mock()
        app.continuous_mode.return_value = True
        SignApp.capture(app)
        self.assertTrue(app.streaming)
        app.stream.reset.assert_called_once()
        SignApp.capture(app)
        app.stop_stream.assert_called_once()
        app.camera.release.assert_not_called()

    def test_number_and_punctuation(self):
        text = ""
        for sign in ("HELLO", "0", "1", "2", "YES"):
            text += append_token(text, sign)
        self.assertEqual(text, "Hello. 012. Yes.")
        self.assertEqual(append_token("Edited\n", "1"), "1")
        self.assertEqual(append_token("1 ", "2"), "2")

    def test_frame_brightness_and_orientation(self):
        dim = np.full((32, 32, 3), 40, np.uint8)
        self.assertGreater(mirrored_rgb(dim).mean(), 40)
        bright = dim * 4
        bright[:, 0, 0] = 120
        np.testing.assert_array_equal(mirrored_rgb(bright), bright[:, ::-1, ::-1])

    def test_clipped_hand_does_not_hide_second_hand(self):
        categories = [[SimpleNamespace(category_name=side, score=.9)] for side in ("Left", "Right")]
        hands = [[SimpleNamespace(x=x, y=.5, z=0)]*21 for x in (-.2, .5)]
        values = frame_features(SimpleNamespace(handedness=categories, hand_landmarks=hands))
        self.assertEqual((values[0], values[67]), (0, 1))

    def test_release_review_and_weaker_previous_confidence(self):
        stream = ContinuousCapture()
        stream.final = True
        self.assertTrue(stream.release_only("HI"))
        stream.candidate = ("YES", .93)
        self.assertTrue(stream.release_only("HI"))
        self.assertFalse(stream.release_only("YES"))
        self.assertEqual(stream.confirm("YES", .999), ("YES", .93))

    def test_guarded_confidence_is_never_lower(self):
        rec = Recognizer.__new__(Recognizer)
        rec.config = {"guarded_labels": ["STOP"], "guard_threshold": .95}
        rec.threshold = .9
        self.assertEqual(rec.minimum("STOP"), .95)
        self.assertEqual(rec.minimum("HI"), .9)
        rec.threshold = .97
        self.assertEqual(rec.minimum("STOP"), .97)


class LiveVerification(unittest.TestCase):
    def setUp(self):
        self.rec = Recognizer.__new__(Recognizer)
        self.rec.labels = ["HELLO", "HELP_ME", "STOP"]
        self.rec.config = {"guarded_labels": ["STOP"], "guard_threshold": .95}
        self.rec.threshold = .9
        self.rec.model = Mock()
        self.clip = np.zeros(SHAPE, dtype=np.float32)
        self.clip[:, :4] = [1, .45, .54, .13]
        self.timings = (self.clip, self.clip)

    def check(self, label, unstable=None, candidate=None):
        probs = np.zeros((7, 3), dtype=np.float32)
        probs[:, self.rec.labels.index(label)] = 1
        if unstable is not None:
            probs[unstable] = [.65, .35, 0]
        self.rec.model.return_value.numpy.return_value = probs
        guess, _, review = self.rec.predict_live(self.clip, self.timings, candidate)
        self.assertEqual(guess, label)
        return review

    def test_stable_release_skips_review_only_for_eligible_sign(self):
        self.assertFalse(self.check("HELLO"))
        self.assertTrue(self.check("HELP_ME", candidate=("HELP_ME", 1.0)))
        self.assertTrue(self.check("STOP"))
        self.assertTrue(self.check("STOP", candidate=("STOP", 1.0)))

    def test_disagreement_never_changes_original_label_or_auto_adds(self):
        for i in range(1, 7):
            with self.subTest(window=i):
                self.assertTrue(self.check("HELLO", unstable=i))

    def test_brief_thumb_requires_consistent_probes_and_review(self):
        self.rec.labels = ["THUMBS_UP", "THUMBS_DOWN", "1"]
        self.clip[14:] = 0
        self.clip[:14, 17] = -1
        for last, expected in ((.99, "THUMBS_UP"), (.25, None)):
            primary = Mock()
            primary.numpy.return_value = np.tile([.6, .2, .2], (7, 1))
            probes = Mock()
            probes.numpy.return_value = np.array([[1, 0, 0], [1, 0, 0], [last, 1-last, 0]])
            self.rec.model.side_effect = [primary, probes]
            guess, _, review = self.rec.predict_live(self.clip, self.timings, None)
            self.assertEqual(guess, expected)
            self.assertTrue(review)

    def test_pose_conflict_requires_review(self):
        self.rec.labels = ["THUMBS_UP", "THUMBS_DOWN", "1"]
        self.clip[:, 17] = 1
        self.assertTrue(self.check("THUMBS_UP"))
        self.assertFalse(self.check("THUMBS_DOWN"))
        self.assertTrue(self.check("1"))
        self.clip[:, 29] = -1
        self.assertFalse(self.check("1"))

    def test_wave_needs_a_reversal(self):
        self.assertFalse(has_wave(self.clip))
        self.clip[:, 1] = np.linspace(.3, .55, 24)
        self.assertFalse(has_wave(self.clip))
        self.clip[12:] = self.clip[11::-1]
        self.assertTrue(has_wave(self.clip))

    def test_wrist_can_stay_still_during_wave(self):
        self.clip[:, 40] = np.sin(np.linspace(0, 2*np.pi, 24))
        self.assertTrue(has_wave(self.clip))
        self.clip[4:] = 0
        self.assertFalse(has_wave(self.clip))

    def test_swipe_rejected_for_hi_only(self):
        self.rec.labels = ["HI", "HELLO", "STOP"]
        self.clip[:, 1] = np.linspace(.35, .55, 24)
        self.assertEqual(self.rec.decode(self.clip, np.array([1, 0, 0])), (None, 1.0))
        self.assertEqual(self.rec.decode(self.clip, np.array([0, 1, 0])), ("HELLO", 1.0))

    def test_missing_hands_skip_inference(self):
        self.clip[:] = 0
        self.assertEqual(self.rec.predict_live(self.clip, (), None), (None, 0.0, True))
        self.rec.model.assert_not_called()

    def test_framing_preserves_empty_slots_and_input(self):
        self.clip[:6] = 0
        original = self.clip.copy()
        for variant in framing_checks(self.clip):
            self.assertFalse(variant[:6].any())
            self.assertFalse(variant[:, 67:].any())
            self.assertFalse(np.shares_memory(variant, self.clip))
        np.testing.assert_array_equal(self.clip, original)

    def test_release_snapshots_survive_stop(self):
        stream = ContinuousCapture()
        for i in range(10):
            stream.feed(i / 12, self.clip[i])
        stream.feed(1.2, self.clip[0] * 0)
        checks = stream.timing_checks()
        stream.reset()
        self.assertEqual([int(x[:, 0].sum()) for x in checks], [18, 12])
        self.assertEqual(stream.timing_checks(), ())

    def test_review_preference_always_wins(self):
        app = SignApp.__new__(SignApp)
        app.live_job = Future()
        app.live_job.set_result(("HELLO", 1.0, False))
        app.stream = ContinuousCapture()
        app.stream.final = True
        app.confirm_every_sign = Mock()
        app.confirm_every_sign.get.return_value = True
        app.status, app.review_bar, app.result = Mock(), Mock(), Mock()
        app.add_sign, app.update_controls = Mock(), Mock()
        app.check_live()
        self.assertEqual(app.state, "live_review")
        app.add_sign.assert_not_called()
