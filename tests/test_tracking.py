"""Regression tests for tracking recovery and short gaps."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from camera_preview import HandPreview
from continuous import ContinuousCapture
from features import HAND_WIDTH, SHAPE, RecoveryView, bridge_gaps, extract_clip, frame_features
from recognition import Recognizer, needs_confirmation


def detection(*hands):
    return SimpleNamespace(
        handedness=[[SimpleNamespace(category_name=name, score=score)] for name, score, _ in hands],
        hand_landmarks=[[SimpleNamespace(x=x, y=.2 + i / 100, z=.01) for i in range(21)]
                        for _, _, x in hands],
    )


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.sequence = np.zeros(SHAPE, np.float32)
        self.sequence[:, :4] = [1, .4, .3, .15]
        self.sequence[8:10] = 0
        self.sequence[10, 1] = .49

    def test_fast_sign_requires_six_observations_and_high_confidence(self):
        for count, interval, expected in ((5, .06, False), (6, .03, False), (6, .045, True)):
            stream = ContinuousCapture()
            for i in range(count):
                stream.feed(i * interval, self.sequence[i])
            clip = stream.feed(.8, np.zeros(SHAPE[1]))
            self.assertEqual(clip is not None, expected)
            self.assertEqual(stream.quick, expected)
        self.assertIsNone(stream.confirm("YES", .97))
        self.assertEqual(stream.confirm("YES", .99), ("YES", .99))
        stream.reset()
        self.assertFalse(stream.quick)

    def test_fill_only_short_internal_gaps_and_preserve_raw(self):
        self.sequence[0:2] = 0
        self.sequence[13:16] = 0
        self.sequence[-2:] = 0
        self.sequence[:, HAND_WIDTH:] = self.sequence[:, :HAND_WIDTH]
        self.sequence[10, HAND_WIDTH + 1] = .9
        repaired = bridge_gaps(self.sequence)
        np.testing.assert_allclose(repaired[8:10, 1], [.43, .46])
        self.assertFalse(self.sequence[8:10].any())
        self.assertFalse(repaired[8:10, HAND_WIDTH:].any())
        self.assertFalse(repaired[:2].any() or repaired[-2:].any() or repaired[13:16].any())

    def test_too_few_real_frames_never_gain_visibility(self):
        self.sequence[6:] = 0
        self.sequence[2] = 0
        np.testing.assert_array_equal(bridge_gaps(self.sequence), self.sequence)

    def test_preserve_nearby_wrist_on_weak_side_flip(self):
        for first, second in (("Left", "Right"), ("Right", "Left")):
            initial = frame_features(detection((first, .95, .3)))
            weak = frame_features(detection((second, .6, .31)), initial)
            strong = frame_features(detection((second, .96, .31)), initial)
            np.testing.assert_array_equal(initial[::HAND_WIDTH], weak[::HAND_WIDTH])
            self.assertFalse(np.array_equal(initial[::HAND_WIDTH], strong[::HAND_WIDTH]))

    def test_two_hands_keep_distinct_trajectories(self):
        initial = frame_features(detection(("Left", .95, .2), ("Right", .95, .8)))
        next_frame = frame_features(detection(("Right", .57, .23), ("Left", .6, .76)), initial)
        np.testing.assert_allclose(next_frame[1::HAND_WIDTH], [.23, .76])

    @patch("features._track_clip")
    def test_normal_clip_needs_no_second_pass(self, track):
        track.return_value = self.sequence
        self.assertIs(extract_clip([]), self.sequence)
        track.assert_called_once_with([])

    @patch("features._track_clip")
    def test_failed_clip_retries_only_when_image_has_detail(self, track):
        failed = np.zeros(SHAPE, np.float32)
        track.side_effect = [failed, failed, self.sequence]
        image = np.zeros((64, 64, 3), np.uint8)
        self.assertIs(extract_clip([(0, image)]), failed)
        image[:32] = 255
        self.assertIs(extract_clip([(0, image)]), self.sequence)
        self.assertTrue(track.call_args.kwargs["recovery"])

    def test_padding_is_removed_before_drawing_or_classification(self):
        tracker = Mock()
        pt = SimpleNamespace(x=.25, y=.75, z=.128)
        tracker.detect_for_video.return_value = SimpleNamespace(hand_landmarks=[[pt]])
        rgb = np.zeros((100, 200, 3), np.uint8)
        RecoveryView().detect(tracker, rgb, 100)
        np.testing.assert_allclose([pt.x, pt.y, pt.z], [.18, .82, .16384])
        self.assertFalse(rgb.any())

    def test_live_recovery_is_dim_only_and_one_pass_per_frame(self):
        preview = HandPreview()
        preview.tracker = Mock()
        preview.tracker.detect_for_video.return_value = detection()
        frame = np.zeros((64, 64, 3), np.uint8)
        frame[:32] = 60
        for i in range(4):
            preview.track(frame + 100, i)
        self.assertFalse(preview.enhance)
        for i in range(4, 9):
            preview.track(frame, i)
        self.assertTrue(preview.enhance)
        self.assertEqual(preview.tracker.detect_for_video.call_count, 9)
        preview.close()
        self.assertFalse(preview.enhance)

    def test_gap_can_only_suggest_the_original_label(self):
        rec = Recognizer.__new__(Recognizer)
        rec.labels = ["YES", "NO"]
        rec.config = {}
        rec.threshold = .9
        rec.model = Mock()
        original = np.array([.82, .18])
        rec.model.return_value.numpy.return_value = np.array([[.99, .01]])
        result = rec.decode_with_retry(self.sequence, original)
        self.assertEqual(result, ("YES", .82))
        self.assertTrue(needs_confirmation(*result))
        rec.model.return_value.numpy.return_value = np.array([[.01, .99]])
        self.assertEqual(rec.decode_with_retry(self.sequence, original), (None, .82))
