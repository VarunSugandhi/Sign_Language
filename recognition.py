import json
from contextlib import contextmanager
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np

from features import HAND_WIDTH, SCHEMA, SHAPE, bridge_gaps, dominant_hand_first, has_hand
from project import CLASSIFIER, LABELS, TRACKER_ASSET, digest, tracker_bytes

METADATA = "assets/asl_config.json"


def is_horizontal_swipe(features):
    """Ignore long, one-way movements across the frame. A wave reverses direction."""
    hands = features.reshape(-1, 2, HAND_WIDTH)
    side = int(hands[:, :, 0].sum(axis=0).argmax())
    hand = hands[:, side]
    visible = hand[hand[:, 0] > 0]
    if len(visible) < 6 or hands[:, 1-side, 0].sum() >= 4:
        return False
    # Restore the middle knuckle's image coordinates from the wrist and hand scale.
    knuckle = 4 + 9 * 3
    xy = visible[:, 1:3] + visible[:, 3:4] * visible[:, knuckle:knuckle+2]
    path = np.stack([part.mean(axis=0) for part in np.array_split(xy, 6)])
    width, height = np.ptp(path, axis=0)
    travel = np.abs(np.diff(path[:, 0])).sum()
    displacement = abs(path[-1, 0] - path[0, 0])
    return bool(displacement >= .38 and displacement >= .85 * travel and height <= .52 * width)


def has_wave(features):
    """A wave reverses at the wrist or fingers. A one-way swipe usually does neither."""
    hands = features.reshape(-1, 2, HAND_WIDTH)
    hand = hands[:, int(hands[:, :, 0].sum(0).argmax())]
    visible = hand[hand[:, 0] > 0]
    if len(visible) < 6:
        return False
    wrist = visible[:, 1]
    offset = visible[:, 3] * visible[:, 4 + 12 * 3]  # middle fingertip relative to wrist
    positions = np.stack((wrist, wrist + offset, offset), axis=1)
    path = np.stack([part.mean(0) for part in np.array_split(positions, 6)])
    dx = np.diff(path, axis=0)
    reversal = np.minimum(np.maximum(dx, 0).sum(0), np.maximum(-dx, 0).sum(0))
    return bool(np.any(reversal >= [.012, .012, .025]))


def pose_evidence(features):
    """Check the visible hand using distances in palm lengths, on either side."""
    hands = features.reshape(-1, 2, HAND_WIDTH)
    hand = hands[:, int(hands[:, :, 0].sum(0).argmax())]
    visible = hand[hand[:, 0] > 0]
    if len(visible) < 6:
        return None, False, False
    joints = visible[:, 4:].reshape(-1, 21, 3)
    fingers = joints[:, [8, 12, 16, 20], :2] - joints[:, [5, 9, 13, 17], :2]
    index, middle, ring, pinky = np.median(np.linalg.norm(fingers, axis=2), axis=0)
    vertical = joints[:, 4, 1] - joints[:, 9, 1]
    thumb = None
    if max(index, middle, ring, pinky) < .65:
        if np.mean(vertical < -.65) >= .75:
            thumb = "THUMBS_UP"
        elif np.mean(vertical > .65) >= .75:
            thumb = "THUMBS_DOWN"
    one = index > .65 and index > 1.35 * max(middle, ring, pinky)
    love = min(index, pinky) > .55 and min(index, pinky) > max(middle, ring)
    return thumb, bool(one), bool(love)


def framing_checks(sequence):
    """Vary camera position, scale and wrist angle without changing missing hands."""
    for scale, dx, dy, angle in ((1.15, .08, .08, .12), (.85, -.08, -.08, -.12),
                                 (1.12, -.08, .08, -.12), (.88, .08, -.08, .12)):
        hands = sequence.copy().reshape(-1, 2, HAND_WIDTH)
        hands[:, :, 1:3] += hands[:, :, :1] * np.array([dx, dy], dtype=np.float32)
        hands[:, :, 3] *= scale
        joints = hands[:, :, 4:].reshape(-1, 2, 21, 3)
        c, s = np.cos(angle), np.sin(angle)
        joints[..., :2] = joints[..., :2] @ np.array([[c, -s], [s, c]], dtype=np.float32)
        yield hands.reshape(SHAPE)


def rejection_reason(score):
    # A zero score indicates that tracking failed, not an uncertain prediction.
    if score == 0.0:
        return "Your hand was not in view long enough to track."
    return "Your hand was tracked, but the model was unsure of the sign."


def needs_confirmation(label, score):
    # The training label HELP does not specify who needs assistance.
    if label == "HELP_ME":
        return True
    # A validation sweep on unrelated gestures and known signs selected this cutoff.
    return label is not None and score < 0.98


@contextmanager
def model_update(model, config, parent_hash, path=CLASSIFIER):
    """Install the candidate only after the caller's validation succeeds."""
    from tensorflow import keras

    temp = path.with_name(uuid4().hex + ".keras")
    try:
        keras.Model(model.input, model.output).save(temp, include_optimizer=False)
        with ZipFile(temp, "a") as bundle:
            bundle.writestr(METADATA, json.dumps(config))
            bundle.writestr(TRACKER_ASSET, tracker_bytes(path))
        yield temp
        if digest(path) != parent_hash:
            raise ValueError("Another training run updated the classifier. Retry using its latest weights.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_config(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing sign classifier: {path.name}. Restore it from the project.")
    try:
        with ZipFile(path) as bundle:
            config = json.loads(bundle.read(METADATA))
        labels = config["labels"]
        if (config["schema"] != SCHEMA or not 0 <= float(config["threshold"]) <= 1
                or not isinstance(labels, list) or len(labels) < 2
                or len(set(labels)) != len(labels) or not set(labels).issubset(LABELS)):
            raise ValueError("incompatible sign labels, feature version or threshold")
        return config
    except (BadZipFile, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot read classifier {path.name}: {error}. Retrain or recopy it.") from error


class Recognizer:
    def __init__(self, path=CLASSIFIER):
        self.config = read_config(path)
        self.labels = self.config["labels"]
        self.threshold = float(self.config["threshold"])
        from tensorflow import keras
        self.model = keras.models.load_model(path, compile=False)
        if (tuple(self.model.input_shape[1:]) != SHAPE
                or self.model.output_shape[-1] != len(self.labels)):
            raise ValueError("Incompatible classifier. Retrain with this project version.")

    def minimum(self, label):
        if label in self.config.get("guarded_labels", ()):
            return max(self.threshold, float(self.config["guard_threshold"]))
        return self.threshold

    def predict_live(self, features, timings, candidate):
        """Check stability in one batch. Recovered poses always require review."""
        if not has_hand(features):
            return None, 0.0, True
        align = self.config.get("alignment") == "dominant-hand-first-v1"
        base = dominant_hand_first(features) if align else features
        extra = [dominant_hand_first(x) if align else x for x in timings]
        batch = np.stack([base, *framing_checks(base), *extra])
        probs = self.model(batch, training=False).numpy()
        label, score = self.decode_with_retry(base, probs[0])
        if label is None and timings and not is_horizontal_swipe(base):
            # Padding a brief hold can hide a clear thumb. Verify the visible
            # portion with the same network and only offer it for review.
            thumb, _, _ = pose_evidence(base)
            if thumb in self.labels:
                flags = base[:, ::HAND_WIDTH]
                ids = np.flatnonzero(flags[:, flags.sum(0).argmax()])
                indices = ids[np.rint(np.array([.15, .45, .75]) * (len(ids) - 1)).astype(int)]
                probes = np.repeat(base[indices, None, :], len(base), axis=1)
                support = self.model(probes, training=False).numpy()[:, self.labels.index(thumb)]
                if np.min(support) >= .8 and np.median(support) >= .95:
                    return thumb, float(np.median(support)), True
        if label is None or needs_confirmation(label, score):
            return label, score, True
        idx = self.labels.index(label)
        stable = bool(np.all(probs[1:5, idx] >= .95))
        if label in ("1", "I_LOVE_YOU", "THUMBS_UP", "THUMBS_DOWN"):
            thumb, one, love = pose_evidence(base)
            if label == "1":
                stable = stable and one
            elif label == "I_LOVE_YOU":
                stable = stable and love
            else:
                stable = stable and thumb == label
        if timings and label in self.config.get("guarded_labels", ()) and label != "I_LOVE_YOU":
            # An earlier guess can describe the approach to a different sign.
            # Guarded signs still auto-add during a sustained live hold.
            return label, score, True
        if timings and not (candidate and candidate[0] == label and candidate[1] >= .98):
            # No earlier high-confidence match. Demand two timing checks as well.
            stable = (stable and score >= .99 and label not in ("AGAIN", "COME_HERE")
                      and len(extra) == 2 and bool(np.all(probs[5:, idx] >= .99))
                      and not any(is_horizontal_swipe(x) for x in extra))
        return label, score, not stable

    def predict(self, features):
        if not has_hand(features):
            return None, 0.0
        if self.config.get("alignment") == "dominant-hand-first-v1":
            features = dominant_hand_first(features)
        probs = self.model(features[None], training=False).numpy()[0]
        return self.decode_with_retry(features, probs)

    def decode_with_retry(self, features, probs):
        """Use a repaired gap only to corroborate a near miss, never to auto-speak."""
        label, score = self.decode(features, probs)
        original = self.labels[int(np.argmax(probs))]
        if label or score < .7 or score >= min(.98, self.minimum(original)) or is_horizontal_swipe(features):
            return label, score
        repaired = bridge_gaps(features)
        if not np.array_equal(repaired, features):
            retry = self.model(repaired[None], training=False).numpy()[0]
            guess, confidence = self.decode(repaired, retry)
            if guess == original and confidence >= .98:
                # Retain the unmodified score so the UI always requests confirmation.
                return guess, score
        return None, score

    def decode(self, features, probs):
        idx = int(np.argmax(probs))
        score = float(probs[idx])
        if score < self.minimum(self.labels[idx]) or is_horizontal_swipe(features):
            return None, score
        if self.labels[idx] == "HI" and not has_wave(features):
            return None, score
        return self.labels[idx], score
