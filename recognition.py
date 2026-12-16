import json
from zipfile import BadZipFile, ZipFile

import numpy as np

from features import HAND_WIDTH, SCHEMA, SHAPE, dominant_hand_first, has_hand
from project import CLASSIFIER, LABELS, TRACKER_ASSET, tracker_bytes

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


def save_bundle(model, config, temp, parent):
    from tensorflow import keras

    keras.Model(model.input, model.output).save(temp, include_optimizer=False)
    with ZipFile(temp, "a") as bundle:
        bundle.writestr(METADATA, json.dumps(config))
        bundle.writestr(TRACKER_ASSET, tracker_bytes(parent))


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
        self.path = path
        self.config = read_config(path)
        self.labels = self.config["labels"]
        self.threshold = float(self.config["threshold"])
        from tensorflow import keras
        self.model = keras.models.load_model(path, compile=False)
        if (tuple(self.model.input_shape[1:]) != SHAPE
                or self.model.output_shape[-1] != len(self.labels)):
            raise ValueError("Incompatible classifier. Retrain with this project version.")

    def predict(self, features):
        if not has_hand(features):
            return None, 0.0
        if self.config.get("alignment") == "dominant-hand-first-v1":
            features = dominant_hand_first(features)
        probs = self.model(features[None], training=False).numpy()[0]
        idx = int(np.argmax(probs))
        score = float(probs[idx])
        if score < self.threshold or is_horizontal_swipe(features):
            return None, score
        return self.labels[idx], score
