import json
from zipfile import BadZipFile, ZipFile

import numpy as np

from features import SCHEMA, SHAPE, dominant_hand_first, has_hand
from project import CLASSIFIER, LABELS

METADATA = "assets/asl_config.json"


def read_config(path):
    if not path.is_file():
        raise FileNotFoundError("Train a team model in Teach signs, or use the starter model.")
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
        return (self.labels[idx] if score >= self.threshold else None), score
