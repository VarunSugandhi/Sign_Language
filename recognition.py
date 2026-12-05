import json
from zipfile import BadZipFile, ZipFile

import numpy as np

from features import SCHEMA, SHAPE, has_hand
from project import CLASSIFIER, LABELS

METADATA = "assets/asl_config.json"


class Recognizer:
    def __init__(self, path=CLASSIFIER):
        if not path.is_file():
            raise FileNotFoundError("No trained classifier yet. Collect samples, then run training.")
        try:
            with ZipFile(path) as bundle:
                self.config = json.loads(bundle.read(METADATA))
            self.labels = self.config["labels"]
            self.threshold = float(self.config["threshold"])
            if (self.config["schema"] != SCHEMA or not 0 <= self.threshold <= 1
                    or not isinstance(self.labels, list) or len(self.labels) < 2
                    or len(set(self.labels)) != len(self.labels) or not set(self.labels).issubset(LABELS)):
                raise ValueError("incompatible sign labels, feature version or threshold")
        except (BadZipFile, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot read classifier {path.name}: {error}. Retrain or recopy it.") from error
        from tensorflow import keras
        self.model = keras.models.load_model(path, compile=False)
        if (tuple(self.model.input_shape[1:]) != SHAPE
                or self.model.output_shape[-1] != len(self.labels)):
            raise ValueError("Incompatible classifier. Retrain with this project version.")

    def predict(self, features):
        if not has_hand(features):
            return None, 0.0
        probs = self.model(features[None], training=False).numpy()[0]
        idx = int(np.argmax(probs))
        score = float(probs[idx])
        return (self.labels[idx] if score >= self.threshold else None), score
