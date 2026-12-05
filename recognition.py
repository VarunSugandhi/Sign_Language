import json
from zipfile import ZipFile

import numpy as np

from features import SCHEMA, SHAPE, has_hand
from project import CLASSIFIER, LABELS

METADATA = "assets/asl_config.json"


class Recognizer:
    def __init__(self, path=CLASSIFIER):
        if not path.is_file():
            raise FileNotFoundError("No trained classifier yet. Collect samples, then run training.")
        from tensorflow import keras
        with ZipFile(path) as bundle:
            self.config = json.loads(bundle.read(METADATA))
        self.labels = self.config["labels"]
        self.threshold = float(self.config["threshold"])
        self.model = keras.models.load_model(path, compile=False)
        if (self.config["schema"] != SCHEMA or not 0 <= self.threshold <= 1
                or not set(self.labels).issubset(LABELS)
                or tuple(self.model.input_shape[1:]) != SHAPE
                or self.model.output_shape[-1] != len(self.labels)):
            raise ValueError("Incompatible classifier. Retrain with this project version.")

    def predict(self, features):
        if not has_hand(features):
            return None, 0.0
        probs = self.model(features[None], training=False).numpy()[0]
        idx = int(np.argmax(probs))
        score = float(probs[idx])
        return (self.labels[idx] if score >= self.threshold else None), score
