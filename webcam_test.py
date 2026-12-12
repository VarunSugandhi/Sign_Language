"""Store an independent, resumable team webcam benchmark for each model version."""
import hashlib
import sqlite3
from contextlib import closing

import numpy as np

from project import CLASSIFIER, RESULTS

SIGNS = ("THUMBS_UP", "THUMBS_DOWN", *(str(i) for i in range(10)))
TRIALS = [(person, label, attempt) for person in "ABCD" for attempt in (1, 2) for label in SIGNS]


class WebcamTest:
    def __init__(self, folder=RESULTS, model=CLASSIFIER):
        folder.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.version = hashlib.sha256(model.read_bytes()).hexdigest()
        self.path = folder / ("webcam-test-" + self.version + ".sqlite3")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                participant TEXT, sign TEXT, attempt INTEGER, prediction TEXT, score REAL,
                landmarks BLOB, PRIMARY KEY (participant, sign, attempt))""")

    def check_model(self):
        if hashlib.sha256(self.model.read_bytes()).hexdigest() != self.version:
            raise ValueError("The installed model changed. Reopen Team webcam test to start its benchmark.")

    def results(self):
        with closing(sqlite3.connect(self.path)) as db:
            return {(p, s, i): pred for p, s, i, pred in
                    db.execute("SELECT participant, sign, attempt, prediction FROM attempts")}

    def save(self, trial, prediction, score, landmarks):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?)",
                       (*trial, prediction, score, np.asarray(landmarks, dtype="<f4").tobytes()))
