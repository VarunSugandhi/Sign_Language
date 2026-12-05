"""Vocabulary and on-disk locations shared by the app and training commands."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_default_work = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "BCG586-ASL" / "workspace"
WORK = Path(os.environ.get("ASL_WORK_DIR", _default_work)).resolve()
SAMPLES = WORK / "data" / "samples"
RESULTS = WORK / "results"
CLASSIFIER = WORK / "models" / "sign_classifier.keras"
LANDMARKER = ROOT / "models" / "hand_landmarker.task"

PHRASES = {
    "HELLO": "Hello.", "THANK_YOU": "Thank you.", "I_LOVE_YOU": "I love you.",
    "HELP_ME": "I need help.", "COME_HERE": "Come here.", "YES": "Yes.",
    "NO": "No.", "AGAIN": "Please repeat that.",
}
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
LABELS = tuple(PHRASES) + tuple(str(i) for i in range(10))
OTHER = "OTHER"  # Unrelated movements for validation and evaluation.


def phrase(label, spoken=False):
    if label in PHRASES:
        return PHRASES[label]
    return NUMBERS[int(label)] if spoken else label
