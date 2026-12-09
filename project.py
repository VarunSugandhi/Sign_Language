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
STARTER_MODEL = ROOT / "models" / "gesture_recognizer.task"
DATASET_MODEL = ROOT / "models" / "public_signs.keras"

PHRASES = {
    "HELLO": "Hello.", "THANK_YOU": "Thank you.", "I_LOVE_YOU": "I love you.",
    "HELP_ME": "I need help.", "COME_HERE": "Come here.", "YES": "Yes.",
    "NO": "No.", "AGAIN": "Please repeat that.",
    "HI": "Hi.", "THUMBS_UP": "Thumbs up.", "THUMBS_DOWN": "Thumbs down.",
    "STOP": "Stop.", "FINISHED": "Finished.",
}
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
LABELS = tuple(PHRASES) + tuple(str(i) for i in range(10))
OTHER = "OTHER"  # Unrelated movements for validation and evaluation.
DEMO_LABELS = ("HI", "THUMBS_UP", "THUMBS_DOWN")
RECORDING_TIPS = {
    "HI": "Face the camera and wave your open hand side to side.",
    "HELLO": "Move a flat hand outward from your forehead in a short salute.",
    "THUMBS_UP": "Make a fist with your thumb pointing up. Hold it during capture.",
    "THUMBS_DOWN": "Make a fist with your thumb pointing down. Hold it during capture.",
    "STOP": "Bring the edge of one open hand down onto the other open palm.",
    "FINISHED": "Raise both open hands and twist them so your palms end facing outward.",
    OTHER: "Record an unrelated movement, such as adjusting your sleeve, or an empty scene.",
}


def phrase(label, spoken=False):
    if label in PHRASES:
        return PHRASES[label]
    return NUMBERS[int(label)] if spoken else label


def sign_name(label):
    return "Other movement" if label == OTHER else label.replace("_", " ").capitalize()
