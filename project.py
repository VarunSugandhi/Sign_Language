"""Vocabulary and on-disk locations shared by the app and training commands."""
import os
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
_default_work = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "BCG586-ASL" / "workspace"
WORK = Path(os.environ.get("ASL_WORK_DIR", _default_work)).resolve()
SAMPLES = WORK / "data" / "samples"
RESULTS = WORK / "results"
CLASSIFIER = ROOT / "models" / "public_signs.keras"
TRACKER_ASSET = "assets/hand_landmarker.task"


@lru_cache(maxsize=1)
def tracker_bytes(path=CLASSIFIER):
    """The hand tracker is a feature extractor packaged with the sign classifier."""
    with ZipFile(path) as bundle:
        try:
            return bundle.read(TRACKER_ASSET)
        except KeyError as error:
            raise ValueError(f"Hand tracking is missing from {path.name}. Restore the complete model file.") from error


PHRASES = {
    "HELLO": "Hello.", "THANK_YOU": "Thank you.", "I_LOVE_YOU": "I love you.",
    "HELP_ME": "I need help.", "COME_HERE": "Come here.", "YES": "Yes.",
    "NO": "No.", "AGAIN": "Please repeat that.",
    "HI": "Hi.", "THUMBS_UP": "Thumbs up.", "THUMBS_DOWN": "Thumbs down.",
    "STOP": "Stop.", "FINISHED": "Finished.",
}
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
GESTURE_NAMES = {"THUMBS_UP": "Thumbs Up / Like", "THUMBS_DOWN": "Thumbs Down / Dislike"}
LABELS = tuple(PHRASES) + tuple(str(i) for i in range(10))
OTHER = "OTHER"  # Unrelated movements for validation and evaluation.
DEMO_LABELS = ("HI", "THUMBS_UP", "THUMBS_DOWN")
RECORDING_TIPS = {
    "HELP_ME": "Rest your thumb-up fist on your other open palm. Move both hands together toward yourself.",
    "HI": "Face the camera and wave your open hand side to side.",
    "HELLO": "Move a flat hand outward from your forehead in a short salute.",
    "THUMBS_UP": "Make a fist with your thumb pointing up. Hold it during capture.",
    "THUMBS_DOWN": "Make a fist with your thumb pointing down. Hold it during capture.",
    "STOP": "Bring the edge of one open hand down onto the other open palm.",
    "FINISHED": "Raise both open hands and twist them so your palms end facing outward.",
    OTHER: "Record an unrelated movement, such as adjusting your sleeve, or an empty scene.",
}


def phrase(label, spoken=False):
    if label in GESTURE_NAMES and not spoken:
        return GESTURE_NAMES[label] + "."
    if label in PHRASES:
        return PHRASES[label]
    return NUMBERS[int(label)] if spoken else label


def sign_name(label):
    if label == OTHER:
        return "Other movement"
    return GESTURE_NAMES.get(label, label.replace("_", " ").capitalize())
