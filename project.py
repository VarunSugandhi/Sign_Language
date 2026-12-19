"""Vocabulary and on-disk locations shared by the app and training commands."""
import hashlib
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


def digest(path):
    """Identify a file without reading the whole model or dataset into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    "PLEASE": "Please.", "SORRY": "Sorry.", "GOODBYE": "Goodbye.",
    "WATER": "Water.", "FOOD": "Food.", "OKAY": "Okay.",
}
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
GESTURE_NAMES = {"THUMBS_UP": "Thumbs Up / Like", "THUMBS_DOWN": "Thumbs Down / Dislike",
                 "FOOD": "Food / Eat"}
ESSENTIALS = ("PLEASE", "HELP_ME", "SORRY", "GOODBYE", "WATER", "FOOD", "OKAY")
DIGITS = tuple("0123456789")
GUIDE_VIDEOS = ("HELLO", "THANK_YOU", "YES", "NO", "FINISHED")
LABELS = tuple(PHRASES) + DIGITS
OTHER = "OTHER"  # Unrelated movements for validation and evaluation.
DEMO_LABELS = ("HI", "THUMBS_UP", "THUMBS_DOWN")
RECORDING_TIPS = {
    "THANK_YOU": "Move a flat hand from your chin outward toward the listener.",
    "YES": "Nod your closed fist up and down at the wrist.",
    "NO": "Close your index and middle fingers against your thumb.",
    "I_LOVE_YOU": "Extend your thumb, index finger and little finger with your palm facing out.",
    "AGAIN": "Bring the fingertips of your curved dominant hand into your other open palm.",
    "COME_HERE": "Curl your index finger toward yourself in a beckoning motion.",
    "0": "Curve your fingers toward your thumb to form an O.",
    "1": "Raise your index finger and tuck the other fingers in.",
    "2": "Extend your index and middle fingers in a V.",
    "3": "Extend your thumb, index and middle fingers.",
    "4": "Extend four fingers and fold the thumb across your palm.",
    "5": "Spread all five fingers.",
    "6": "Touch your thumb to your little finger. Extend the other three fingers.",
    "7": "Touch your thumb to your ring finger. Extend the other three fingers.",
    "8": "Touch your thumb to your middle finger. Extend the other three fingers.",
    "9": "Touch your thumb to your index finger. Extend the other three fingers.",
    "PLEASE": "Place a flat hand on your chest and move it in a small circle.",
    "HELP_ME": "Rest a thumb-up fist on your other palm. Lift both hands toward yourself. Confirm “I need help” before adding it.",
    "SORRY": "Make a fist with your thumb alongside your fingers. Circle it over your chest.",
    "GOODBYE": "Face your palm outward. Bend your fingers down and open them again twice. For Hi, wave sideways.",
    "WATER": "Make a W with your index, middle and ring fingers. Tap the index side of your hand against your chin.",
    "FOOD": "Bring your fingertips and thumb together and tap them against your lips.",
    "OKAY": "Form an O, then a K. Raise your index and middle fingers with the thumb between them.",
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


def append_token(text, sign):
    """Return only the insertion, keeping each captured sign individually undoable."""
    if not text or text[-1].isspace():
        return phrase(sign)
    if text[-1].isdigit():
        return phrase(sign) if sign.isdigit() else ". " + phrase(sign)
    return " " + phrase(sign)


def sign_name(label):
    if label == OTHER:
        return "Other movement"
    return GESTURE_NAMES.get(label, label.replace("_", " ").capitalize())
