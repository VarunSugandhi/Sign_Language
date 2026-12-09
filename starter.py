"""Offline first-run recognition using MediaPipe's pretrained gesture classifier."""
from collections import Counter
from itertools import groupby
from math import hypot
from statistics import median

from features import video_frames
from project import STARTER_MODEL

STATIC_LABELS = {"Thumb_Up": "THUMBS_UP", "Thumb_Down": "THUMBS_DOWN", "ILoveYou": "I_LOVE_YOU"}
STARTER_LABELS = (*STATIC_LABELS.values(), "HI")


def side_to_side(points):
    """A wave travels sideways and comes back, by a visible fraction of a palm."""
    x, y, widths = zip(*points)
    excursion = max(0.035, median(widths) * 0.5)
    if max(y) - min(y) > max(x) - min(x):
        return False
    for i in range(1, len(x) - 1):
        before, after = x[:i], x[i + 1:]
        if (x[i] - max(min(before), min(after)) >= excursion
                or min(max(before), max(after)) - x[i] >= excursion):
            return True
    return False


def clip_label(observations):
    """Use agreement across frames for held poses and a continuous open palm for Hi."""
    votes = Counter(pose for pose, _ in observations if pose in STATIC_LABELS)
    if votes:
        pose, count = votes.most_common(1)[0]
        if count >= max(4, 0.6 * len(observations)):
            return STATIC_LABELS[pose]
    for open_palm, run in groupby(observations, key=lambda item: item[0] == "Open_Palm"):
        if open_palm:
            points = [point for _, point in run]
            if len(points) >= max(5, 0.4 * len(observations)) and side_to_side(points):
                return "HI"
    return None


def recognize_starter(frames):
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_buffer=STARTER_MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
    )
    observations = []
    with vision.GestureRecognizer.create_from_options(options) as model:
        for image, at_ms, _ in video_frames(frames):
            result = model.recognize_for_video(image, at_ms)
            best = result.gestures[0][0] if result.gestures and result.gestures[0] else None
            pose = best.category_name if best and best.score >= 0.55 else None
            point = None
            if pose == "Open_Palm":
                hand = result.hand_landmarks[0]
                # The middle fingertip moves even when the wrist stays still.
                width = hypot(hand[5].x - hand[17].x, hand[5].y - hand[17].y)
                point = (hand[12].x, hand[12].y, width)
            observations.append((pose, point))
    return clip_label(observations)
