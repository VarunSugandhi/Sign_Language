"""Shared two-hand feature extraction. Frames are mirrored in this module only."""
import numpy as np

from project import LANDMARKER

STEPS = 24
HAND_WIDTH = 67  # visible, wrist x/y, palm size, 21 wrist-relative xyz points
WIDTH = 2 * HAND_WIDTH
SCHEMA = 1
SHAPE = (STEPS, WIDTH)


def frame_features(result, previous=None):
    slots = np.zeros((2, HAND_WIDTH), dtype=np.float32)
    # Give the strongest handedness estimate its preferred slot first.
    hands = sorted(zip(result.handedness, result.hand_landmarks),
                   key=lambda pair: pair[0][0].score, reverse=True)
    for categories, landmarks in hands:
        side = 0 if categories[0].category_name == "Left" else 1
        if slots[side, 0]:
            side = 1 - side
        xyz = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)
        centered = xyz - xyz[0]
        size = max(float(np.linalg.norm(centered[9])), 0.015)
        slots[side] = np.r_[1, xyz[0, :2], size, (centered / size).ravel()]
    if (previous is not None and len(hands) == 2
            and hands[0][0][0].category_name == hands[1][0][0].category_name):
        # With ambiguous handedness, varying confidence must not swap the
        # wrist trajectories of two hands that are already being tracked.
        last = previous.reshape(2, HAND_WIDTH)
        visible = last[:, 0] > 0
        wrists = last[visible, 1:3]
        direct = np.sum((slots[visible, 1:3] - wrists) ** 2)
        swapped = np.sum((slots[::-1][visible, 1:3] - wrists) ** 2)
        if swapped < direct:
            slots = slots[::-1]
    return slots.ravel()


def has_hand(sequence):
    present = (sequence[:, 0] > 0) | (sequence[:, HAND_WIDTH] > 0)
    return int(present.sum()) >= STEPS // 4


def extract_clip(frames):
    """Sample by elapsed time; preserve missing frames, both slots and wrist paths."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions

    if len(frames) < 6 or frames[-1][0] - frames[0][0] < 1.3:
        raise ValueError("Too few camera frames. Please capture the sign again.")
    if not LANDMARKER.is_file():
        raise FileNotFoundError("Hand tracker is missing. Run setup.ps1 once.")
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=LANDMARKER.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
    )
    times = np.array([t for t, _ in frames])
    targets = np.linspace(times[0], times[-1], STEPS)
    indices = np.abs(times[:, None] - targets).argmin(axis=0)
    detected = {}
    previous = None
    with vision.HandLandmarker.create_from_options(options) as tracker:
        for index in np.unique(indices):
            rgb = cv2.cvtColor(cv2.flip(frames[index][1], 1), cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            at_ms = int((times[index] - times[0]) * 1000)
            previous = frame_features(tracker.detect_for_video(image, at_ms), previous)
            detected[index] = previous
    return np.stack([detected[index] for index in indices])
