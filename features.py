"""Shared camera orientation and two-hand feature extraction."""
import numpy as np

from project import tracker_bytes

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
        # Ignore severely cropped hands without discarding the other hand.
        if np.count_nonzero(((xyz[:, :2] < -.04) | (xyz[:, :2] > 1.04)).any(axis=1)) >= 6:
            continue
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


def dominant_hand_first(sequence):
    """Align left- and right-handed performances for the public-data classifier."""
    hands = sequence.copy().reshape(STEPS, 2, HAND_WIDTH)
    # Prefer the hand visible for more of the clip, with height as a tie breaker.
    presence = hands[:, :, 0]
    activity = (presence * (1.25 - .5 * hands[:, :, 2])).sum(axis=0)
    if activity[0] > activity[1]:
        hands[:, :, 1] = presence - hands[:, :, 1]
        hands[:, :, 4::3] *= -1
    else:
        hands = hands[:, ::-1]
    return hands.reshape(SHAPE)


def mirrored_rgb(frame):
    import cv2
    rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
    # Bound the gain so sensor noise in a dark room stays manageable.
    brightness = rgb[::16, ::16].mean()
    if brightness < 82:
        rgb = cv2.convertScaleAbs(rgb, alpha=min(1.85, 82 / max(1, brightness)))
    return rgb


def make_hand_tracker():
    from mediapipe.tasks.python import vision, BaseOptions

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=tracker_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_presence_confidence=.55, min_tracking_confidence=.55,
    )
    return vision.HandLandmarker.create_from_options(options)


def video_frames(frames):
    """Yield each sampled image once, its timestamp, and how many time steps use it."""
    import mediapipe as mp

    if len(frames) < 6 or frames[-1][0] - frames[0][0] < 1.3:
        raise ValueError("Too few camera frames. Please capture the sign again.")
    times = np.array([t for t, _ in frames])
    targets = np.linspace(times[0], times[-1], STEPS)
    indices = np.abs(times[:, None] - targets).argmin(axis=0)
    unique, repeats = np.unique(indices, return_counts=True)
    for index, count in zip(unique, repeats):
        rgb = mirrored_rgb(frames[index][1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        yield image, int((times[index] - times[0]) * 1000), count


def extract_clip(frames):
    """Preserve missing frames, both slots and wrist paths for the team classifier."""
    sequence = []
    previous = None
    with make_hand_tracker() as tracker:
        for image, at_ms, count in video_frames(frames):
            previous = frame_features(tracker.detect_for_video(image, at_ms), previous)
            sequence.extend([previous] * count)
    return np.stack(sequence)
