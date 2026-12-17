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
    if previous is not None and hands and slots[:, 0].any():
        last = previous.reshape(2, HAND_WIDTH)
        visible = last[:, 0] > 0
        ambiguous = (len(hands) == 2 and
                     hands[0][0][0].category_name == hands[1][0][0].category_name)
        # Keep a weak handedness estimate from flipping a tracked wrist.
        weak = min(categories[0].score for categories, _ in hands) < .75
        if slots[:, 0].all() and (ambiguous or weak):
            wrists = last[visible, 1:3]
            direct = np.sum((slots[visible, 1:3] - wrists) ** 2)
            swapped = np.sum((slots[::-1][visible, 1:3] - wrists) ** 2)
            if swapped + (0 if ambiguous else .01) < direct:
                slots = slots[::-1]
        elif weak and len(hands) == 1 and visible.sum() == 1:
            old = int(visible.argmax())
            if not slots[old, 0] and np.linalg.norm(slots[1-old, 1:3] - last[old, 1:3]) < .1:
                slots = slots[::-1]
    return slots.ravel()


def has_hand(sequence):
    present = (sequence[:, 0] > 0) | (sequence[:, HAND_WIDTH] > 0)
    return int(present.sum()) >= STEPS // 4


def bridge_gaps(sequence):
    """Interpolate one or two missing steps only within a continuous wrist track."""
    if not has_hand(sequence):
        return sequence
    hands = sequence.copy().reshape(-1, 2, HAND_WIDTH)
    for hand in hands.transpose(1, 0, 2):
        seen = np.flatnonzero(hand[:, 0])
        steps = np.diff(seen)
        for i in np.flatnonzero((steps > 1) & (steps <= 3)):
            left, right = seen[i:i+2]
            a, b = hand[left], hand[right]
            size = min(a[3], b[3])
            if (size <= 0 or max(a[3], b[3]) > 1.5 * size
                    or np.linalg.norm(a[1:3] - b[1:3]) > min(.18, 1.5 * size)):
                continue
            for step in range(left + 1, right):
                hand[step] = a + (b - a) * ((step - left) / (right - left))
    return hands.reshape(sequence.shape)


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


def make_hand_tracker(recovery=False):
    from mediapipe.tasks.python import vision, BaseOptions

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=tracker_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.30 if recovery else .50,
        min_hand_presence_confidence=.40 if recovery else .55,
        min_tracking_confidence=.50 if recovery else .55,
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


class RecoveryView:
    """Lift local contrast and surround near-edge hands with a neutral margin."""

    def __init__(self):
        import cv2
        self.contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(6, 6))

    def detect(self, tracker, rgb, timestamp):
        import cv2
        import mediapipe as mp

        h, w = rgb.shape[:2]
        top, left = round(.14 * h), round(.14 * w)
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        ycc[:, :, 0] = self.contrast.apply(ycc[:, :, 0])
        enhanced = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        padded = cv2.copyMakeBorder(enhanced, top, top, left, left, cv2.BORDER_CONSTANT,
                                    value=(110, 110, 110))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=padded)
        result = tracker.detect_for_video(image, timestamp)
        # Always return landmarks in the coordinates of the displayed image.
        for hand in result.hand_landmarks:
            for pt in hand:
                pt.x = (pt.x * (w + 2 * left) - left) / w
                pt.y = (pt.y * (h + 2 * top) - top) / h
                pt.z *= 1 + 2 * left / w
        return result


def _track_clip(frames, recovery=False):
    sequence = []
    previous = None
    view = RecoveryView() if recovery else None
    with make_hand_tracker(recovery) as tracker:
        for image, at_ms, count in video_frames(frames):
            result = (view.detect(tracker, image.numpy_view(), at_ms) if view
                      else tracker.detect_for_video(image, at_ms))
            previous = frame_features(result, previous)
            sequence.extend([previous] * count)
    return np.stack(sequence)


def extract_clip(frames):
    """Retry failed tracking only, using the same embedded landmark detector."""
    first = _track_clip(frames)
    if has_hand(first) or not any(frame[::16, ::16].std() > 6 for _, frame in frames):
        return first
    recovered = _track_clip(frames, recovery=True)
    return recovered if has_hand(recovered) else first
