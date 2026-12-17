"""Draw a skeleton on the exact camera image that produced its landmarks."""
import cv2
import numpy as np

from features import HAND_WIDTH, RecoveryView, frame_features, make_hand_tracker, mirrored_rgb

# RGB colors run from thumb to little finger, matching the camera preview.
FINGERS = (
    ((1, 2, 3, 4), (255, 220, 177)),
    ((5, 6, 7, 8), (187, 115, 233)),
    ((9, 10, 11, 12), (255, 199, 38)),
    ((13, 14, 15, 16), (88, 225, 99)),
    ((17, 18, 19, 20), (60, 151, 246)),
)
PALM = ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (17, 0))


def draw_hands(rgb, hands):
    height, width = rgb.shape[:2]
    radius = max(3, round(min(width, height) / 108))
    for hand in hands:
        points = [(round(p.x * (width - 1)), round(p.y * (height - 1))) for p in hand]
        for start, end in PALM:
            cv2.line(rgb, points[start], points[end], (166, 178, 183), radius, cv2.LINE_AA)
        colors = [(241, 78, 76)] * 21
        for joints, color in FINGERS:
            for start, end in zip(joints, joints[1:]):
                cv2.line(rgb, points[start], points[end], color, max(2, radius - 1), cv2.LINE_AA)
                colors[end] = color
        for point, color in zip(points, colors):
            cv2.circle(rgb, point, radius + 1, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(rgb, point, radius, color, -1, cv2.LINE_AA)


class HandPreview:
    """One video tracker per camera session. Used on the preview worker only."""
    def __init__(self):
        self.tracker = None
        self.previous = None
        self.recovery = RecoveryView()
        self.misses = 0
        self.enhance = False
        self.drawn = []

    def warm_up(self):
        if self.tracker is None:
            self.tracker = make_hand_tracker()

    def render(self, frame, timestamp_ms):
        return self.track(frame, timestamp_ms)[:2]

    def track(self, frame, timestamp_ms, overlay=True):
        import mediapipe as mp

        self.warm_up()
        rgb = mirrored_rgb(frame)
        # A single pass per live frame. Try enhanced contrast only in a dim scene.
        if self.enhance:
            result = self.recovery.detect(self.tracker, rgb, timestamp_ms)
        else:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.tracker.detect_for_video(image, timestamp_ms)
        self.previous = frame_features(result, self.previous)
        if self.previous[0] or self.previous[HAND_WIDTH]:
            self.misses = 0
        else:
            self.misses += 1
            if self.misses >= 4:
                sample = frame[::16, ::16]
                self.enhance = not self.enhance and 5 < sample.mean() < 60 and sample.std() > 6
                self.misses = 0
        hands = result.hand_landmarks
        if overlay:
            # Smooth only small display movements. Keep classifier inputs untouched.
            previous, self.drawn = self.drawn, []
            for hand in hands:
                points = np.array([(p.x, p.y) for p in hand])
                if previous:
                    index = min(range(len(previous)), key=lambda i: np.linalg.norm(previous[i][0]-points[0]))
                    old = previous.pop(index)
                    if np.max(np.abs(points-old)) < .04:
                        points = .7 * points + .3 * old
                        for p, (x, y) in zip(hand, points):
                            p.x, p.y = float(x), float(y)
                self.drawn.append(points)
            draw_hands(rgb, hands)
        else:
            self.drawn = []
        return rgb, len(hands), self.previous

    def close(self):
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        self.misses = 0
        self.enhance = False
        self.previous = None
        self.drawn = []
