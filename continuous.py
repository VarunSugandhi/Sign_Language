"""Separate intentional signs using a short hand-free interval."""
from collections import deque

import numpy as np

from features import HAND_WIDTH, STEPS


class ContinuousCapture:
    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = deque()
        self.last_seen = None
        self.next_check = 0
        self.candidate = None
        self.locked = False
        self.progress = 0
        self.final = False
        self.quick = False

    def feed(self, now, features, busy=False):
        visible = bool(features[0] or features[HAND_WIDTH])
        if not visible:
            if self.last_seen is not None and now - self.last_seen >= .32 and not busy:
                duration = self.last_seen - self.frames[0][0]
                # A rapid sign needs six separate observations and explicit review.
                rapid = .20 <= duration < .33 and len(self.frames) >= 6
                if (not self.locked and not self.final and len(self.frames) >= 5
                        and (duration >= .33 or rapid)):
                    # Dynamic signs may finish before the second rolling prediction.
                    # The training clips include the lead-in and return to rest.
                    self.final = True
                    self.quick = rapid
                    return self.sample(self.last_seen, padding=5)
                self.reset()
            return None
        if self.final:
            if busy:
                return None
            self.reset()
        self.last_seen = now
        if self.locked:
            return None
        self.frames.append((now, features))
        while now - self.frames[0][0] > 2:
            self.frames.popleft()
        elapsed = now - self.frames[0][0]
        self.progress = min(1, elapsed / 1.25)
        if busy or elapsed < .85 or len(self.frames) < 6 or now < self.next_check:
            return None
        self.next_check = now + .35
        return self.sample(now)

    def sample(self, now, padding=0):
        times = np.array([t for t, _ in self.frames])
        targets = np.linspace(times[0], now, STEPS - 2 * padding)
        indices = np.abs(times[:, None] - targets).argmin(axis=0)
        clip = np.stack([self.frames[i][1] for i in indices])
        return np.pad(clip, ((padding, padding), (0, 0))) if padding else clip

    def timing_checks(self):
        """Snapshot two different lead-in lengths before dispatch to a worker."""
        if not self.final:
            return ()
        return tuple(self.sample(self.last_seen, padding=n) for n in (3, 6))

    def release_only(self, guess):
        """A release prediction without a matching recent window needs review."""
        return self.final and (not self.candidate or self.candidate[0] != guess)

    def confirm(self, guess, score):
        """Confirm a completed sign on release or require two matching live windows."""
        if self.quick and score < .98:
            return None
        if self.final and guess is not None:
            self.locked = True
            if not self.release_only(guess):
                score = min(score, self.candidate[1])
            return guess, score
        previous = self.candidate
        self.candidate = (guess, score)
        if not self.locked and guess is not None and previous and guess == previous[0]:
            self.locked = True
            self.progress = 1
            return guess, min(previous[1], score)
        return None
