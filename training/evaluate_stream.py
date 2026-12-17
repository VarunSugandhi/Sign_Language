"""Replay saved 24-frame clips through the app without accessing a camera."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from continuous import ContinuousCapture
from features import STEPS
from project import OTHER, SAMPLES
from recognition import Recognizer, needs_confirmation
from training.dataset import iter_samples


def replay_result(recognizer, features):
    """Use a two-second clip and simulate a half-second rest afterward."""
    stream = ContinuousCapture()
    for step, frame in enumerate(np.pad(features, ((0, 6), (0, 0)))):
        clip = stream.feed(2 * step / (STEPS - 1), frame)
        if clip is not None:
            label, score, review = recognizer.predict_live(clip, stream.timing_checks(), stream.candidate)
            result = stream.confirm(label, score)
            if result is not None:
                return result[0], stream.quick or review or needs_confirmation(*result)
    return None, False


def replay(recognizer, features):
    return replay_result(recognizer, features)[0]


def evaluate(recognizer, samples):
    rows = {}
    for sample in samples:
        expected = None if sample.label == OTHER else sample.label
        single, _ = recognizer.predict(sample.features)
        live, review = replay_result(recognizer, sample.features)
        counts = rows.setdefault(sample.label, Counter())
        counts.update(total=1, single=int(single == expected), continuous=int(live == expected),
                      automatic=int(live is not None and not review),
                      wrong_auto=int(live is not None and not review and live != expected))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--samples", type=Path, default=SAMPLES)
    source.add_argument("--public", type=Path, help="Prepared public training folder. Reads only test clips for scoring.")
    args = parser.parse_args()
    if args.public:
        from training.train_public_model import read_splits
        samples = read_splits(args.public)["test"]
    else:
        samples = iter_samples(args.samples)
    rows = evaluate(Recognizer(), samples)
    print("Two-second simulation, first prediction including review suggestions")
    print("Sign                     Single    Continuous    Clips")
    total = Counter()
    for name, row in sorted(rows.items()):
        print(f"{name:23} {row['single']:7} {row['continuous']:13} {row['total']:8}")
        if name != OTHER:
            total.update(row)
    print(f"Known signs             {total['single']:7} {total['continuous']:13} {total['total']:8}")
    if OTHER in rows:
        print("OTHER counts correct rejections.")
        print(f"Unrelated clips automatically added: {rows[OTHER]['automatic']} / {rows[OTHER]['total']}")
    print(f"Known clips automatically added: {total['automatic']} including {total['wrong_auto']} errors")


if __name__ == "__main__":
    main()
