"""Fit and evaluate the public-data model from labeled, signer-split landmark files."""
import argparse
import json
from pathlib import Path

import numpy as np

from features import HAND_WIDTH, SHAPE, STEPS
from project import CLASSIFIER, DEMO_LABELS, ESSENTIALS, LABELS, OTHER
from training.dataset import Sample, load_samples
from training.train_model import fit_recordings, train


def read_splits(folder):
    parts = {name: [] for name in ("train", "val", "test")}
    seen = set()
    participants = {}
    for file in ("manifest.json", "five-manifest.json"):
        for item in json.loads((folder / file).read_text()):
            name, signer, split = item["name"], item["signer"], item["split"]
            if name in seen or participants.setdefault(signer, split) != split:
                raise ValueError("Duplicate recording or participant shared between splits.")
            seen.add(name)
            seq = np.load(folder / "features" / (Path(name).stem + ".npy"), allow_pickle=False)
            if seq.shape != SHAPE or not np.isfinite(seq).all():
                raise ValueError(f"Invalid landmarks in {name}")
            parts[split].append(Sample(seq, item["label"], signer, name))
    archives = (
        ("gesture-clips.npz", "jester", DEMO_LABELS),
        ("sparsh-clips.npz", "sparsh", ("THUMBS_UP", "THUMBS_DOWN")),
        ("google-asl-clips.npz", "popsign", ("HELLO", "THANK_YOU", "YES", "NO", "FINISHED", *ESSENTIALS)),
    )
    for filename, source, allowed_labels in archives:
        gestures = folder / filename
        if not gestures.is_file():
            continue
        with np.load(gestures, allow_pickle=False) as data:
            for seq, label, split, clip_id in zip(data["features"], data["labels"], data["splits"], data["ids"], strict=True):
                name = f"{source}-{clip_id}"
                if (name in seen or label not in allowed_labels or split not in parts
                        or seq.shape != SHAPE or not np.isfinite(seq).all()):
                    raise ValueError(f"Invalid or repeated gesture recording {name}.")
                seen.add(name)
                parts[str(split)].append(Sample(seq, str(label), f"{source}-unknown", name))
    return parts


def augment(sequence, rng):
    # Vary the gesture's timing and camera framing on training clips only.
    times = (np.arange(STEPS) - (STEPS - 1) / 2) * rng.uniform(.72, 1.28)
    times += (STEPS - 1) / 2 + rng.uniform(-3, 3)
    sequence = sequence[np.clip(np.rint(times).astype(int), 0, STEPS - 1)].copy()
    hands = sequence.reshape(STEPS, 2, HAND_WIDTH)
    offset = rng.uniform(-.09, .09, 2)
    hands[:, :, 1:3] += hands[:, :, :1] * offset
    hands[:, :, 3] *= rng.uniform(.7, 1.25)
    joints = hands[:, :, 4:].reshape(STEPS, 2, 21, 3)
    angle = rng.uniform(-.22, .22)
    co, si = np.cos(angle), np.sin(angle)
    joints[..., :2] = joints[..., :2] @ np.array([[co, -si], [si, co]], dtype=np.float32)
    joints[..., 2] *= rng.uniform(.75, 1.25)
    return sequence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update the installed classifier from prepared recording splits.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--team-labels", nargs="+", choices=LABELS)
    parser.add_argument("--validation-signer", default="C")
    parser.add_argument("--test-signer", default="D")
    parser.add_argument("--epochs", type=int, default=55)
    args = parser.parse_args()
    if args.team_labels:
        train(load_samples(), args.team_labels, args.validation_signer.strip().casefold(),
              args.test_signer.strip().casefold(), args.epochs, replay_folder=args.folder)
    else:
        parts = read_splits(args.folder)
        targets = [label for label in LABELS if any(s.label == label for s in parts["train"])]
        fit_recordings(parts["train"], parts["val"], targets, path=CLASSIFIER, source="Prepared public sign recordings",
                       epochs=args.epochs, replay_folder=args.folder)
