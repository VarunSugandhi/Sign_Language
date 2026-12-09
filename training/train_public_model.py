"""Fit and evaluate the public-data model from labeled, signer-split landmark files."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import numpy as np

from features import HAND_WIDTH, SCHEMA, SHAPE, STEPS, dominant_hand_first, has_hand
from project import CLASSIFIER, DATASET_MODEL, LABELS, OTHER
from recognition import METADATA, Recognizer
from training.dataset import Sample, load_samples
from training.train_model import calibrate, require_labels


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
    return parts


def add_team_recordings(parts, rows, labels, validation, test):
    if not validation or not test or validation == test:
        raise ValueError("Choose separate validation and test participants.")
    extra = {split: [] for split in parts}
    for row in rows:
        if row.label not in (*labels, OTHER):
            continue
        split = "val" if row.signer == validation else "test" if row.signer == test else "train"
        if split == "train" and row.label == OTHER:
            continue
        extra[split].append(Sample(row.features, row.label, "team-" + row.signer, row.session))
    require_labels(extra["train"], labels, "Local training participants")
    existing = {s.label for s in parts["train"]}
    require_labels(extra["val"], set(labels) - existing, "Local validation participant")
    for split in parts:
        parts[split].extend(extra[split])
    return {name: len(rows) for name, rows in extra.items()}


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


def fit(parts, labels):
    from tensorflow import keras

    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)
    train = [s for s in parts["train"] if s.label in labels and has_hand(s.features)]
    val = parts["val"]
    require_labels(train, labels, "Training")
    require_labels(val, (*labels, OTHER), "Validation")
    x, y = [], []
    for row in train:
        seq = dominant_hand_first(row.features)
        for variant in [seq, *(augment(seq, rng) for _ in range(8))]:
            x.append(variant)
            y.append(labels.index(row.label))
    vx = np.stack([dominant_hand_first(s.features) for s in val])
    valid = [i for i, s in enumerate(val) if s.label in labels and has_hand(s.features)]
    inputs = keras.Input(shape=SHAPE)
    h = keras.layers.Conv1D(96, 3, padding="same", activation="relu")(inputs)
    h = keras.layers.Conv1D(96, 3, padding="same", activation="relu")(h)
    bins = keras.layers.Flatten()(keras.layers.AveragePooling1D(8)(h))
    peaks = keras.layers.GlobalMaxPooling1D()(h)
    h = keras.layers.Concatenate()([bins, peaks])
    h = keras.layers.Dropout(.3)(h)
    h = keras.layers.Dense(96, activation="relu")(h)
    outputs = keras.layers.Dense(len(labels), activation="softmax")(h)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(.001), loss="sparse_categorical_crossentropy")
    model.fit(np.stack(x), np.asarray(y), epochs=85, batch_size=32, verbose=0,
              validation_data=(vx[valid], np.array([labels.index(val[i].label) for i in valid])),
              callbacks=[keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True)])
    probs = model(vx, training=False).numpy()
    threshold = calibrate(labels, val, probs)
    return model, threshold, Counter(s.label for s in train)


def train_public(folder, output, team_labels=(), validation="c", test="d"):
    parts = read_splits(folder)
    report = folder
    local_counts = {}
    if team_labels:
        local_counts = add_team_recordings(parts, load_samples(), team_labels, validation, test)
        report = folder / "team-evaluations" / uuid4().hex[:12]
        report.mkdir(parents=True)
    labels = [label for label in LABELS if any(s.label == label for s in parts["train"])]
    model, threshold, used = fit(parts, labels)
    config = dict(schema=SCHEMA, labels=labels, threshold=threshold, alignment="dominant-hand-first-v1",
                  sources=["ASL Citizen", "WLASL v0.3", "Sign Language Digits Dataset (5 only)"])
    if team_labels:
        config.update(validation_signer=validation, test_signer=test,
                      train_signers=sorted({s.signer.removeprefix("team-") for s in parts["train"]
                                            if s.signer.startswith("team-")}))
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_name(uuid4().hex + ".keras")
    try:
        from tensorflow import keras
        inference_model = keras.Model(model.input, model.output)
        inference_model.save(temp, include_optimizer=False)
        with ZipFile(temp, "a") as bundle:
            bundle.writestr(METADATA, json.dumps(config))
        recognizer = Recognizer(temp)
        results = []
        for s in parts["test"]:
            guess, score = recognizer.predict(s.features)
            results.append((s.session, s.signer, s.label, guess or "RETRY", score))
        with (report / "test-predictions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("clip", "signer", "actual", "predicted", "score"))
            writer.writerows(results)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    summary = dict(counts={k: len(v) for k, v in parts.items()}, training_used=dict(used),
                   participant_groups={k: len({s.signer for s in v}) for k, v in parts.items()},
                   local_counts=local_counts, threshold=threshold, scores={})
    for label in (*labels, OTHER):
        subset = [r[3] for r in results if r[2] == label]
        summary["scores"][label] = dict(total=len(subset), correct=subset.count("RETRY" if label == OTHER else label),
                                        rejected=subset.count("RETRY"))
    print(json.dumps(summary, indent=2))
    (report / "evaluation.json").write_text(json.dumps(summary, indent=2))
    print(f"Model: {output}\nEvaluation: {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--team-labels", nargs="+", choices=LABELS, default=())
    parser.add_argument("--validation-signer", default="C")
    parser.add_argument("--test-signer", default="D")
    args = parser.parse_args()
    output = args.output or (CLASSIFIER if args.team_labels else DATASET_MODEL)
    train_public(args.folder, output, args.team_labels, args.validation_signer.strip().casefold(),
                 args.test_signer.strip().casefold())
