"""Rehearse the installed vocabulary and penalize confident guesses on train-only swipes."""
import argparse
import os
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from continuous import ContinuousCapture
from features import dominant_hand_first, has_hand
from project import CLASSIFIER, OTHER, ROOT
from recognition import Recognizer, has_wave, is_horizontal_swipe, save_bundle
from training.train_public_model import augment, read_splits
from training.update_model import digest, load_examples, probabilities


def prepare(rows, labels):
    """Cache every rolling window for batch validation, including release."""
    clips, windows = [], []
    for sample in rows:
        stream = ContinuousCapture()
        indices = []
        clips.append(dominant_hand_first(sample.features))
        indices.append((len(clips)-1, False))
        for i, frame in enumerate(np.pad(sample.features, ((0, 6), (0, 0)))):
            clip = stream.feed(2*i/23, frame)
            if clip is not None:
                clips.append(dominant_hand_first(clip))
                indices.append((len(clips)-1, stream.final))
        windows.append(indices)
    allowed = np.array([has_hand(x) and not is_horizontal_swipe(x) for x in clips])
    truth = np.array([labels.index(s.label) if s.label != OTHER else -1 for s in rows])
    return np.stack(clips), windows, allowed, truth


def measure(probs, data, labels, threshold):
    _, windows, allowed, truth = data
    guesses = np.where(allowed & (probs.max(1) >= threshold), probs.argmax(1), -1)
    if "HI" in labels:
        for i in np.flatnonzero(guesses == labels.index("HI")):
            if not has_wave(data[0][i]):
                guesses[i] = -1
    results = []
    for (first, _), *rest in windows:
        last = live = -1
        for i, final in rest:
            guess = guesses[i]
            if guess >= 0 and (final or guess == last):
                live = guess
                break
            last = guess
        results.append((guesses[first], live))
    correct = np.array(results) == truth[:, None]
    groups = [truth >= 0, truth < 0]
    for group in [set("0123456789"), {"YES", "NO", "FINISHED", "HELLO", "THANK_YOU"},
                  {"THUMBS_UP", "THUMBS_DOWN"}, {"HELP_ME", "AGAIN", "COME_HERE"}]:
        groups.append(np.isin(truth, [labels.index(k) for k in group]))
    return np.array([correct[g].sum(0) for g in groups])


def refine(folder, swipes, install):
    from tensorflow import keras

    parent = digest(CLASSIFIER)
    keras.utils.set_random_seed(942)
    rng = np.random.default_rng(942)
    rec = Recognizer()
    net, labels = rec.model, rec.labels
    parts = read_splits(folder)
    pools = defaultdict(list)
    for s in parts["train"]:
        if s.label in labels and has_hand(s.features):
            pools[s.label].append(dominant_hand_first(s.features))
    for key, meta in {m["data_sha256"]: m for m in rec.config["updates"]}.items():
        path = folder / "additional-data" / (key + ".npz")
        if digest(path) != key:
            raise ValueError("Changed rehearsal data")
        photos = load_examples(path, labels, include_reserved=meta.get("all_usable", False))
        for x, y in zip(photos.x, photos.y):
            pools["photo_" + labels[y]].append(x)
    with np.load(swipes, allow_pickle=False) as f:
        negatives = [dominant_hand_first(x) for x, split in zip(f["features"], f["splits"])
                     if split == "train" and has_hand(x)]
    validation = prepare(parts["val"], labels)
    raw = probabilities(net, validation[0])
    initial = np.array([rec.minimum(labels[k]) for k in raw.argmax(1)])
    baseline = measure(raw, validation, labels, initial)
    print("Known, rejection, digits, everyday, thumbs, targeted", baseline.tolist(), flush=True)
    original = net.get_weights()
    best, weights = 0, None
    # Tighten review for labels repeatedly predicted on unrelated validation clips.
    errors = defaultdict(set)
    for i, window in enumerate(validation[1]):
        if validation[3][i] == -1:
            for j, _ in window:
                if validation[2][j] and raw[j].max() >= rec.threshold:
                    errors[labels[raw[j].argmax()]].add(i)
    risky = [key for key, values in errors.items() if len(values) >= 3]
    print("Frequent false guesses", risky, flush=True)
    for layer in net.layers[:-1]:
        layer.trainable = False
    net.compile(optimizer=keras.optimizers.Adam(.0003), loss="categorical_crossentropy")
    for epoch in range(1, 15):
        rows, targets = [], []
        for key, pool in pools.items():
            label = key.removeprefix("photo_")
            count = 180 if label in {"HELP_ME", "AGAIN", "COME_HERE", "THUMBS_UP", "NO"} else 82
            for i in rng.choice(len(pool), count):
                x = pool[i]
                if rng.random() < .75:
                    x = augment(x, rng)
                if rng.random() < .14:
                    ids = np.flatnonzero(x[:, 0] + x[:, 67])
                    if len(ids) >= 5:
                        x = np.pad(x[ids[np.linspace(0, len(ids)-1, 14).round().astype(int)]], ((5,5),(0,0)))
                rows.append(x)
                targets.append(labels.index(label))
        # Uniform targets teach uncertainty without adding a spoken class.
        for i in rng.choice(len(negatives), 3):
            rows.append(augment(negatives[i], rng))
        x = np.stack(rows)
        y = np.full((len(x), len(labels)), 1/len(labels), dtype=np.float32)
        y[:len(targets)] = np.eye(len(labels))[targets]
        for batch in np.array_split(rng.permutation(len(y)), 48):
            net.train_on_batch(x[batch], y[batch])
        fitted = net.get_weights()
        # Restrict weight changes to the three weakest word outputs.
        columns = [labels.index(k) for k in ("HELP_ME", "AGAIN", "COME_HERE")]
        for a, b in zip(original[-2:], fitted[-2:]):
            changed = a.copy()
            changed[..., columns] = b[..., columns]
            b[...] = changed
        net.set_weights(fitted)
        p = probabilities(net, validation[0])
        for cutoff in (.95, .98, .995, .999):
            threshold = np.array([max(cutoff, rec.threshold) if labels[k] in risky else rec.threshold for k in p.argmax(1)])
            score = measure(p, validation, labels, threshold)
            delta = score - baseline
            utility = delta.sum(1) @ [1, 1.3, .5, .3, .3, .4]
            if cutoff == .98:
                print(epoch, delta.tolist(), flush=True)
            if utility > best and delta[:3].min() >= 0 and delta[3:].sum(1).min() >= 0:
                best, weights, chosen = utility, net.get_weights(), (epoch, cutoff, score)
    if weights is None:
        print("No validation gain meeting safeguards")
        return
    epoch, cutoff, score = chosen
    print("Selected", epoch, cutoff, score.tolist(), flush=True)
    if not install:
        return
    net.set_weights(weights)
    for layer in net.layers:
        layer.trainable = True
    config = dict(rec.config, guarded_labels=risky, guard_threshold=cutoff, refinement=dict(parent=parent, epochs=epoch,
                  negatives=len(negatives), validation=score.tolist(), seed=942))
    temp = CLASSIFIER.with_name(uuid4().hex + ".keras")
    try:
        save_bundle(net, config, temp, CLASSIFIER)
        checked = Recognizer(temp)
        saved = probabilities(checked.model, validation[0])
        thresholds = np.array([checked.minimum(labels[i]) for i in saved.argmax(1)])
        if not np.array_equal(score, measure(saved, validation, labels, thresholds)):
            raise ValueError("Saved validation results changed")
        if digest(CLASSIFIER) != parent:
            raise RuntimeError("Classifier changed during training")
        os.replace(temp, CLASSIFIER)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    refine(ROOT / "results/public-training", ROOT / "results/two-source/swipes.npz", args.install)
