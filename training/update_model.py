"""Continue training the installed sign classifier on additional landmark data."""
import argparse
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from features import HAND_WIDTH, SCHEMA, SHAPE, STEPS, dominant_hand_first, has_hand
from project import CLASSIFIER, OTHER, ROOT
from recognition import Recognizer, save_bundle
from training.dataset import iter_samples
from training.train_public_model import augment, read_splits


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class AdditionalData:
    x: np.ndarray
    y: np.ndarray
    static: bool
    original_count: int
    val_x: np.ndarray
    val_y: np.ndarray


def load_examples(path, labels, *, include_reserved=False):
    with np.load(path, allow_pickle=False) as data:
        x, y = data["features"], data["labels"]
        if data["schema"].item() != SCHEMA or x.shape[1:] not in (SHAPE, (SHAPE[1],)):
            raise ValueError(f"Incompatible features in {path}")
        if y.shape != (len(x),) or not set(y.tolist()).issubset(labels) or not np.isfinite(x).all():
            raise ValueError(f"Invalid examples or labels outside the installed vocabulary in {path}")
    static = x.ndim == 2
    if static:
        x = np.repeat(x[:, None], STEPS, axis=1)
    usable = np.array([has_hand(seq) for seq in x], dtype=bool)
    if set(y[usable]) != set(y) or not usable.any():
        raise ValueError(f"A class in {path} has no detectable hands")
    aligned = np.stack([dominant_hand_first(seq) for seq in x[usable]])
    targets = np.array([labels.index(label) for label in y[usable]])
    if include_reserved:
        return AdditionalData(aligned, targets, static, len(x), aligned[:0], targets[:0])
    # Identical normalized poses share a split. This is an image-level validation
    # sample; signer-independent evaluation comes from the separate video corpus.
    validation = np.array([hashlib.sha256(seq.round(3).tobytes()).digest()[0] < 38 for seq in aligned])
    if not validation.any() or set(targets[~validation]) != set(targets):
        raise ValueError("Too few distinct examples to fit and validate all supplied labels.")
    return AdditionalData(aligned[~validation], targets[~validation], static, len(x),
                          aligned[validation], targets[validation])


def probabilities(model, x):
    return np.concatenate([model(x[start:start + 128], training=False).numpy() for start in range(0, len(x), 128)])


def evaluation_inputs(rows, labels):
    x = np.stack([dominant_hand_first(s.features) for s in rows])
    truth = np.array([labels.index(s.label) if s.label != OTHER else -1 for s in rows])
    visible = np.array([has_hand(s.features) for s in rows])
    return x, truth, visible


def metrics(probs, truth, visible, threshold, labels):
    pred = np.where(visible & (probs.max(axis=1) >= threshold), probs.argmax(axis=1), -1)
    digits = np.isin(truth, [i for i, label in enumerate(labels) if label.isdigit()])
    groups = {"digits": digits, "words": (~digits) & (truth >= 0), "unrelated": truth < 0}
    return {name: {"correct": int(np.sum((pred == truth) & mask)), "total": int(mask.sum()),
                   "retry": int(np.sum((pred < 0) & mask))}
            for name, mask in groups.items()}


def objective(groups):
    return sum(weight * groups[key]["correct"] / groups[key]["total"]
               for key, weight in (("digits", .4), ("words", .35), ("unrelated", .25)))


def training_batch(old_x, old_y, digit_rows, additions, rng):
    """Replay past recordings alongside new data; photos represent single held poses."""
    samples, targets = [], []
    digit_targets = set(old_y[digit_rows])
    for data in additions:
        for seq, target in zip(data.x, data.y):
            single_hand_digit = data.static and target in digit_targets and not seq[:, HAND_WIDTH].any()
            if single_hand_digit and rng.random() < .65:
                # Keep the new finger shape, but vary the hand's size, path and visibility
                # using real training clips to approximate webcam framing.
                guide = old_x[rng.choice(digit_rows), :, :4]
                seq = seq.copy()
                seq[:, :4] = guide
                seq[:, 4:HAND_WIDTH] *= guide[:, :1]
            samples.append(augment(seq, rng))
            targets.append(target)
    for index in rng.integers(len(old_x), size=len(samples)):
        seq = old_x[index]
        samples.append(augment(seq, rng) if rng.random() < .8 else seq)
        targets.append(old_y[index])
    return np.stack(samples), np.asarray(targets)


def update(archive, source, folder, epochs, *, include_reserved=False):
    from tensorflow import keras

    keras.utils.set_random_seed(73)
    rng = np.random.default_rng(73)
    parent = digest(CLASSIFIER)
    new_hash = digest(archive)
    recognizer = Recognizer(CLASSIFIER)
    labels, config, model = recognizer.labels, recognizer.config.copy(), recognizer.model
    if config.get("alignment") != "dominant-hand-first-v1":
        raise ValueError("This updater expects the public model's hand alignment.")
    updates = config.get("updates", [])
    # Retain the training history, but replay each source only once.
    latest = {item["data_sha256"]: item for item in updates}
    prior = latest.get(new_hash)
    if prior and (not include_reserved or prior.get("all_usable")):
        print("These examples have already been used by the installed model.")
        return
    parts = read_splits(folder)
    webcam = list(iter_samples())
    team_labels = config.get("evaluation_labels", [])
    training_signers = set(config.get("train_signers", []))
    parts["train"].extend(s for s in webcam if s.signer in training_signers and s.label in team_labels)
    parts["val"].extend(s for s in webcam if s.signer == config.get("validation_signer")
                        and s.label in (*team_labels, OTHER))
    rows = [s for s in parts["train"] if s.label in labels and has_hand(s.features)]
    old_x = np.stack([dominant_hand_first(s.features) for s in rows])
    old_y = np.array([labels.index(s.label) for s in rows])
    digit_rows = np.flatnonzero([s.label.isdigit() for s in rows])
    cache = folder / "additional-data"
    cache.mkdir(exist_ok=True)
    additions = [load_examples(cache / (key + ".npz"), labels, include_reserved=item.get("all_usable", False))
                 for key, item in latest.items() if key != new_hash]
    additions.append(load_examples(archive, labels, include_reserved=include_reserved))
    vx, vt, visible = evaluation_inputs(parts["val"], labels)
    def cutoffs(probs, threshold):
        guarded = config.get("guarded_labels", ())
        limits = np.array([max(threshold, config["guard_threshold"]) if k in guarded else threshold
                           for k in labels])
        return limits[probs.argmax(1)]

    def evaluate(probs, truth, seen, threshold):
        return metrics(probs, truth, seen, cutoffs(probs, threshold), labels)

    base = evaluate(probabilities(model, vx), vt, visible, recognizer.threshold)
    # Store baseline predictions before changing any weights. Test sets are scored
    # after model and threshold selection, and never influence gradient updates.
    test_sets = {"public_videos": parts["test"]}
    development = training_signers | set(config.get("development_signers", [])) | {config.get("validation_signer")}
    local = [s for s in webcam if s.label in labels and s.signer not in development]
    if local:
        test_sets["saved_webcam"] = local
    evaluations = {k: evaluation_inputs(v, labels) for k, v in test_sets.items()}
    before = {k: probabilities(model, x) for k, (x, _, _) in evaluations.items()}
    photo_x = np.concatenate([a.val_x for a in additions])
    photo_y = np.concatenate([a.val_y for a in additions])
    use_photo_validation = bool(len(photo_y)) and not include_reserved

    def photo_correct(probs, threshold):
        return int(((probs.argmax(axis=1) == photo_y) & (probs.max(axis=1) >= cutoffs(probs, threshold))).sum())

    def selection_score(groups, correct):
        if use_photo_validation:
            return .75 * objective(groups) + .25 * correct / len(photo_y)
        return objective(groups)

    original_weights = model.get_weights()
    photo_before = photo_correct(probabilities(model, photo_x), recognizer.threshold) if use_photo_validation else None
    base_score = selection_score(base, photo_before)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.00006), loss="sparse_categorical_crossentropy")
    best_score, best = -1., None
    for epoch in range(epochs):
        x, y = training_batch(old_x, old_y, digit_rows, additions, rng)
        model.fit(x, y, batch_size=96, epochs=1, verbose=0)
        fitted = model.get_weights()
        # A smaller step toward the new domain can retain motion and rejection
        # performance. Choose the step size and threshold on validation data.
        for step in (.05, .15, .35, .65, 1.):
            model.set_weights([a + step * (b - a) for a, b in zip(original_weights, fitted)])
            probs = probabilities(model, vx)
            photos = probabilities(model, photo_x) if use_photo_validation else None
            thresholds = np.unique(np.append(probs.max(axis=1), recognizer.threshold))
            if include_reserved:
                thresholds = sorted(thresholds, key=lambda t: abs(t - recognizer.threshold))
            for t in thresholds:
                score = evaluate(probs, vt, visible, t)
                if any(score[k]["correct"] < base[k]["correct"] - 1 for k in base):
                    continue
                correct = photo_correct(photos, t) if use_photo_validation else None
                value = selection_score(score, correct)
                if value > best_score:
                    best_score = value
                    best = (model.get_weights(), float(t), epoch + 1, step, score, correct)
        model.set_weights(fitted)
        print(f"Epoch {epoch+1}/{epochs}, best validation score {best_score:.4f}", flush=True)
    if best is None or best_score < base_score or (best_score == base_score and not include_reserved):
        raise ValueError("Validation did not match the existing model. The installed model is unchanged.")
    weights, threshold, epoch, step, val_score, photo_after = best
    model.set_weights(weights)
    count = len(additions[-1].y)
    record = dict(source=source, data_sha256=new_hash, parent_sha256=parent, examples=count,
                  all_usable=include_reserved, new_examples=count - (prior["examples"] if prior else 0))
    config.update(threshold=threshold, updates=[*updates, record], sources=list(dict.fromkeys([*config["sources"], source])))
    tmp = CLASSIFIER.with_name(uuid4().hex + ".keras")
    report = {"update": record, "original_examples": additions[-1].original_count, "epoch": epoch,
              "step": step, "additional_validation": {"before": photo_before, "after": photo_after,
                                                      "total": len(photo_y) if use_photo_validation else 0},
              "threshold": threshold, "validation": {"before": base, "after": val_score}, "tests": {}}
    try:
        save_bundle(model, config, tmp, CLASSIFIER)
        final = Recognizer(tmp)
        for key, (x, truth, seen) in evaluations.items():
            p = probabilities(final.model, x)
            np.testing.assert_allclose(p, probabilities(model, x), rtol=1e-6, atol=1e-7)
            report["tests"][key] = {"before": evaluate(before[key], truth, seen, recognizer.threshold),
                                    "after": evaluate(p, truth, seen, threshold)}
        if digest(CLASSIFIER) != parent:
            raise RuntimeError("The installed model changed during training. Please retry.")
        cached = cache / (new_hash + ".npz")
        if archive.resolve() != cached.resolve():
            shutil.copyfile(archive, cached)
        report["model_sha256"] = digest(tmp)
        report_path = folder / ("update-" + report["model_sha256"][:12] + ".json")
        report_path.write_text(json.dumps(report, indent=2))
        os.replace(tmp, CLASSIFIER)
        print(json.dumps(report, indent=2))
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="NPZ with features, labels and schema")
    parser.add_argument("--source", required=True)
    parser.add_argument("--replay-folder", type=Path, default=ROOT / "results" / "public-training")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--include-reserved", action="store_true",
                        help="Fit every usable example in this archive, selecting the update on separate video validation data.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Choose at least one epoch.")
    update(args.archive, args.source, args.replay_folder, args.epochs, include_reserved=args.include_reserved)
