"""Train on development signers; tune rejection on a separate validation signer."""
import argparse
import hashlib
import os
from uuid import uuid4

import numpy as np

from features import dominant_hand_first, has_hand
from project import CLASSIFIER, LABELS, OTHER, ROOT
from recognition import Recognizer, read_config, save_bundle
from training.dataset import load_samples

DEFAULT_EPOCHS = 65


def require_labels(samples, labels, name):
    missing = sorted(set(labels) - {s.label for s in samples})
    if missing:
        raise ValueError(f"{name} missing recordings for: {', '.join(missing)}")


def calibrate(labels, validation, probabilities, added=()):
    """Weight each supported label and unrelated-motion rejection fairly."""
    actual = np.array([s.label for s in validation])
    guesses = np.array(labels)[probabilities.argmax(axis=1)]
    scores = probabilities.max(axis=1)
    visible = np.array([has_hand(s.features) for s in validation])
    best = (-1.0, 0.5)
    # Each distinct observed score changes which validation clips pass.
    for threshold in np.unique(np.append(scores[visible], 1.0)):
        accepted = visible & (scores >= threshold)
        recalls = {label: np.mean((accepted & (guesses == label))[actual == label]) for label in labels}
        rejection = np.mean(~accepted[actual == OTHER])
        if added:
            existing = [recall for label, recall in recalls.items() if label not in added]
            score = .50 * np.mean(existing) + .30 * np.mean([recalls[label] for label in added]) + .20 * rejection
        else:
            score = (np.mean(list(recalls.values())) + rejection) / 2
        best = max(best, (score, float(threshold)))
    return best[1]


def expand_vocabulary(model, old_labels, labels):
    """Extend the last Dense layer, copying the weights for every existing sign."""
    if len(labels) == len(old_labels):
        return model
    from tensorflow import keras

    previous = model.layers[-1]
    kernel, bias = previous.get_weights()
    head = keras.layers.Dense(len(labels), activation="softmax", name=previous.name)
    expanded = keras.Model(model.input, head(previous.input))
    weights, offsets = head.get_weights()
    weights[:, :len(old_labels)] = kernel
    offsets[:len(old_labels)] = bias
    head.set_weights([weights, offsets])
    return expanded


def fit_recordings(training, validation, targets, *, epochs, path, source, split_info=None,
                   replay_folder=None, progress=None):
    from tensorflow import keras
    from training.train_public_model import augment
    from training.update_model import load_examples

    if epochs < 1 or not targets or not set(targets).issubset(LABELS):
        raise ValueError("Select at least one known sign and a positive epoch count.")
    parent = hashlib.sha256(path.read_bytes()).hexdigest()
    current = Recognizer(path)
    labels = list(dict.fromkeys([*current.labels, *targets]))
    training = [s for s in training if s.label in labels and has_hand(s.features)]
    validation = [s for s in validation if s.label in (*labels, OTHER)]
    require_labels(training, targets, "Training set")
    require_labels([s for s in validation if has_hand(s.features)], targets, "Validation set")
    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)
    model = expand_vocabulary(current.model, current.labels, labels)
    sequences = [(dominant_hand_first(s.features), labels.index(s.label)) for s in training]
    if replay_folder is not None:
        latest = {u["data_sha256"]: u for u in current.config.get("updates", [])}
        for key, update in latest.items():
            archive = replay_folder / "additional-data" / (key + ".npz")
            if archive.is_file():
                data = load_examples(archive, labels, include_reserved=update.get("all_usable", False))
                for target in np.unique(data.y):
                    indices = np.flatnonzero(data.y == target)
                    for index in rng.choice(indices, min(len(indices), 36), replace=False):
                        sequences.append((data.x[index], target))
    x, y = [], []
    for seq, target in sequences:
        for variant in (seq, *(augment(seq, rng) for _ in range(3))):
            x.append(variant)
            y.append(target)
    vx = np.stack([dominant_hand_first(s.features) for s in validation])
    valid = [i for i, s in enumerate(validation) if s.label in labels and has_hand(s.features)]
    validation_data = (vx[valid], np.asarray([labels.index(validation[i].label) for i in valid]))
    # Start from the installed weights. A short head-only phase learns new output
    # columns before making small adjustments to the shared feature extractor.
    x, y = np.stack(x), np.asarray(y)
    represented = set(y)
    missing = [i for i in range(len(current.labels)) if i not in represented]
    head_epochs = epochs if missing else (min(epochs, 12) if len(labels) > len(current.labels) else 0)
    def reporting(offset):
        if progress is None:
            return []
        return [keras.callbacks.LambdaCallback(
            on_epoch_end=lambda i, logs: progress(offset + i + 1, epochs))]

    if head_epochs:
        for layer in model.layers[:-1]:
            layer.trainable = False
        head = model.layers[-1]
        original_kernel, original_bias = head.get_weights()
        model.compile(optimizer=keras.optimizers.Adam(.0002 if missing else .002), loss="sparse_categorical_crossentropy")
        model.fit(x, y, epochs=head_epochs, batch_size=48, verbose=0, callbacks=reporting(0))
        if missing:
            kernel, bias = head.get_weights()
            kernel[:, missing], bias[missing] = original_kernel[:, missing], original_bias[missing]
            head.set_weights([kernel, bias])
    for layer in model.layers:
        layer.trainable = True
    if epochs > head_epochs:
        model.compile(optimizer=keras.optimizers.Adam(.00015), loss="sparse_categorical_crossentropy")
        model.fit(x, y, epochs=epochs-head_epochs, batch_size=48, verbose=0, validation_data=validation_data,
                  callbacks=reporting(head_epochs) + [keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True)])
    threshold = current.threshold
    if set(labels + [OTHER]).issubset(s.label for s in validation):
        threshold = calibrate(labels, validation, model(vx, training=False).numpy(), labels[len(current.labels):])
    config = dict(current.config, labels=labels, threshold=threshold)
    config["sources"] = list(dict.fromkeys([*config.get("sources", []), source]))
    config["recording_updates"] = [*config.get("recording_updates", []),
                                   dict(source=source, parent_sha256=parent, targets=list(targets),
                                        recordings=len(training))]
    if split_info:
        config.update(split_info)
    temp = path.with_name(uuid4().hex + ".keras")
    try:
        save_bundle(model, config, temp, path)
        saved = Recognizer(temp)
        np.testing.assert_allclose(saved.model(vx[:4], training=False), model(vx[:4], training=False),
                                   atol=1e-6, rtol=1e-5)
        if hashlib.sha256(path.read_bytes()).hexdigest() != parent:
            raise ValueError("Another training run updated the classifier. Retry using its latest weights.")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Updated {path.name}. It now recognizes {len(labels)} signs.")
    return labels


def train(samples, labels, validation_id, test_id, epochs=DEFAULT_EPOCHS, path=CLASSIFIER,
          replay_folder=ROOT / "results" / "public-training", progress=None):
    from training.train_public_model import read_splits

    if validation_id == test_id or not validation_id or not test_id:
        raise ValueError("Choose different IDs for the validation and final test signers.")
    previous_config = read_config(path)
    development = set(previous_config.get("development_signers", []))
    development.update(previous_config.get("train_signers", []))
    if previous_config.get("validation_signer"):
        development.add(previous_config["validation_signer"])
    if test_id in development:
        raise ValueError("Choose a final tester whose recordings have never been used to train or validate this model.")
    training = [s for s in samples if s.signer not in (validation_id, test_id) and s.label in labels]
    validation = [s for s in samples if s.signer == validation_id and s.label in (*labels, OTHER)]
    require_labels(training, labels, "Training set")
    require_labels(validation, (*labels, OTHER), "Validation set")
    signers = {s.signer for s in training}
    info = dict(train_signers=sorted(signers), validation_signer=validation_id, test_signer=test_id,
                development_signers=sorted(development | signers | {validation_id}), evaluation_labels=list(labels))
    if replay_folder is not None and (replay_folder / "manifest.json").is_file():
        previous = read_splits(replay_folder)
        training.extend(previous["train"])
        validation.extend(previous["val"])
    return fit_recordings(training, validation, labels, epochs=epochs, path=path,
                          source="Team recordings", split_info=info, replay_folder=replay_folder, progress=progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-signer", required=True)
    parser.add_argument("--test-signer", required=True)
    parser.add_argument("--labels", nargs="+", choices=LABELS, default=LABELS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epoch count must be positive.")
    try:
        train(load_samples(), tuple(args.labels), args.validation_signer.strip().casefold(),
              args.test_signer.strip().casefold(), args.epochs)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
