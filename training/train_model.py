"""Train on development signers; tune rejection on a separate validation signer."""
import argparse
import json
import os
from uuid import uuid4
from zipfile import ZipFile

import numpy as np

from features import SCHEMA, SHAPE, has_hand
from project import CLASSIFIER, LABELS, OTHER
from recognition import METADATA
from training.dataset import load_samples

DEFAULT_EPOCHS = 65


def require_labels(samples, labels, name):
    missing = sorted(set(labels) - {s.label for s in samples})
    if missing:
        raise ValueError(f"{name} missing recordings for: {', '.join(missing)}")


def calibrate(labels, validation, probabilities):
    """Weight each supported label and unrelated-motion rejection fairly."""
    actual = np.array([s.label for s in validation])
    guesses = np.array(labels)[probabilities.argmax(axis=1)]
    scores = probabilities.max(axis=1)
    visible = np.array([has_hand(s.features) for s in validation])
    best = (-1.0, 0.5)
    # Each distinct observed score changes which validation clips pass.
    for threshold in np.unique(np.append(scores[visible], 1.0)):
        accepted = visible & (scores >= threshold)
        recalls = [np.mean((accepted & (guesses == label))[actual == label]) for label in labels]
        rejection = np.mean(~accepted[actual == OTHER])
        best = max(best, ((np.mean(recalls) + rejection) / 2, float(threshold)))
    return best[1]


def train(samples, labels, validation_id, test_id, epochs=DEFAULT_EPOCHS, path=CLASSIFIER):
    if validation_id == test_id or not validation_id or not test_id:
        raise ValueError("Choose different IDs for the validation and final test signers.")
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("Choose at least two distinct target signs.")
    training = [s for s in samples if s.signer not in (validation_id, test_id) and s.label in labels]
    validation = [s for s in samples if s.signer == validation_id and s.label in (*labels, OTHER)]
    require_labels(training, labels, "Training set")
    require_labels(validation, (*labels, OTHER), "Validation set")
    from tensorflow import keras

    keras.utils.set_random_seed(42)
    def arrays(rows):
        return np.stack([s.features for s in rows]), np.array([labels.index(s.label) for s in rows])

    x, y = arrays(training)
    val_x, val_y = arrays([s for s in validation if s.label != OTHER])
    model = keras.Sequential([
        keras.Input(shape=SHAPE),
        keras.layers.Conv1D(48, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(32, 3, padding="same", activation="relu"),
        keras.layers.Flatten(), keras.layers.Dropout(0.25),
        keras.layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x, y, validation_data=(val_x, val_y), epochs=epochs, batch_size=16,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                       restore_best_weights=True)], verbose=2)
    probs = model.predict(np.stack([s.features for s in validation]), verbose=0)
    config = dict(schema=SCHEMA, labels=list(labels), threshold=calibrate(labels, validation, probs),
                  train_signers=sorted({s.signer for s in training}), validation_signer=validation_id,
                  test_signer=test_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uuid4().hex + ".keras")
    try:
        model.save(temp)
        with ZipFile(temp, "a") as bundle:
            bundle.writestr(METADATA, json.dumps(config))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {len(labels)} labels to {path}. Validation threshold {config['threshold']:.2f}.")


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
