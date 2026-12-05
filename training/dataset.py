import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from features import SCHEMA, SHAPE, has_hand
from project import LABELS, OTHER, SAMPLES


@dataclass
class Sample:
    features: np.ndarray
    label: str
    signer: str
    session: str


def save_sample(features, label, signer, session, folder=SAMPLES):
    signer, session = signer.strip().casefold(), session.strip()
    if not signer or not session:
        raise ValueError("Enter a participant ID and session before recording.")
    if label not in (*LABELS, OTHER) or features.shape != SHAPE:
        raise ValueError("Invalid label or feature shape.")
    if label != OTHER and not has_hand(features):
        raise ValueError("No clear hand detected. Please record this sample again.")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (uuid4().hex + ".npz")
    temp = dest.with_suffix(".partial")
    try:
        with temp.open("xb") as stream:
            np.savez_compressed(stream, features=features, label=label, signer=signer,
                                session=session, schema=SCHEMA)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def load_samples(folder=SAMPLES):
    samples = []
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            features = data["features"]
            label = str(data["label"])
            if (int(data["schema"]) != SCHEMA or features.shape != SHAPE
                    or not np.isfinite(features).all() or label not in (*LABELS, OTHER)):
                raise ValueError(f"Incompatible sample: {path}")
            samples.append(Sample(features, label, str(data["signer"]), str(data["session"])))
    if not samples:
        raise ValueError(f"No recordings found in {folder}. Open collection mode first.")
    return samples
