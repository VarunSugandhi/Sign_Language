import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from features import SCHEMA, SHAPE, has_hand
from project import LABELS, OTHER, SAMPLES


@dataclass
class Sample:
    features: np.ndarray
    label: str
    signer: str
    session: str


def validate_sample(features, label, signer, session):
    signer, session = signer.strip().casefold(), session.strip()
    if not signer or not session:
        raise ValueError("Enter a participant ID and session before recording.")
    if label not in (*LABELS, OTHER) or features.shape != SHAPE:
        raise ValueError("Invalid label or feature shape.")
    if features.dtype.kind not in "fiu" or not np.isfinite(features).all():
        raise ValueError("Invalid hand coordinates. Please record this sample again.")
    if label != OTHER and not has_hand(features):
        raise ValueError("No clear hand detected. Please record this sample again.")
    return Sample(features, label, signer, session)


def save_sample(features, label, signer, session, folder=SAMPLES):
    sample = validate_sample(features, label, signer, session)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (uuid4().hex + ".npz")
    temp = dest.with_suffix(".partial")
    try:
        with temp.open("xb") as stream:
            np.savez_compressed(stream, features=features, label=label, signer=sample.signer,
                                session=sample.session, schema=SCHEMA)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def iter_samples(folder=SAMPLES):
    for path in sorted(Path(folder).glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["schema"].item() != SCHEMA:
                    raise ValueError("incompatible feature version")
                sample = validate_sample(data["features"], data["label"].item(),
                                         data["signer"].item(), data["session"].item())
        except (OSError, BadZipFile, EOFError, KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError(f"Cannot read recording {path.name}: {error}") from error
        yield sample


def load_samples(folder=SAMPLES):
    samples = list(iter_samples(folder))
    if not samples:
        raise ValueError(f"No recordings found in {folder}. Open collection mode first.")
    return samples
