"""Convert the original Kaggle digit photos into the application's hand coordinates."""
import argparse
import re
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np

from features import SCHEMA, frame_features, mirrored_rgb
from project import DIGITS, tracker_bytes


def prepare(archive, output):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=tracker_bytes()),
                                           num_hands=1, running_mode=vision.RunningMode.IMAGE)
    pattern = re.compile(r"(?:^|/)([0-9])/Input Images - Sign \1/[^/]+\.(?:jpeg|jpg|png)$", re.I)
    features, labels = [], []
    with ZipFile(archive) as source, vision.HandLandmarker.create_from_options(options) as tracker:
        for name in sorted(source.namelist()):
            match = pattern.search(name)
            if not match:
                continue
            frame = cv2.imdecode(np.frombuffer(source.read(name), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable image: {name}")
            border = max(1, round(max(frame.shape[:2]) * .12))
            frame = cv2.copyMakeBorder(frame, border, border, border, border, cv2.BORDER_CONSTANT)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=mirrored_rgb(frame))
            features.append(frame_features(tracker.detect(image)))
            labels.append(match[1])
            if len(labels) % 500 == 0:
                print(f"Processed {len(labels)} original photos", flush=True)
    if set(labels) != set(DIGITS):
        raise ValueError("Expected an Input Images folder for each of the ten digits.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(uuid4().hex + ".npz")
    try:
        np.savez_compressed(temp, features=np.stack(features), labels=np.asarray(labels), schema=SCHEMA)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
