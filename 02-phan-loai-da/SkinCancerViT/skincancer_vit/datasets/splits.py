import hashlib
from pathlib import Path

import pandas as pd


def load_splits(directory):
    splits = {
        name: pd.read_csv(Path(directory) / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    labels = sorted(splits["train"].dx.unique().tolist())
    seen_images, seen_lesions = set(), set()
    for name, frame in splits.items():
        required = ["image_id", "lesion_id", "dx", "image_path"]
        if frame[required].isna().any().any() or frame.image_id.duplicated().any():
            raise ValueError(f"Missing values or duplicate images in {name}")
        if frame.groupby("lesion_id").dx.nunique().max() != 1:
            raise ValueError(f"Conflicting lesion labels in {name}")
        if seen_images.intersection(frame.image_id) or seen_lesions.intersection(
            frame.lesion_id
        ):
            raise ValueError(f"Image/lesion leakage in {name}")
        if set(frame.dx) != set(labels):
            raise ValueError(f"All classes must be present in {name}")
        if not frame.image_path.map(lambda p: Path(p).is_file()).all():
            raise ValueError(f"Missing image files in {name}")
        seen_images.update(frame.image_id)
        seen_lesions.update(frame.lesion_id)
    return splits, labels


def split_fingerprint(splits):
    digest = hashlib.sha256()
    for name, frame in splits.items():
        digest.update(name.encode())
        digest.update(
            frame[["image_id", "lesion_id", "dx"]].to_csv(index=False).encode()
        )
    return digest.hexdigest()
