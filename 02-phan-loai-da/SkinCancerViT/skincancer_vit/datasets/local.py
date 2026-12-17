"""Read local HAM10000 images and split by lesion to prevent data leakage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from skincancer_vit.datasets.preprocessing import create_preprocessing_function


def prepare_local_data(data_dir, output_dir, seed=42, verify_images=False):
    root = Path(data_dir).resolve()
    metadata_files = sorted(root.rglob("HAM10000_metadata.csv"))
    if len(metadata_files) != 1:
        raise ValueError(
            f"Expected one HAM10000_metadata.csv in {root}, found {len(metadata_files)}"
        )
    frame = pd.read_csv(metadata_files[0])
    required = {"image_id", "lesion_id", "dx", "age", "localization"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing metadata columns: {required - set(frame.columns)}")
    if frame[["image_id", "lesion_id", "dx"]].isna().any().any():
        raise ValueError("Missing image IDs, lesion IDs, or labels")
    if frame.image_id.duplicated().any():
        raise ValueError("Duplicate image IDs in metadata")
    paths = {}
    for path in root.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in paths:
                raise ValueError(f"Duplicate image filename: {path.stem}")
            paths[path.stem] = str(path)
    frame["image_path"] = frame.image_id.map(paths)
    if frame.image_path.isna().any():
        raise ValueError(
            f"Missing {frame.image_path.isna().sum()} images referenced by metadata"
        )
    if verify_images:
        from concurrent.futures import ThreadPoolExecutor

        def verify(path):
            with Image.open(path) as image:
                image.load()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(verify, frame.image_path))
        print(f"Verified decoding of all {len(frame)} images.", flush=True)
    if frame.groupby("lesion_id").dx.nunique().max() != 1:
        raise ValueError("A lesion has conflicting diagnosis labels")
    lesions = frame[["lesion_id", "dx"]].drop_duplicates("lesion_id")
    train, held_out = train_test_split(
        lesions, test_size=0.2, stratify=lesions.dx, random_state=seed
    )
    validation, test = train_test_split(
        held_out, test_size=0.5, stratify=held_out.dx, random_state=seed
    )
    splits = {
        name: frame[frame.lesion_id.isin(groups.lesion_id)].reset_index(drop=True)
        for name, groups in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        )
    }
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        assert set(splits[left].lesion_id).isdisjoint(splits[right].lesion_id)
    train_frame = splits["train"]
    labels = sorted(train_frame.dx.unique().tolist())
    for name, split in splits.items():
        if set(split.dx) != set(labels):
            raise ValueError(f"Split {name} does not contain all diagnosis classes")
    locations = sorted(train_frame.localization.fillna("unknown").unique().tolist())
    ages = train_frame.age.dropna().to_numpy(dtype=float)
    if not len(ages) or not np.isfinite(ages).all():
        raise ValueError("Training ages must contain finite numeric values")
    preprocessing = {
        "label2id": {label: i for i, label in enumerate(labels)},
        "id2label": {i: label for i, label in enumerate(labels)},
        "num_dx_labels": len(labels),
        "localization_to_id": {name: i for i, name in enumerate(locations)},
        "num_localization_features": len(locations),
        "total_tabular_features_dim": len(locations) + 1,
        "age_mean": float(ages.mean()),
        "age_std": float(ages.std()),
        "age_min": float(ages.min()),
        "age_max": float(ages.max()),
    }
    report = {
        "metadata": str(metadata_files[0]),
        "seed": seed,
        "split_unit": "lesion_id",
        "lesion_overlap": 0,
        "images": len(frame),
        "lesions": len(lesions),
        "missing_age": int(frame.age.isna().sum()),
        "verified_image_decoding": verify_images,
        "splits": {
            name: {
                "images": len(split),
                "lesions": int(split.lesion_id.nunique()),
                "classes": {k: int(v) for k, v in split.dx.value_counts().items()},
            }
            for name, split in splits.items()
        },
        "preprocessing": preprocessing,
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_csv(destination / f"{name}.csv", index=False)
    (destination / "data_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps({"images": len(frame), "splits": report["splits"]}, indent=2),
        flush=True,
    )
    return splits, preprocessing


class LocalSkinDataset(Dataset):
    """Decode and resize each image on demand instead of caching tensors to disk."""

    def __init__(self, frame, processor, config):
        self.records = frame.to_dict("records")

        def normalize_age(age):
            age = config["age_mean"] if pd.isna(age) else float(age)
            span = config["age_max"] - config["age_min"]
            return (age - config["age_min"]) / span if span > 0 else 0.0

        self.preprocess = create_preprocessing_function(
            processor,
            config["label2id"],
            config["localization_to_id"],
            config["num_localization_features"],
            normalize_age,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = dict(self.records[index])
        with Image.open(record["image_path"]) as image:
            record["image"] = image.convert("RGB")
        return self.preprocess(record)
