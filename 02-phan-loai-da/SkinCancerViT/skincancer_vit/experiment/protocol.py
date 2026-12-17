import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch

from skincancer_vit.datasets.splits import split_fingerprint
from skincancer_vit.reporting.files import save_json
from skincancer_vit.training.epoch import autocast_dtype


def write_protocol(args, device, splits, labels, output):
    versions = {}
    for package in (
        "torch",
        "torchvision",
        "ultralytics",
        "timm",
        "numpy",
        "pandas",
        "scikit-learn",
        "pillow",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    config = {
        "schema_version": 5,
        "time_budgeted": args.train_until is not None,
        "split_fingerprint": split_fingerprint(splits),
        "labels": labels,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "classifier_lr": args.learning_rate,
        "backbone_lr": args.learning_rate / 10,
        "weight_decay": args.weight_decay,
        "pretrained": not args.no_pretrained,
        "smoke": args.smoke,
        "device": str(device),
        "precision": str(autocast_dtype(device))
        if device.type == "cuda"
        else "torch.float32",
        "versions": versions,
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "input": "RGB 224x224; train horizontal/vertical flip, rotation +/-15 degrees, zoom 1-1.1, brightness/contrast +/-10%; ImageNet normalization except YOLO [0,1]",
        "optimizer": "AdamW; cosine decay; inverse-frequency weighted CE; clip norm 1; CUDA AMP",
        "checkpoint_selection": "highest validation macro F1; earliest epoch wins ties",
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
    }
    if args.save_last:
        config["full_state_checkpoints"] = "last.pt after every completed epoch"
    if args.early_stop_patience:
        config["early_stopping"] = {
            "monitor": "validation_macro_f1",
            "patience": args.early_stop_patience,
            "min_delta": args.early_stop_min_delta,
            "min_epochs": args.early_stop_min_epochs,
        }
    if args.freeze_epochs > 0 or args.freeze_backbone or args.auto_freeze_large:
        config["freeze_settings"] = {
            "freeze_epochs": args.freeze_epochs,
            "freeze_backbone": args.freeze_backbone,
            "auto_freeze_large": args.auto_freeze_large,
        }
    if args.freeze_ratio:
        config["freeze_settings"] = {
            "frozen_parameter_ratio": args.freeze_ratio,
            "method": "exact backbone prefix with masked boundary; classifier trainable; all epochs",
            "batchnorm_buffers": "original training updates retained",
        }
    if any(name.startswith("legacy_") or name == "yolov8n_cls" for name in args.models):
        config["paper_adaptation"] = {
            "manifest": "experiments/legacy_papers30/sources.json",
            "manifest_sha256": hashlib.sha256(
                (
                    Path(__file__).resolve().parents[2]
                    / "experiments/legacy_papers30/sources.json"
                ).read_bytes()
            ).hexdigest(),
            "scope": "Individual paper models adapted to local HAM10000; not full paper reproduction",
            "legacy_resnet50_input": "RGB 224x224 scaled to [-1,1], as in source notebook",
            "legacy_efficientnet_b0_input": "RGB 224x224, ImageNet mean/std",
            "yolov8n_cls_input": "RGB 224x224 scaled to [0,1]",
            "keras": importlib.metadata.version("keras"),
            "efficientnet_pytorch": importlib.metadata.version("efficientnet-pytorch"),
        }
    if "mobilenet_v3_small" in args.models:
        config["older_version_sources"] = {
            "manifest": "experiments/older_versions30/sources.json",
            "manifest_sha256": hashlib.sha256(
                (
                    Path(__file__).resolve().parents[2]
                    / "experiments/older_versions30/sources.json"
                ).read_bytes()
            ).hexdigest(),
            "scope": "MobileNetV3-Small and YOLOv8n-cls predecessors adapted for HAM10000",
        }
    protocol = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config_path = output / "protocol.json"
    if (
        config_path.exists()
        and json.loads(config_path.read_text(encoding="utf-8")) != config
    ):
        raise ValueError(
            "Output contains a different protocol. Choose a new --output-dir."
        )
    save_json(config_path, config)
    snapshot = output / "data"
    snapshot.mkdir(exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(snapshot / f"{name}.csv", index=False)
    return config, protocol
