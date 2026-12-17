"""Train and compare fourteen image classifiers on fixed lesion-separated HAM10000 splits."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from skincancer_vit.benchmark_models import (
    DEFAULT_MODELS,
    LARGE_MODELS,
    MODEL_NAMES,
    build_model,
    freeze_backbone,
    get_classifier_parameters,
    image_transform,
    unfreeze_all,
    weight_name,
)
from skincancer_vit.local_data import prepare_local_data
from skincancer_vit.training_state import restore_training_state, save_training_state
from skincancer_vit.evaluation import (
    REPORT_METRICS,
    add_diagnostic_metrics,
    export_figures,
    export_metrics_csv,
)


class TrainingDeadline(Exception):
    """Stop updates cooperatively and evaluate the best available checkpoint."""


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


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


class ImageDataset(Dataset):
    def __init__(self, frame, labels, transform):
        self.paths = frame.image_path.tolist()
        self.targets = [labels.index(label) for label in frame.dx]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, self.targets[index]


def calculate_metrics(targets, probabilities, labels):
    predicted = probabilities.argmax(1)
    ids = list(range(len(labels)))
    metrics = {
        "accuracy": float(accuracy_score(targets, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predicted)),
        "macro_precision": float(
            precision_score(
                targets, predicted, labels=ids, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                targets, predicted, labels=ids, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(targets, predicted, labels=ids, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                targets, predicted, labels=ids, average="weighted", zero_division=0
            )
        ),
        "macro_auc_ovr": None,
    }
    # An absent class makes its one-vs-rest AUC undefined.
    if set(targets) == set(ids):
        metrics["macro_auc_ovr"] = float(
            np.mean(
                [
                    roc_auc_score(np.asarray(targets) == i, probabilities[:, i])
                    for i in ids
                ]
            )
        )
    report = classification_report(
        targets,
        predicted,
        labels=ids,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predicted, labels=ids)
    add_diagnostic_metrics(targets, probabilities, labels, metrics, report, matrix)
    return metrics, report, matrix


@torch.inference_mode()
def predict(model, loader, device, return_loss=False):
    model.eval()
    targets, probabilities = [], []
    loss_sum = 0.0
    for images, labels in loader:
        logits = model(images.to(device))
        if return_loss:
            loss_sum += nn.functional.cross_entropy(
                logits.float(), labels.to(device), reduction="sum"
            ).item()
        probabilities.append(logits.float().softmax(1).cpu().numpy())
        targets.extend(labels.tolist())
    result = np.asarray(targets), np.concatenate(probabilities)
    return (*result, loss_sum / len(targets)) if return_loss else result


def update_early_stopping(score, reference, stale_epochs, min_delta):
    """Count epochs without a meaningful validation Macro-F1 improvement."""
    if score > reference + min_delta:
        return score, 0
    return reference, stale_epochs + 1


def autocast_dtype(device):
    return (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )


def train_epoch(model, loader, optimizer, scaler, device, accumulation, class_weights, deadline=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    optimizer_steps = 0
    for step, (images, targets) in enumerate(loader):
        if deadline is not None and time.time() >= deadline:
            optimizer.zero_grad(set_to_none=True)
            raise TrainingDeadline("Training time budget exhausted")
        images, targets = images.to(device), targets.to(device)
        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
            dtype=autocast_dtype(device),
        ):
            # Normalize by images in the accumulation group, including the last partial group.
            loss = nn.functional.cross_entropy(
                model(images), targets, weight=class_weights, reduction="sum"
            )
        group_start = (step // accumulation) * accumulation * loader.batch_size
        group_size = min(
            accumulation * loader.batch_size, len(loader.dataset) - group_start
        )
        # Normalize before scaling, so accumulation does not amplify FP16 overflow.
        scaler.scale(loss / group_size).backward()
        total_loss += loss.item()
        if (step + 1) % accumulation == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
    if optimizer_steps == 0:
        raise FloatingPointError(
            "No optimizer updates completed; gradients overflowed. Retry on CPU or inspect the training data."
        )
    return total_loss / len(loader.dataset), optimizer_steps


def freeze_parameter_prefix(model, name, ratio):
    head = {id(p) for p in get_classifier_parameters(model, name)}
    assert head
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.parameters() if id(p) not in head)
    left = frozen = round(backbone * ratio)
    names = []
    boundary = None
    for key, p in model.named_parameters():
        if id(p) in head or not left:
            continue
        if left >= p.numel():
            names.append(key)
            left -= p.numel()
            p.requires_grad_(False)
        else:
            count = left
            boundary = dict(name=key, frozen_prefix=count)
            p.register_hook(lambda g: masked_gradient(g,count))
            model._boundary_info = (key, count)
            left = 0
    assert left == 0
    return dict(requested_frozen_ratio=ratio, total_parameters=total,
                backbone_parameters=backbone, frozen_parameters=frozen,
                trainable_parameters=total-frozen,actual_frozen_ratio=frozen/backbone,
                fraction_of_total=frozen/total, frozen_names=names, boundary=boundary,
                method='backbone parameter prefix, excluding classifier; BatchNorm buffers update')

def masked_gradient(g, count):
    result = g.contiguous().clone()
    result.view(-1)[:count].zero_()
    return result

def protect_boundary(model, optimizer):
    if not hasattr(model, '_boundary_info'):
        return
    key,count = model._boundary_info
    param = dict(model.named_parameters())[key]
    assert param.is_contiguous()
    prefix = param.detach().view(-1)[:count]
    initial = prefix.clone()
    # AdamW weight decay also updates entries with zero gradients.
    def restore(opt, args, kwargs):
        prefix.copy_(initial)
    optimizer.register_step_post_hook(restore)

def frozen_parameter_digest(model):
    digest = hashlib.sha256()
    boundary, count = getattr(model, '_boundary_info', (None,0))
    for key,p in model.named_parameters():
        if not p.requires_grad or key == boundary:
            flat = p.detach().reshape(-1)
            if key == boundary:
                flat = flat[:count]
            digest.update(key.encode())
            digest.update(flat.cpu().numpy().tobytes())
    return digest.hexdigest()

def run_model(name, seed, args, splits, labels, device, directory, protocol):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(name, len(labels), pretrained=not args.no_pretrained).to(device)
    freeze_ratio = getattr(args, "freeze_ratio", 0.0)
    freeze_plan = None
    if freeze_ratio:
        freeze_plan = freeze_parameter_prefix(model, name, freeze_ratio)
        frozen_digest = frozen_parameter_digest(model)
        freeze_plan["initial_frozen_sha256"] = frozen_digest
        save_json(directory / "freeze_plan.json", freeze_plan)
        print(f"[{name}] Frozen {freeze_plan['frozen_parameters']:,} / "
              f"{freeze_plan['backbone_parameters']:,} parameters "
              f"({freeze_plan['actual_frozen_ratio']:.4%}) for every epoch.", flush=True)
    generators = {
        split: torch.Generator().manual_seed(seed) for split in splits
    }
    loaders = {
        split: DataLoader(
            ImageDataset(frame, labels, image_transform(name, train=split == "train")),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=0,
            generator=generators[split],
        )
        for split, frame in splits.items()
    }
    counts = splits["train"].dx.value_counts().reindex(labels).to_numpy()
    weights = torch.tensor(
        len(splits["train"]) / (len(labels) * counts),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    protect_boundary(model, optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and autocast_dtype(device) == torch.float16,
        init_scale=1024,
    )
    best_f1, best_epoch = -1.0, 0
    early_stop_reference, stale_epochs = -1.0, 0
    stopped_early = False
    history = []
    start_epoch, elapsed_before = 1, 0.0

    freeze_epochs = getattr(args, "freeze_epochs", 0)
    freeze_backbone_flag = getattr(args, "freeze_backbone", False)
    early_stop_patience = getattr(args, "early_stop_patience", 0)
    early_stop_min_delta = getattr(args, "early_stop_min_delta", 0.002)
    early_stop_min_epochs = getattr(args, "early_stop_min_epochs", 10)

    if getattr(args, "auto_freeze_large", False) and name in LARGE_MODELS:
        if freeze_epochs == 0 and not freeze_backbone_flag:
            freeze_epochs = 5
        if early_stop_patience == 0:
            early_stop_patience = 7

    last_path = directory / "last.pt"
    if args.resume_existing and last_path.is_file():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("protocol") != protocol
            or checkpoint.get("model") != name
            or checkpoint.get("seed") != seed
            or checkpoint.get("labels") != labels
            or checkpoint.get("requested_epochs") != args.epochs
        ):
            raise ValueError("Full checkpoint does not match the requested run")
        restore_training_state(checkpoint, model, optimizer, scheduler, scaler, generators)
        history = checkpoint["history"]
        best_f1, best_epoch = checkpoint["best_f1"], checkpoint["best_epoch"]
        early_stop_reference = checkpoint.get("early_stop_reference", -1.0)
        stale_epochs = checkpoint.get("stale_epochs", 0)
        start_epoch = checkpoint["epoch"] + 1
        elapsed_before = checkpoint["train_seconds"]
        if (
            len(history) != start_epoch - 1
            or not (directory / "best.pt").is_file()
        ):
            raise ValueError("Incomplete or inconsistent epoch checkpoint")
        del checkpoint

    if freeze_ratio and frozen_parameter_digest(model) != frozen_digest:
        raise ValueError("Resumed checkpoint changed the frozen pretrained parameters")

    should_freeze_initially = freeze_backbone_flag or (freeze_epochs >= start_epoch)
    if should_freeze_initially:
        freeze_backbone(model, name)
        trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_cnt = sum(p.numel() for p in model.parameters())
        mode_str = "entire training" if freeze_backbone_flag else f"first {freeze_epochs} epochs"
        print(
            f"[{name}] Backbone frozen for {mode_str}. Trainable parameters: {trainable_cnt:,} / {total_cnt:,}",
            flush=True,
        )

    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        if not freeze_backbone_flag and freeze_epochs > 0 and epoch == freeze_epochs + 1:
            unfreeze_all(model)
            trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_cnt = sum(p.numel() for p in model.parameters())
            print(
                f"[{name}] Epoch {epoch}: Unfreezing backbone for fine-tuning. Trainable parameters: {trainable_cnt:,} / {total_cnt:,}",
                flush=True,
            )
        deadline = getattr(args, "train_until", None)
        if history and deadline is not None:
            estimated_epoch = max(row["epoch_seconds"] for row in history)
            if time.time() + estimated_epoch >= deadline:
                break
        epoch_started = time.perf_counter()
        partial_epoch = False
        try:
            loss, optimizer_steps = train_epoch(
                model, loaders["train"], optimizer, scaler, device,
                args.gradient_accumulation, weights, deadline=deadline,
            )
        except TrainingDeadline:
            # If no full epoch fits, retain a clearly labeled partial-epoch result.
            if history:
                break
            loss, optimizer_steps, partial_epoch = None, None, True
        targets, probabilities, validation_loss = predict(
            model, loaders["validation"], device, return_loss=True
        )
        metrics, _, _ = calculate_metrics(targets, probabilities, labels)
        if early_stop_patience and not partial_epoch:
            early_stop_reference, stale_epochs = update_early_stopping(
                metrics["macro_f1"], early_stop_reference, stale_epochs,
                early_stop_min_delta,
            )
        history.append(
            {
                "epoch": epoch,
                "partial_epoch": partial_epoch,
                "epoch_seconds": time.perf_counter() - epoch_started,
                "train_loss": loss,
                "validation_loss": validation_loss,
                "backbone_frozen": bool(freeze_backbone_flag or (epoch <= freeze_epochs)),
                **({"frozen_parameter_ratio": freeze_plan["actual_frozen_ratio"]} if freeze_plan else {}),
                "early_stop_stale_epochs": stale_epochs,
                "optimizer_steps": optimizer_steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **metrics,
            }
        )
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(
            f"{name} seed={seed} epoch={epoch}/{args.epochs} loss={loss} val_macro_f1={metrics['macro_f1']:.4f}",
            flush=True,
        )
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = metrics["macro_f1"], epoch
            temporary_checkpoint = directory / "best.tmp"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model": name,
                    "labels": labels,
                    "epoch": epoch,
                    "seed": seed,
                    "protocol": protocol,
                    "weights": weight_name(name, not args.no_pretrained),
                },
                temporary_checkpoint,
            )
            temporary_checkpoint.replace(directory / "best.pt")
        scheduler.step()
        if args.save_last and not partial_epoch:
            save_training_state(
                last_path, model, optimizer, scheduler, scaler, generators,
                {
                    "model": name, "seed": seed, "labels": labels,
                    "protocol": protocol, "requested_epochs": args.epochs,
                    "epoch": epoch, "best_f1": best_f1,
                    "best_epoch": best_epoch, "history": history,
                    "early_stop_reference": early_stop_reference,
                    "stale_epochs": stale_epochs,
                    "train_seconds": elapsed_before + time.perf_counter() - started,
                },
            )
        if (
            early_stop_patience
            and not partial_epoch
            and epoch >= early_stop_min_epochs
            and stale_epochs >= early_stop_patience
        ):
            stopped_early = True
            print(
                f"Early stopping: validation Macro-F1 did not improve by "
                f"{early_stop_min_delta} for {stale_epochs} epochs; "
                f"best checkpoint is epoch {best_epoch}.",
                flush=True,
            )
            break
        if partial_epoch:
            break
    train_seconds = elapsed_before + time.perf_counter() - started
    if freeze_ratio:
        final_digest = frozen_parameter_digest(model)
        save_json(directory / "freeze_verification.json", {
            **freeze_plan, "final_frozen_sha256": final_digest,
            "frozen_parameters_unchanged": final_digest == frozen_digest,
        })
        if final_digest != frozen_digest:
            raise RuntimeError("Frozen parameters changed during training")
    # Free optimizer state before loading the best weights on a small GPU.
    del optimizer, scheduler
    checkpoint = torch.load(
        directory / "best.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    targets, probabilities = predict(model, loaders["test"], device)
    metrics, report, matrix = calculate_metrics(targets, probabilities, labels)
    predictions = splits["test"][["image_id", "lesion_id", "dx"]].copy()
    predictions["predicted_dx"] = [labels[i] for i in probabilities.argmax(1)]
    for i, label in enumerate(labels):
        predictions[f"prob_{label}"] = probabilities[:, i]
    predictions.to_csv(directory / "predictions.csv", index=False)
    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("true_dx").to_csv(
        directory / "confusion_matrix.csv"
    )
    save_json(directory / "classification_report.json", report)
    export_figures(directory, labels, matrix, report, name)
    completed_epochs = sum(not row["partial_epoch"] for row in history)
    result = {
        "model": name,
        "seed": seed,
        "status": (
            "smoke_only" if args.smoke else
            "early_stopped" if stopped_early else
            "completed" if completed_epochs == args.epochs else "time_limited"
        ),
        "requested_epochs": args.epochs,
        "completed_epochs": completed_epochs,
        "train_until": getattr(args, "train_until", None),
        "protocol": protocol,
        "best_epoch": best_epoch,
        "validation_macro_f1": best_f1,
        "early_stopped": stopped_early,
        "early_stop_stale_epochs": stale_epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": train_seconds,
        "test_images": len(targets),
        "weights": weight_name(name, not args.no_pretrained),
        **({"freeze_ratio": freeze_plan["actual_frozen_ratio"],
            "frozen_parameters": freeze_plan["frozen_parameters"],
            "trainable_parameters": freeze_plan["trainable_parameters"]} if freeze_plan else {}),
        **metrics,
    }
    save_json(directory / "metrics.json", result)
    export_metrics_csv(directory, result)
    del model, loaders
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def summarize(output):
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(output).glob("*/seed_*/metrics.json"))
    ]
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(output) / "comparison.csv", index=False)
    # Keep training status beside the scores so smoke/partial runs remain visible.
    identifiers = ["model", "seed", "status", "requested_epochs", "completed_epochs"]
    presentation = frame.reindex(columns=identifiers + list(REPORT_METRICS)).copy()
    for key in REPORT_METRICS:
        presentation[key] = pd.to_numeric(presentation[key], errors="coerce") * 100
    presentation.rename(
        columns={key: f"{label} (%)" for key, label in REPORT_METRICS.items()}
    ).to_csv(Path(output) / "comparison_metrics.csv", index=False)
    columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_auc_ovr",
        "weighted_f1",
        "macro_specificity",
        "macro_pr_auc",
        "macro_average_precision",
        "train_seconds",
    ]
    summary = frame.groupby(["protocol", "status", "model"])[columns].agg(
        ["mean", "std", "count"]
    )
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(Path(output) / "comparison_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_NAMES, default=list(DEFAULT_MODELS)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-dir", default="results/ham10000/data")
    parser.add_argument("--output-dir", default="experiments/benchmark30")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop after this many epochs without a meaningful validation Macro-F1 gain; 0 disables")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.002)
    parser.add_argument("--early-stop-min-epochs", type=int, default=10)
    parser.add_argument("--freeze-epochs", type=int, default=0,
                        help="Number of initial epochs to freeze backbone (only train classifier head); 0 disables")
    parser.add_argument("--freeze-ratio", type=float, default=0.0,
                        help="Freeze the nearest shallow fraction of total parameters throughout training")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze backbone for the entire training run (linear probing only)")
    parser.add_argument("--auto-freeze-large", action="store_true",
                        help="Automatically apply 5-epoch backbone freeze and early stopping for large models (vit_b_16, efficientnet_v2_l, swin_t)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--save-last", action="store_true",
                        help="Save a full resumable last.pt after each completed epoch")
    parser.add_argument("--resume-existing", action="store_true",
                        help="Resume an interrupted run from its full last.pt")
    parser.add_argument("--train-until", type=float, default=None,
                        help="Unix timestamp to stop training updates and export the best checkpoint")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Offline, 1 epoch, 2 train / 1 validation / 1 test images per class",
    )
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.gradient_accumulation) < 1
        or args.learning_rate <= 0
        or args.weight_decay < 0
        or args.early_stop_patience < 0
        or args.early_stop_min_delta < 0
        or args.early_stop_min_epochs < 1
        or args.freeze_epochs < 0
        or not 0 <= args.freeze_ratio < 1
    ):
        parser.error("Invalid training hyperparameters")
    if args.freeze_ratio and (args.freeze_epochs or args.freeze_backbone or args.auto_freeze_large):
        parser.error("--freeze-ratio cannot be combined with other freeze modes")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be in [0, 2**32)")
    if args.resume_existing and not args.save_last:
        parser.error("--resume-existing requires --save-last")
    if args.smoke:
        args.epochs, args.no_pretrained = 1, True
        if args.output_dir == "experiments/benchmark30":
            args.output_dir = "results/benchmark30_smoke"
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(Path(".cache/torch").resolve()))
    torch.set_num_threads(4)
    source = Path(args.split_dir)
    files = [source / f"{name}.csv" for name in ("train", "validation", "test")]
    if not any(path.exists() for path in files):
        prepare_local_data(args.data_dir, source, seed=42)
    if not all(path.exists() for path in files):
        raise ValueError(
            "Incomplete split directory; use a new --split-dir or restore all three CSVs"
        )
    splits, labels = load_splits(source)
    if args.smoke:
        splits = {
            name: frame.groupby("dx", group_keys=False)
            .sample(n=2 if name == "train" else 1, random_state=42)
            .reset_index(drop=True)
            for name, frame in splits.items()
        }
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu")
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
        "learning_rate": args.learning_rate,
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
        "input": "RGB 224x224; train horizontal/vertical flip; ImageNet normalization except YOLO [0,1]",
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
                (Path(__file__).resolve().parents[1] / "experiments/legacy_papers30/sources.json").read_bytes()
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
                (Path(__file__).resolve().parents[1] / "experiments/older_versions30/sources.json").read_bytes()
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
    print(
        f"Device: {device}. Splits: {config['split_sizes']}. Labels: {labels}",
        flush=True,
    )
    if args.prepare_only:
        return
    for name in dict.fromkeys(args.models):
        for seed in dict.fromkeys(args.seeds):
            directory = output / name / f"seed_{seed}"
            if directory.exists():
                if args.skip_completed and (directory / "metrics.json").is_file():
                    print(f"Skipping completed run: {directory}", flush=True)
                    continue
                if not (args.resume_existing and (directory / "last.pt").is_file()):
                    raise FileExistsError(
                        f"Run already exists: {directory}. Use --skip-completed for completed runs or a new --output-dir."
                    )
            else:
                directory.mkdir(parents=True)
                save_json(
                    directory / "run.json",
                    {"model": name, "seed": seed, "protocol": protocol},
                )
            try:
                run_model(name, seed, args, splits, labels, device, directory, protocol)
            except Exception as exc:
                save_json(
                    directory / "failure.json",
                    {"error": str(exc), "type": type(exc).__name__},
                )
                raise
            finally:
                summarize(output)
    summarize(output)
    print(f"Comparison saved: {output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
