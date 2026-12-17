#!/usr/bin/env python3
"""
================================================================================
End-to-End Image Classification Benchmark: 70% Trainable / 30% Frozen Parameters
================================================================================
Architectures Evaluated:
  1. ConvNeXt V2-Tiny (timm: convnextv2_tiny / convnextv2_tiny.fcmae_ft_in1k)
  2. EfficientNet-B0 (timm: efficientnet_b0)
  3. MobileNetV4-Conv-Small (timm: mobilenetv4_conv_small.e2400_r224_in1k)
  4. Vision Transformer ViT-B/16 (timm: vit_base_patch16_224)
  5. ResNet-50 (timm: resnet50)
  6. MobileNetV3-Small (timm: mobilenetv3_small_100)
  7. YOLOv8n-cls (Ultralytics: yolov8n-cls.pt)
  8. YOLO26n-cls (Ultralytics: yolo26n-cls.pt)
  Supplementary (explicit selection only): YOLO11n-cls

Strategy:
  - Partition each architecture: ~30% shallow/earliest parameters FROZEN,
    ~70% deeper feature extraction parameters + classification head TRAINABLE.
  - Max epochs = 30, Early Stopping (patience = 5, min_delta = 0.001) on validation.
  - Save best checkpoint (best_model.pth / best.pt).
  - Compute 10 publication-grade metrics on the test set at the best epoch:
      1. Best Epoch
      2. Accuracy
      3. Precision (Macro)
      4. Recall (Macro)
      5. Specificity (Macro, One-vs-Rest)
      6. F1-weighted
      7. Macro-F1
      8. ROC-AUC (Macro, One-vs-Rest)
      9. PR-AUC (Macro, One-vs-Rest)
     10. AP (Average Precision, Macro)
  - Progressive Export: benchmark_results_70train_30frozen.csv & benchmark_results_frozen.csv
================================================================================
"""

import argparse
import copy
import gc
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Scikit-learn metrics
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

# Model libraries
try:
    import timm
except ImportError:
    timm = None
    print("[WARNING] 'timm' library not found. Please install via: pip install timm")

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
    print("[WARNING] 'ultralytics' library not found. Please install via: pip install ultralytics")

# ==============================================================================
# Logging Configuration
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Benchmark")


# ==============================================================================
# 1. Reproducibility & Hardware Management
# ==============================================================================
def set_seed(seed: int = 42) -> None:
    """Fix random seeds across all libraries for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    logger.info(f"Fixed random seed to: {seed}")


def cleanup_memory() -> None:
    """Release unreferenced tensors and empty CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ==============================================================================
# 2. Dataset & DataLoader Construction (ImageFolder)
# ==============================================================================
def get_data_transforms(
    img_size: int = 224,
    is_yolo: bool = False,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Build standard training and evaluation transforms.
    timm models use standard ImageNet mean and std.
    YOLO models operate directly on [0, 1] normalized pixel tensors.
    """
    if is_yolo:
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
        ])
        eval_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    else:
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        eval_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ])

    return train_transform, eval_transform


def build_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 2,
    img_size: int = 224,
    is_yolo: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], int]:
    """
    Build train, val, and test DataLoaders from torchvision ImageFolder directories.
    Handles 'validation' or 'val' directory naming conventions automatically.
    """
    base_path = Path(data_dir).resolve()
    train_dir = base_path / "train"

    val_dir = None
    for candidate in ["val", "validation", "valid"]:
        if (base_path / candidate).is_dir():
            val_dir = base_path / candidate
            break

    test_dir = base_path / "test"
    if not test_dir.is_dir():
        test_dir = val_dir

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found at: {train_dir}")
    if val_dir is None:
        raise FileNotFoundError(f"Validation directory not found under: {base_path}")

    train_tf, eval_tf = get_data_transforms(img_size=img_size, is_yolo=is_yolo)

    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(val_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    class_names = train_ds.classes
    num_classes = len(class_names)

    pin_memory = torch.cuda.is_available()
    persistent_workers = (num_workers > 0)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    logger.info(
        f"DataLoaders prepared ({'YOLO [0,1]' if is_yolo else 'ImageNet Norm'}): "
        f"Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}, "
        f"Classes={num_classes} ({class_names})"
    )

    return train_loader, val_loader, test_loader, class_names, num_classes


# ==============================================================================
# 3. Model Architecture Registry & 70% Trainable / 30% Frozen Partitioning
# ==============================================================================
MODELS_REGISTRY = [
    {
        "id": "convnextv2_tiny",
        "name": "ConvNeXt V2-Tiny",
        "type": "timm",
        "model_key": "convnextv2_tiny.fcmae_ft_in1k",
    },
    {
        "id": "efficientnet_b0",
        "name": "EfficientNet-B0",
        "type": "timm",
        "model_key": "efficientnet_b0",
    },
    {
        "id": "mobilenetv4_conv_small",
        "name": "MobileNetV4-Conv-Small",
        "type": "timm",
        "model_key": "mobilenetv4_conv_small.e2400_r224_in1k",
    },
    {
        "id": "vit_base_patch16_224",
        "name": "ViT-B/16",
        "type": "timm",
        "model_key": "vit_base_patch16_224",
    },
    {
        "id": "resnet50",
        "name": "ResNet-50",
        "type": "timm",
        "model_key": "resnet50",
    },
    {
        "id": "mobilenetv3_small_100",
        "name": "MobileNetV3-Small",
        "type": "timm",
        "model_key": "mobilenetv3_small_100",
    },
    {
        "id": "yolov8n_cls",
        "name": "YOLOv8n-cls",
        "type": "ultralytics",
        "model_key": "yolov8n-cls.pt",
        # 434,176 / 1,447,255 = 30.000% on the actual seven-class model.
        "freeze_layers": ["1.conv", "2.cv1.conv", "2.cv2.conv", "3.conv",
                          "4.cv1.conv", "4.cv2.conv", "4.m.0.cv1.conv",
                          "4.m.0.cv2.conv", "4.m.1.cv1.conv", "5.conv", "7.conv"],
    },
    {
        "id": "yolo26n_cls",
        "name": "YOLO26n-cls",
        "type": "ultralytics",
        "model_key": ".cache/ultralytics/yolo26n-cls.pt",
        # 462,016 / 1,540,071 = 30.000% on the actual seven-class model.
        # Whole parameter-owning modules selected without freezing the classifier.
        "freeze_layers": ["0.conv", "1.conv", "1.bn", "2.cv1.conv", "2.cv1.bn",
                          "2.m.0.cv1.conv", "2.m.0.cv1.bn", "4.cv2.conv", "5.conv", "7.conv"],
    },
    {
        "id": "yolo11n_cls",
        "name": "YOLO11n-cls",
        "type": "ultralytics",
        "model_key": "yolo11n-cls.pt",
        "supplementary": True,
        # Historical supplementary configuration: 54.553% on the seven-class model.
        "freeze_layers": [0, 1, 2, 3, 4, 5, 6, 7, "8.cv1", "8.cv2", "8.m.0.cv1", "8.m.0.cv2", "8.m.0.cv3", "8.m.0.m.0.cv1"],
    },
]


def build_timm_model(
    model_key: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_ratio: float = 0.30,
) -> Tuple[nn.Module, dict]:
    """
    Instantiate a timm model, re-initialize its classifier head to num_classes,
    and freeze approximately `freeze_ratio` (~30%) of parameters starting from the
    shallowest layers (input side), keeping the remaining ~70% deeper layers
    and the classifier head trainable.
    """
    if timm is None:
        raise RuntimeError("timm package is required to build timm models.")

    model = timm.create_model(
        model_key,
        pretrained=pretrained,
        num_classes=num_classes,
    )

    params = list(model.named_parameters())
    total_params = sum(p.numel() for _, p in params)
    target_freeze = freeze_ratio * total_params

    # Find the parameter cut-off index that gets closest to target_freeze
    cum = 0
    best_idx = -1
    best_diff = float("inf")
    for idx, (p_name, param) in enumerate(params):
        cum += param.numel()
        diff = abs(cum - target_freeze)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx

    # Apply freeze up to best_idx
    for idx, (p_name, param) in enumerate(params):
        if idx <= best_idx:
            param.requires_grad = False
        else:
            param.requires_grad = True

    # Identify classification head parameters
    classifier = getattr(model, "get_classifier", lambda: None)()
    head_param_ids = set()
    if isinstance(classifier, nn.Module):
        head_param_ids = {id(p) for p in classifier.parameters()}
    elif isinstance(classifier, (list, tuple)):
        for layer in classifier:
            head_param_ids.update(id(p) for p in layer.parameters())
    else:
        for module in reversed(list(model.modules())):
            if isinstance(module, nn.Linear):
                head_param_ids = {id(p) for p in module.parameters()}
                break

    # Unconditionally ensure head is trainable
    for p in model.parameters():
        if id(p) in head_param_ids:
            p.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_pct = (trainable_params / total_params * 100.0) if total_params > 0 else 0.0
    frozen_pct = (frozen_params / total_params * 100.0) if total_params > 0 else 0.0

    logger.info(
        f"[{model_key}] Partitioned: "
        f"Frozen: {frozen_params:,} ({frozen_pct:.2f}%) | "
        f"Trainable: {trainable_params:,} ({trainable_pct:.2f}%) | "
        f"Total: {total_params:,}"
    )

    split_info = {
        "total_params": total_params,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "frozen_pct": frozen_pct,
        "trainable_pct": trainable_pct,
        "head_param_ids": head_param_ids,
    }
    return model, split_info


# ==============================================================================
# 4. Early Stopping Controller
# ==============================================================================
class EarlyStopping:
    """
    Monitors a metric and halts training when improvement stalls.
    Saves the best model state dictionary to disk.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.001,
        mode: str = "min",
        checkpoint_path: str = "best_model.pth",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.checkpoint_path = Path(checkpoint_path)
        self.counter = 0
        self.best_epoch = 1
        self.early_stop = False
        self.best_score = float("inf") if mode == "min" else -float("inf")

    def __call__(self, current_score: float, model: nn.Module, epoch: int) -> bool:
        improved = False
        if self.mode == "min":
            if current_score < (self.best_score - self.min_delta):
                self.best_score = current_score
                self.best_epoch = epoch
                self.counter = 0
                self._save_checkpoint(model)
                improved = True
            else:
                self.counter += 1
        else:  # mode == 'max'
            if current_score > (self.best_score + self.min_delta):
                self.best_score = current_score
                self.best_epoch = epoch
                self.counter = 0
                self._save_checkpoint(model)
                improved = True
            else:
                self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True

        return improved

    def _save_checkpoint(self, model: nn.Module) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), self.checkpoint_path)


# ==============================================================================
# 5. Publication-Grade Evaluation Metrics Calculation (10 Metrics)
# ==============================================================================
def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    best_epoch: int,
) -> Dict[str, float]:
    """
    Computes exactly the 10 requested metrics:
      1. Best Epoch
      2. Accuracy
      3. Precision (Macro)
      4. Recall (Macro / Sensitivity)
      5. Specificity (Macro, One-vs-Rest from Confusion Matrix)
      6. F1-weighted
      7. Macro-F1
      8. ROC-AUC (Macro, One-vs-Rest)
      9. PR-AUC (Macro, Precision-Recall Curve OVR)
     10. AP (Average Precision, Macro)
    """
    y_pred = np.argmax(y_prob, axis=1)

    # 1. Best Epoch
    best_ep = int(best_epoch)

    # 2. Accuracy
    acc = float(accuracy_score(y_true, y_pred))

    # 3. Precision (Macro)
    prec_macro = float(
        precision_score(y_true, y_pred, average="macro", zero_division=0)
    )

    # 4. Recall (Macro)
    rec_macro = float(
        recall_score(y_true, y_pred, average="macro", zero_division=0)
    )

    # 5. Specificity (Macro, One-vs-Rest Confusion Matrix)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specificities = []
    for k in range(num_classes):
        tp = cm[k, k]
        fn = cm[k, :].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = cm.sum() - tp - fn - fp
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        specificities.append(spec)
    macro_specificity = float(np.mean(specificities))

    # 6. F1-weighted
    f1_weighted = float(
        f1_score(y_true, y_pred, average="weighted", zero_division=0)
    )

    # 7. Macro-F1
    macro_f1 = float(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )

    # Multi-class binarization for OVR curves
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
    if num_classes == 2 and y_true_bin.shape[1] == 1:
        y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

    # 8. ROC-AUC (Macro, One-vs-Rest)
    roc_aucs = []
    for k in range(num_classes):
        target_k = y_true_bin[:, k]
        if len(np.unique(target_k)) > 1:
            roc_aucs.append(roc_auc_score(target_k, y_prob[:, k]))
    macro_roc_auc = float(np.mean(roc_aucs)) if roc_aucs else 0.0

    # 9. PR-AUC (Precision-Recall Area Under Curve, OVR Trapezoid)
    pr_aucs = []
    for k in range(num_classes):
        target_k = y_true_bin[:, k]
        if len(np.unique(target_k)) > 1:
            p_curve, r_curve, _ = precision_recall_curve(target_k, y_prob[:, k])
            pr_aucs.append(auc(r_curve, p_curve))
    macro_pr_auc = float(np.mean(pr_aucs)) if pr_aucs else 0.0

    # 10. AP (Average Precision, Macro)
    aps = []
    for k in range(num_classes):
        target_k = y_true_bin[:, k]
        if len(np.unique(target_k)) > 1:
            aps.append(average_precision_score(target_k, y_prob[:, k]))
    macro_ap = float(np.mean(aps)) if aps else 0.0

    return {
        "best_epoch": best_ep,
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "specificity_macro": macro_specificity,
        "f1_weighted": f1_weighted,
        "macro_f1": macro_f1,
        "roc_auc_macro": macro_roc_auc,
        "pr_auc_macro": macro_pr_auc,
        "average_precision_macro": macro_ap,
    }


# ==============================================================================
# 6. Training & Validation Loop for PyTorch / timm Models
# ==============================================================================
def train_one_epoch_timm(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    max_epochs: int,
) -> float:
    """Train single epoch with mixed precision."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d}/{max_epochs:02d} [Train]",
        leave=False,
    )
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast(enabled=torch.cuda.is_available()):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return running_loss / max(1, total_samples)


@torch.inference_mode()
def evaluate_timm_loader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module],
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Inference over a dataloader to return (mean_loss, y_true, y_prob)."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)

        with autocast(enabled=torch.cuda.is_available()):
            logits = model(images)
            if criterion is not None:
                loss = criterion(logits, labels_dev)
                running_loss += loss.item() * images.size(0)

        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.numpy())
        total_samples += images.size(0)

    mean_loss = (running_loss / max(1, total_samples)) if criterion else 0.0
    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return mean_loss, y_true, y_prob


def train_and_eval_timm(
    model_cfg: dict,
    data_dir: str,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 2,
    max_epochs: int = 30,
    patience: int = 5,
    min_delta: float = 0.001,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    freeze_ratio: float = 0.30,
    monitor_metric: str = "val_loss",
) -> Dict[str, float]:
    """Full training pipeline for timm with 70% trainable / 30% frozen parameters."""
    logger.info(f"\n{'='*70}\n[START] Training {model_cfg['name']} (timm: 70% Trainable / 30% Frozen)\n{'='*70}")

    train_loader, val_loader, test_loader, class_names, num_classes = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        img_size=224,
        is_yolo=False,
    )

    model, split_info = build_timm_model(
        model_key=model_cfg["model_key"],
        num_classes=num_classes,
        pretrained=True,
        freeze_ratio=freeze_ratio,
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    head_ids = split_info["head_param_ids"]
    head_trainable = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    backbone_trainable = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_trainable, "lr": lr},
            {"params": head_trainable, "lr": lr * 3.0},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-6
    )
    scaler = GradScaler(enabled=torch.cuda.is_available())

    model_dir = output_dir / model_cfg["id"]
    model_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = model_dir / "best_model.pth"

    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
        mode="min" if monitor_metric == "val_loss" else "max",
        checkpoint_path=str(best_ckpt_path),
    )

    start_time = time.time()
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch_timm(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            max_epochs=max_epochs,
        )

        val_loss, val_true, val_prob = evaluate_timm_loader(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )
        scheduler.step()

        val_pred = np.argmax(val_prob, axis=1)
        val_macro_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
        val_acc = float(accuracy_score(val_true, val_pred))

        monitor_value = val_loss if monitor_metric == "val_loss" else val_macro_f1
        is_best = early_stopping(monitor_value, model, epoch)

        star = " ★ [BEST]" if is_best else ""
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch:02d}/{max_epochs:02d} - "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc*100:.2f}% | "
            f"Val Macro-F1: {val_macro_f1*100:.2f}% | "
            f"LR: {current_lr:.6f}{star}"
        )

        if early_stopping.early_stop:
            logger.info(
                f"Early stopping triggered at Epoch {epoch} "
                f"(Best Epoch was {early_stopping.best_epoch})"
            )
            break

    elapsed = time.time() - start_time
    logger.info(f"Training completed in {elapsed:.1f}s. Loading best weights from {best_ckpt_path}...")

    # Load best checkpoint and evaluate on Test set
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    _, test_true, test_prob = evaluate_timm_loader(
        model=model,
        dataloader=test_loader,
        criterion=None,
        device=device,
    )

    metrics = compute_evaluation_metrics(
        y_true=test_true,
        y_prob=test_prob,
        num_classes=num_classes,
        best_epoch=early_stopping.best_epoch,
    )

    del model, optimizer, train_loader, val_loader, test_loader
    cleanup_memory()
    return metrics


# ==============================================================================
# 7. Training & Evaluation Pipeline for Ultralytics YOLO Models
# ==============================================================================
@torch.inference_mode()
def evaluate_yolo_test(
    yolo_model: "YOLO",
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates Ultralytics classification model on the shared test_loader
    to guarantee consistent ground truth and probability arrays.
    """
    net = yolo_model.model.to(device)
    net.eval()

    all_targets = []
    all_probs = []

    for images, labels in tqdm(test_loader, desc="Evaluating YOLO on Test", leave=False):
        images = images.to(device, non_blocking=True)
        out = net(images)
        if isinstance(out, tuple):
            probs = out[0]
        else:
            probs = torch.softmax(out.float(), dim=1)

        all_probs.append(probs.cpu().numpy())
        all_targets.append(labels.numpy())

    return np.concatenate(all_targets), np.concatenate(all_probs)


def train_and_eval_yolo(
    model_cfg: dict,
    data_dir: str,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 2,
    max_epochs: int = 30,
    patience: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Trains Ultralytics YOLO-cls model using ultralytics API with freeze argument.
    Evaluates on test set and computes the 10 benchmark metrics.
    """
    if YOLO is None:
        raise RuntimeError("ultralytics library is required for YOLO models.")

    logger.info(f"\n{'='*70}\n[START] Training {model_cfg['name']} (Ultralytics: 70% Trainable / 30% Frozen)\n{'='*70}")

    model_dir = output_dir / model_cfg["id"]
    model_dir.mkdir(parents=True, exist_ok=True)

    # Initialize pretrained YOLO classification model
    yolo = YOLO(model_cfg["model_key"])

    # Determine freeze parameter: locks ~30% shallow parameters, leaves ~70% deeper layers & head trainable
    freeze_layers = model_cfg.get("freeze_layers")
    device_str = "0" if device.type == "cuda" else "cpu"

    # Compute & log parameter partition
    # Count the same classification head used during training, not ImageNet's
    # 1,000-class pretrained head (which inflates the denominator).
    from ultralytics.nn.tasks import ClassificationModel

    yolo_model_net = copy.deepcopy(yolo.model)
    num_classes = len([path for path in (Path(data_dir) / "train").iterdir() if path.is_dir()])
    ClassificationModel.reshape_outputs(yolo_model_net, num_classes)
    freeze_names = [f"model.{x}." for x in (freeze_layers if isinstance(freeze_layers, list) else range(freeze_layers))] + [".dfl"]
    frozen_p = sum(v.numel() for k, v in yolo_model_net.named_parameters() if any(x in k for x in freeze_names))
    total_p = sum(v.numel() for k, v in yolo_model_net.named_parameters())
    trainable_p = total_p - frozen_p
    logger.info(
        f"[{model_cfg['name']}] Partitioned: "
        f"Frozen: {frozen_p:,} ({frozen_p/total_p*100:.2f}%) | "
        f"Trainable: {trainable_p:,} ({trainable_p/total_p*100:.2f}%) | "
        f"Total: {total_p:,}"
    )
    del yolo_model_net

    def verify_training_partition(trainer):
        actual_total = sum(p.numel() for p in trainer.model.parameters())
        actual_frozen = sum(p.numel() for p in trainer.model.parameters() if not p.requires_grad)
        if actual_total != total_p or actual_frozen != frozen_p:
            raise RuntimeError(f"YOLO freeze partition differs from plan: {actual_frozen}/{actual_total}")

    yolo.add_callback("on_train_start", verify_training_partition)

    yolo.train(
        data=str(Path(data_dir).resolve()),
        epochs=max_epochs,
        patience=patience,
        freeze=freeze_layers,
        imgsz=224,
        batch=batch_size,
        workers=num_workers,
        seed=seed,
        device=device_str,
        project=str(model_dir / "runs"),
        name="train_run",
        exist_ok=True,
        verbose=True,
    )

    # Locate best checkpoint
    best_ckpt = Path(yolo.trainer.save_dir) / "weights" / "best.pt"
    if not best_ckpt.exists():
        best_ckpt = Path(yolo.trainer.save_dir) / "weights" / "last.pt"

    # Extract best epoch from results.csv if present
    results_csv = Path(yolo.trainer.save_dir) / "results.csv"
    best_epoch = max_epochs
    if results_csv.exists():
        try:
            df_res = pd.read_csv(results_csv)
            df_res.columns = [c.strip() for c in df_res.columns]
            if "metrics/accuracy_top1" in df_res.columns:
                best_epoch = int(df_res.loc[df_res["metrics/accuracy_top1"].idxmax(), "epoch"])
            elif "val/loss" in df_res.columns:
                best_epoch = int(df_res.loc[df_res["val/loss"].idxmin(), "epoch"])
        except Exception as exc:
            logger.warning(f"Could not parse best epoch from results.csv: {exc}")
            best_epoch = getattr(yolo.trainer, "epoch", max_epochs)

    logger.info(f"YOLO best model located at: {best_ckpt} (Best Epoch: {best_epoch})")

    # Load best checkpoint for unified evaluation
    best_yolo = YOLO(str(best_ckpt))
    best_pth = model_dir / "best_model.pth"
    torch.save(best_yolo.model.state_dict(), best_pth)
    logger.info(f"Saved PyTorch state dict to: {best_pth}")

    # Evaluate on the standard test set using [0, 1] transforms
    _, _, test_loader, class_names, num_classes = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        img_size=224,
        is_yolo=True,
    )

    test_true, test_prob = evaluate_yolo_test(
        yolo_model=best_yolo,
        test_loader=test_loader,
        device=device,
    )

    metrics = compute_evaluation_metrics(
        y_true=test_true,
        y_prob=test_prob,
        num_classes=num_classes,
        best_epoch=best_epoch,
    )

    del yolo, best_yolo, test_loader
    cleanup_memory()
    return metrics


# ==============================================================================
# 8. Report Formatter & Exporter
# ==============================================================================
def compile_and_export_reports(
    records: List[dict],
    output_dir: Path,
) -> pd.DataFrame:
    """
    Consolidates benchmark metrics into a DataFrame, exports to CSV,
    and displays a formatted Markdown table to the console.
    """
    # A targeted supplementary run must not erase other completed models.
    primary_names = {model["name"] for model in MODELS_REGISTRY if not model.get("supplementary")}
    allowed_names = primary_names | {record["Model"] for record in records}
    existing_path = output_dir / "benchmark_results_70train_30frozen.csv"
    combined = {}
    if existing_path.exists():
        for record in pd.read_csv(existing_path).to_dict("records"):
            if record["Model"] in allowed_names:
                combined[record["Model"]] = record
    for record in records:
        combined[record["Model"]] = record
    df = pd.DataFrame(combined.values())

    column_order = [
        "Model",
        "Best Epoch",
        "Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "Specificity (Macro)",
        "F1-weighted",
        "Macro-F1",
        "ROC-AUC",
        "PR-AUC",
        "AP",
    ]
    df = df[column_order]

    # 1. Export raw numerical values to CSV in output_dir
    csv_path = output_dir / "benchmark_results_70train_30frozen.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    logger.info(f"\n[REPORT] Benchmark results successfully exported to CSV: {csv_path}")

    # Also export to workspace root
    root_csv_path = Path("benchmark_results_70train_30frozen.csv")
    df.to_csv(root_csv_path, index=False, float_format="%.4f")
    logger.info(f"[REPORT] Benchmark results copy saved to workspace root: {root_csv_path}")

    # Also update benchmark_results_frozen.csv in root and output_dir
    root_frozen_csv = Path("benchmark_results_frozen.csv")
    df.to_csv(root_frozen_csv, index=False, float_format="%.4f")
    df.to_csv(output_dir / "benchmark_results_frozen.csv", index=False, float_format="%.4f")

    # 2. Build Publication-grade Markdown Table with 2 decimal places (%)
    df_markdown = df.copy()
    pct_cols = [
        "Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "Specificity (Macro)",
        "F1-weighted",
        "Macro-F1",
        "ROC-AUC",
        "PR-AUC",
        "AP",
    ]
    for col in pct_cols:
        df_markdown[col] = df_markdown[col].map(lambda x: f"{x * 100:.2f}%")

    def df_to_markdown_str(frame: pd.DataFrame) -> str:
        """Format DataFrame as a Markdown table without requiring tabulate."""
        try:
            return frame.to_markdown(index=False)
        except (ImportError, ModuleNotFoundError):
            headers = [str(c) for c in frame.columns]
            rows = [[str(val) for val in row] for row in frame.itertuples(index=False)]
            col_widths = [len(h) for h in headers]
            for row in rows:
                for i, val in enumerate(row):
                    col_widths[i] = max(col_widths[i], len(val))
            header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
            sep_line = "| " + " | ".join("-" * col_widths[i] for i in range(len(headers))) + " |"
            row_lines = ["| " + " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(row)) + " |" for row in rows]
            return "\n".join([header_line, sep_line] + row_lines)

    markdown_str = df_to_markdown_str(df_markdown)

    # Save Markdown file
    md_path = output_dir / "benchmark_results_70train_30frozen.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Benchmark Results (70% Trainable / 30% Frozen Parameters)\n\n" + markdown_str + "\n")
    logger.info(f"[REPORT] Markdown table saved to: {md_path}")

    # Copy Markdown file to workspace root
    root_md = Path("benchmark_results_70train_30frozen.md")
    with open(root_md, "w", encoding="utf-8") as f:
        f.write("# Benchmark Results (70% Trainable / 30% Frozen Parameters)\n\n" + markdown_str + "\n")

    print("\n" + "=" * 90)
    print("      BENCHMARK RESULTS (70% TRAINABLE / 30% FROZEN PARAMETERS)")
    print("=" * 90)
    print(markdown_str)
    print("=" * 90 + "\n")

    return df


# ==============================================================================
# 9. Main Pipeline Driver
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="End-to-End Image Classification Benchmark (70% Trainable / 30% Frozen)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/2",
        help="Path to dataset root containing train/ and validation/ (and optional test/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results/benchmark_70train_30frozen",
        help="Directory to save checkpoints, logs, and benchmark reports",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for DataLoader (default: 32)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Number of workers for DataLoader (default: 2)",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=30,
        help="Maximum training epochs per model (default: 30)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience (default: 5)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="Minimum improvement delta for early stopping (default: 0.001)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for trainable backbone parameters (default: 0.0001)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for AdamW optimizer (default: 0.0001)",
    )
    parser.add_argument(
        "--freeze-ratio",
        type=float,
        default=0.30,
        help="Fraction of parameters to freeze from shallowest layers (default: 0.30)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="val_loss",
        choices=["val_loss", "val_macro_f1"],
        help="Metric to monitor for early stopping (default: val_loss)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific model IDs to run (optional, runs all 8 architectures if omitted)",
    )

    args = parser.parse_args()

    # Reproducibility & Environment Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Target Execution Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(output_dir / "benchmark.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(file_handler)

    # Filter models if specified
    selected_models = [model for model in MODELS_REGISTRY if not model.get("supplementary")]
    if args.models:
        selected_models = [m for m in MODELS_REGISTRY if m["id"] in args.models]
        if not selected_models:
            logger.error(f"None of the requested models {args.models} match registry IDs.")
            sys.exit(1)

    logger.info(f"Selected architectures ({len(selected_models)} total):")
    for idx, m in enumerate(selected_models, 1):
        logger.info(f"  {idx}. {m['name']} (Type: {m['type']}, Key: {m['model_key']})")

    results_table = []

    # Sequential execution over the model architectures
    for m_idx, model_cfg in enumerate(selected_models, 1):
        logger.info(f"\n>>> Running Benchmark [{m_idx}/{len(selected_models)}]: {model_cfg['name']}")
        cleanup_memory()

        try:
            if model_cfg["type"] == "timm":
                metrics = train_and_eval_timm(
                    model_cfg=model_cfg,
                    data_dir=args.data_dir,
                    output_dir=output_dir,
                    device=device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    min_delta=args.min_delta,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    freeze_ratio=args.freeze_ratio,
                    monitor_metric=args.monitor,
                )
            elif model_cfg["type"] == "ultralytics":
                metrics = train_and_eval_yolo(
                    model_cfg=model_cfg,
                    data_dir=args.data_dir,
                    output_dir=output_dir,
                    device=device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=args.seed,
                )
            else:
                raise ValueError(f"Unknown model type: {model_cfg['type']}")

            record = {
                "Model": model_cfg["name"],
                "Best Epoch": metrics["best_epoch"],
                "Accuracy": metrics["accuracy"],
                "Precision (Macro)": metrics["precision_macro"],
                "Recall (Macro)": metrics["recall_macro"],
                "Specificity (Macro)": metrics["specificity_macro"],
                "F1-weighted": metrics["f1_weighted"],
                "Macro-F1": metrics["macro_f1"],
                "ROC-AUC": metrics["roc_auc_macro"],
                "PR-AUC": metrics["pr_auc_macro"],
                "AP": metrics["average_precision_macro"],
            }
            results_table.append(record)

            logger.info(
                f"[COMPLETED] {model_cfg['name']} -> "
                f"Best Epoch: {record['Best Epoch']} | "
                f"Acc: {record['Accuracy']*100:.2f}% | "
                f"Macro-F1: {record['Macro-F1']*100:.2f}% | "
                f"ROC-AUC: {record['ROC-AUC']*100:.2f}%"
            )

            # Progressive update of CSV report after each model completes
            compile_and_export_reports(results_table, output_dir)

        except Exception as exc:
            logger.exception(f"[ERROR] Failed during training/eval of {model_cfg['name']}: {exc}")
        finally:
            cleanup_memory()

    # Final summary and reporting
    if results_table:
        compile_and_export_reports(results_table, output_dir)
    else:
        logger.error("No models were successfully benchmarked.")


if __name__ == "__main__":
    main()
