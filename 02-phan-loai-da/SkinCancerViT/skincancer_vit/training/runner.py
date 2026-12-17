import gc
import random
import time

import numpy as np
import pandas as pd
import torch

from skincancer_vit.datasets.images import build_loaders
from skincancer_vit.models.classifier import freeze_backbone, unfreeze_all
from skincancer_vit.models.factory import build_model
from skincancer_vit.models.registry import LARGE_MODELS, weight_name
from skincancer_vit.reporting.exports import export_metrics_csv
from skincancer_vit.reporting.files import save_json
from skincancer_vit.reporting.metrics import calculate_metrics, predict
from skincancer_vit.reporting.predictions import evaluate_best
from skincancer_vit.training.checkpoints import (
    restore_training_state,
    save_training_state,
)
from skincancer_vit.training.epoch import (
    TrainingDeadline,
    train_epoch,
    update_early_stopping,
)
from skincancer_vit.training.freezing import (
    freeze_parameter_prefix,
    frozen_parameter_digest,
)
from skincancer_vit.training.optimizer import setup_optimizer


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
        print(
            f"[{name}] Frozen {freeze_plan['frozen_parameters']:,} / "
            f"{freeze_plan['backbone_parameters']:,} parameters "
            f"({freeze_plan['actual_frozen_ratio']:.4%}) for every epoch.",
            flush=True,
        )
    generators, loaders = build_loaders(name, seed, args, splits, labels)
    weights, optimizer, scheduler, scaler = setup_optimizer(
        model, name, args, splits, labels, device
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
        restore_training_state(
            checkpoint, model, optimizer, scheduler, scaler, generators
        )
        history = checkpoint["history"]
        best_f1, best_epoch = checkpoint["best_f1"], checkpoint["best_epoch"]
        early_stop_reference = checkpoint.get("early_stop_reference", -1.0)
        stale_epochs = checkpoint.get("stale_epochs", 0)
        start_epoch = checkpoint["epoch"] + 1
        elapsed_before = checkpoint["train_seconds"]
        if len(history) != start_epoch - 1 or not (directory / "best.pt").is_file():
            raise ValueError("Incomplete or inconsistent epoch checkpoint")
        del checkpoint

    if freeze_ratio and frozen_parameter_digest(model) != frozen_digest:
        raise ValueError("Resumed checkpoint changed the frozen pretrained parameters")

    should_freeze_initially = freeze_backbone_flag or (freeze_epochs >= start_epoch)
    if should_freeze_initially:
        freeze_backbone(model, name)
        trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_cnt = sum(p.numel() for p in model.parameters())
        mode_str = (
            "entire training"
            if freeze_backbone_flag
            else f"first {freeze_epochs} epochs"
        )
        print(
            f"[{name}] Backbone frozen for {mode_str}. Trainable parameters: {trainable_cnt:,} / {total_cnt:,}",
            flush=True,
        )

    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        if (
            not freeze_backbone_flag
            and freeze_epochs > 0
            and epoch == freeze_epochs + 1
        ):
            unfreeze_all(model)
            trainable_cnt = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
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
                model,
                loaders["train"],
                optimizer,
                scaler,
                device,
                args.gradient_accumulation,
                weights,
                deadline=deadline,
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
                metrics["macro_f1"],
                early_stop_reference,
                stale_epochs,
                early_stop_min_delta,
            )
        history.append(
            {
                "epoch": epoch,
                "partial_epoch": partial_epoch,
                "epoch_seconds": time.perf_counter() - epoch_started,
                "train_loss": loss,
                "validation_loss": validation_loss,
                "backbone_frozen": bool(
                    freeze_backbone_flag or (epoch <= freeze_epochs)
                ),
                **(
                    {"frozen_parameter_ratio": freeze_plan["actual_frozen_ratio"]}
                    if freeze_plan
                    else {}
                ),
                "early_stop_stale_epochs": stale_epochs,
                "optimizer_steps": optimizer_steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "classifier_lr": optimizer.param_groups[1]["lr"],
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
                last_path,
                model,
                optimizer,
                scheduler,
                scaler,
                generators,
                {
                    "model": name,
                    "seed": seed,
                    "labels": labels,
                    "protocol": protocol,
                    "requested_epochs": args.epochs,
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "best_epoch": best_epoch,
                    "history": history,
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
        save_json(
            directory / "freeze_verification.json",
            {
                **freeze_plan,
                "final_frozen_sha256": final_digest,
                "frozen_parameters_unchanged": final_digest == frozen_digest,
            },
        )
        if final_digest != frozen_digest:
            raise RuntimeError("Frozen parameters changed during training")
    # Free optimizer state before loading the best weights on a small GPU.
    del optimizer, scheduler
    metrics, test_images = evaluate_best(
        model, loaders["test"], device, labels, splits["test"], directory, name
    )
    completed_epochs = sum(not row["partial_epoch"] for row in history)
    result = {
        "model": name,
        "seed": seed,
        "status": (
            "smoke_only"
            if args.smoke
            else "early_stopped"
            if stopped_early
            else "completed"
            if completed_epochs == args.epochs
            else "time_limited"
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
        "test_images": test_images,
        "weights": weight_name(name, not args.no_pretrained),
        **(
            {
                "freeze_ratio": freeze_plan["actual_frozen_ratio"],
                "frozen_parameters": freeze_plan["frozen_parameters"],
                "trainable_parameters": freeze_plan["trainable_parameters"],
            }
            if freeze_plan
            else {}
        ),
        **metrics,
    }
    save_json(directory / "metrics.json", result)
    export_metrics_csv(directory, result)
    del model, loaders
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
