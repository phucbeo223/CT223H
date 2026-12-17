import time

import torch
from torch import nn


class TrainingDeadline(Exception):
    """Stop updates cooperatively and evaluate the best available checkpoint."""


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


def train_epoch(
    model, loader, optimizer, scaler, device, accumulation, class_weights, deadline=None
):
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
