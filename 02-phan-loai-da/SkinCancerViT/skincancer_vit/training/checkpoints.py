"""Atomic epoch-boundary checkpoints including random and loader state."""

import random
from pathlib import Path

import numpy as np
import torch


def save_training_state(
    path, model, optimizer, scheduler, scaler, generators, metadata
):
    numpy_state = np.random.get_state()
    payload = {
        **metadata,
        "checkpoint_kind": "full_epoch_boundary_v1",
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_rng": {
            name: generator.get_state() for name, generator in generators.items()
        },
    }
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_training_state(payload, model, optimizer, scheduler, scaler, generators):
    if payload.get("checkpoint_kind") != "full_epoch_boundary_v1":
        raise ValueError(
            "This checkpoint contains weights only; exact resume is unavailable"
        )
    model.load_state_dict(payload["state_dict"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["python_rng"])
    algorithm, values, position, gaussian, cached = payload["numpy_rng"]
    np.random.set_state(
        (algorithm, np.asarray(values, dtype=np.uint32), position, gaussian, cached)
    )
    torch.set_rng_state(payload["torch_rng"])
    if payload["cuda_rng"]:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    for name, generator in generators.items():
        generator.set_state(payload["loader_rng"][name])
