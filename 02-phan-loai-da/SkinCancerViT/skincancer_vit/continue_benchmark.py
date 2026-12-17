"""Continue incomplete runs from their best weights to lineage epoch 30."""

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from skincancer_vit.benchmark import (
    ImageDataset, autocast_dtype, calculate_metrics, load_splits, predict,
    save_json, split_fingerprint, train_epoch,
)
from skincancer_vit.benchmark_models import build_model, image_transform
from skincancer_vit.evaluation import export_figures, export_metrics_csv
from skincancer_vit.training_state import restore_training_state, save_training_state


MODELS = ("mobilenetv4_conv_small", "efficientnet_b0", "convnextv2_tiny", "vit_b_16")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_weights(path, model, metadata):
    temporary = path.with_suffix(".tmp")
    torch.save({**metadata, "state_dict": model.state_dict()}, temporary)
    temporary.replace(path)


def continue_model(name, source, output, splits, labels, config, resume):
    folder = output / name / "seed_42"
    if (folder / "metrics.json").exists():
        return read_json(folder / "metrics.json")
    folder.mkdir(parents=True, exist_ok=True)
    source_folder = source / name / "seed_42"
    source_metrics = read_json(source_folder / "metrics.json")
    if source_metrics["completed_epochs"] >= 30:
        raise ValueError(f"{name} already finished 30 epochs")
    source_path = source_folder / "best.pt"
    with source_path.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    if checkpoint["model"] != name or checkpoint["labels"] != labels:
        raise ValueError("Source model or label order mismatch")
    if checkpoint["protocol"] != source_metrics["protocol"]:
        raise ValueError("Source checkpoint protocol mismatch")
    start_epoch = int(checkpoint["epoch"])
    metadata = {
        "model": name, "seed": 42, "labels": labels, "target_epoch": 30,
        "source_checkpoint": str(source_path), "source_checkpoint_sha256": source_hash,
        "source_best_epoch": start_epoch,
        "previous_completed_epochs": source_metrics["completed_epochs"],
        "split_fingerprint": split_fingerprint(splits),
        "weights": checkpoint["weights"],
        "continuation_mode": "warm_start_best_weights_optimizer_reset",
        "learning_rate_policy": "Original 30-epoch cosine tail from source checkpoint epoch; fresh AdamW moments",
    }
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    model = build_model(name, len(labels), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    generators = {split: torch.Generator().manual_seed(42) for split in splits}
    loaders = {
        split: DataLoader(ImageDataset(frame, labels, image_transform(name, train=split == "train")),
                          batch_size=config["batch_size"], shuffle=split == "train",
                          num_workers=0, generator=generators[split])
        for split, frame in splits.items()
    }
    counts = splits["train"].dx.value_counts().reindex(labels).to_numpy()
    weights = torch.tensor(len(splits["train"]) / (len(labels) * counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: 0.5 * (1 + math.cos(math.pi * (start_epoch + epoch) / 30))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=autocast_dtype(device) == torch.float16, init_scale=1024)
    history, elapsed_before = [], 0.0
    next_epoch = start_epoch + 1
    last_path = folder / "last.pt"
    if last_path.exists():
        if not resume:
            raise FileExistsError("Use --resume-existing to restore the full last.pt checkpoint")
        full = torch.load(last_path, map_location="cpu", weights_only=True)
        for key in ("model", "source_checkpoint_sha256", "split_fingerprint", "target_epoch"):
            if full[key] != metadata[key]:
                raise ValueError(f"Resume mismatch: {key}")
        restore_training_state(full, model, optimizer, scheduler, scaler, generators)
        history = full["history"]
        next_epoch = full["epoch"] + 1
        best_f1, best_epoch = full["best_f1"], full["best_epoch"]
        elapsed_before = full["train_seconds"]
        del full
    else:
        # Validate the starting checkpoint; retain it if additional training does not improve validation.
        targets, probabilities = predict(model, loaders["validation"], device)
        initial, _, _ = calculate_metrics(targets, probabilities, labels)
        best_f1, best_epoch = initial["macro_f1"], start_epoch
        save_json(folder / "initial_validation.json", initial)
        save_weights(folder / "best.pt", model, {**metadata, "epoch": start_epoch, "validation_macro_f1": best_f1})
        save_training_state(last_path, model, optimizer, scheduler, scaler, generators,
                            {**metadata, "epoch": start_epoch, "best_f1": best_f1,
                             "best_epoch": best_epoch, "history": [], "train_seconds": 0.0})
    save_json(folder / "run.json", metadata)
    began = time.perf_counter()
    for epoch in range(next_epoch, 31):
        tick = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        loss, steps = train_epoch(model, loaders["train"], optimizer, scaler, device,
                                  config["gradient_accumulation"], weights)
        targets, probabilities = predict(model, loaders["validation"], device)
        metrics, _, _ = calculate_metrics(targets, probabilities, labels)
        history.append({"epoch": epoch, "additional_epoch": epoch - start_epoch,
                        "train_loss": loss, "learning_rate": learning_rate,
                        "optimizer_steps": steps, "epoch_seconds": time.perf_counter() - tick, **metrics})
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = metrics["macro_f1"], epoch
            save_weights(folder / "best.pt", model, {**metadata, "epoch": epoch, "validation_macro_f1": best_f1})
        scheduler.step()
        save_training_state(last_path, model, optimizer, scheduler, scaler, generators,
                            {**metadata, "epoch": epoch, "best_f1": best_f1, "best_epoch": best_epoch,
                             "history": history, "train_seconds": elapsed_before + time.perf_counter() - began})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(f"{name} lineage_epoch={epoch}/30 additional={epoch-start_epoch} loss={loss:.5f} val_macro_f1={metrics['macro_f1']:.5f}", flush=True)
    train_seconds = elapsed_before + time.perf_counter() - began
    # last.pt remains the actual final training state. Test uses validation-selected best.pt.
    del optimizer, scheduler
    selected = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(selected["state_dict"])
    del selected
    targets, probabilities = predict(model, loaders["test"], device)
    metrics, report, matrix = calculate_metrics(targets, probabilities, labels)
    predictions = splits["test"][["image_id", "lesion_id", "dx"]].copy()
    predictions["predicted_dx"] = [labels[i] for i in probabilities.argmax(1)]
    for index, label in enumerate(labels):
        predictions[f"prob_{label}"] = probabilities[:, index]
    predictions.to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("true_dx").to_csv(folder / "confusion_matrix.csv")
    save_json(folder / "classification_report.json", report)
    export_figures(folder, labels, matrix, report, name)
    result = {**metadata, "status": "completed_continuation", "lineage_epoch": 30,
              "additional_epochs": len(history), "best_epoch": best_epoch,
              "validation_macro_f1": best_f1, "train_seconds": train_seconds,
              "test_images": len(targets), **metrics}
    save_json(folder / "metrics.json", result)
    export_metrics_csv(folder, result)
    del model, loaders
    gc.collect()
    torch.cuda.empty_cache()
    return result


def summarize(output):
    rows = [read_json(path) for path in sorted(output.glob("*/seed_42/metrics.json"))]
    if rows:
        pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    lines = ["# Huấn luyện bổ sung từ checkpoint tốt nhất", "",
             "Các lượt này khởi tạo lại optimizer từ best.pt cũ; không phải resume chính xác epoch cuối của đêm trước.",
             "Epoch 30 là mốc trên nhánh trọng số tiếp tục từ checkpoint. Chọn best bằng validation; giữ nguyên test.",
             "last.pt lưu trọng số cuối, optimizer, scheduler, scaler và trạng thái ngẫu nhiên để resume tại ranh giới epoch.", "",
             "| Model | Bắt đầu từ epoch | Epoch bổ sung | Epoch cuối | Best epoch | Accuracy % | Macro-F1 % |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['model']} | {row['source_best_epoch']} | {row['additional_epochs']} | {row['lineage_epoch']} | {row['best_epoch']} | {100*row['accuracy']:.2f} | {100*row['macro_f1']:.2f} |")
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume-existing", action="store_true")
    args = parser.parse_args()
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Continuation must use a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "running.lock"
    # O_EXCL prevents concurrent launches; a crashed lock must be inspected before removal.
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(lock_fd, str(os.getpid()).encode())
    os.close(lock_fd)
    state = {"status": "running", "pid": os.getpid(), "models": {},
             "started_at": datetime.now().astimezone().isoformat()}
    awake = False
    try:
        if (output / "status.json").exists() and not args.resume_existing:
            raise FileExistsError("Existing continuation: use --resume-existing")
        config = read_json(source / "protocol.json")
        splits, labels = load_splits(source / "data")
        if split_fingerprint(splits) != config["split_fingerprint"]:
            raise ValueError("Source splits changed")
        for split, frame in splits.items():
            pd.testing.assert_frame_equal(frame, pd.read_csv(Path('data/2/splits') / f'{split}.csv'))
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(4)
        torch.hub.set_dir(str(Path(".cache/torch").resolve()))
        save_json(output / "protocol.json", {"source_protocol": config, "mode": "warm_start_best_weights_optimizer_reset", "models": list(MODELS)})
        if os.name == "nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        for name in MODELS:
            state["models"][name] = {"status": "running"}
            save_json(output / "status.json", state)
            try:
                result = continue_model(name, source, output, splits, labels, config, args.resume_existing)
                state["models"][name] = {"status": result["status"], "lineage_epoch": result["lineage_epoch"], "additional_epochs": result["additional_epochs"]}
            except Exception as exc:
                state["models"][name] = {"status": "failed", "error": str(exc)}
                save_json(output / name / "failure.json", state["models"][name])
                print(f"FAILED {name}: {exc}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            save_json(output / "status.json", state)
            summarize(output)
        state["status"] = "completed" if all(item["status"] == "completed_continuation" for item in state["models"].values()) else "finished_with_errors"
    except BaseException as exc:
        state.update(status="interrupted", error=str(exc))
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        state["finished_at"] = datetime.now().astimezone().isoformat()
        save_json(output / "status.json", state)
        lock.unlink(missing_ok=True)
        summarize(output)


if __name__ == "__main__":
    main()
