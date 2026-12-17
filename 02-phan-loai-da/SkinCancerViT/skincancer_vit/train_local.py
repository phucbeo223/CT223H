"""Train SkinCancerViT on local HAM10000 data, including on a 6 GB GPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from transformers import (
    AutoImageProcessor,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from skincancer_vit.data import CustomDataCollator
from skincancer_vit.local_data import LocalSkinDataset, prepare_local_data
from skincancer_vit.model import SkinCancerViTModel, SkinCancerViTModelConfig


class UnfreezeVisionCallback(TrainerCallback):
    def __init__(self, unfreeze_epoch, model):
        self.unfreeze_epoch = unfreeze_epoch
        self.model = model
        self.unfrozen = False

    def on_epoch_begin(self, args, state, control, **kwargs):
        if not self.unfrozen and state.epoch is not None and state.epoch >= self.unfreeze_epoch:
            for param in self.model.vision_model.parameters():
                param.requires_grad = True
            self.unfrozen = True
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.model.parameters())
            print(
                f"\n[SkinCancerViT] Epoch {state.epoch:.1f}: Unfreezing Vision Transformer backbone. "
                f"Trainable parameters: {trainable:,} / {total:,}",
                flush=True,
            )


def compute_metrics(prediction):
    logits, labels = prediction
    predicted = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results/ham10000")
    parser.add_argument(
        "--model-checkpoint", default="google/vit-base-patch16-224-in21k"
    )
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--freeze-vision", action="store_true",
                        help="Freeze Vision Transformer backbone for the entire training run")
    parser.add_argument("--freeze-vision-epochs", type=float, default=0,
                        help="Number of initial epochs to freeze Vision Transformer backbone (0 disables)")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop training after this many evaluations without macro_f1 gain (0 disables)")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.002,
                        help="Minimum macro_f1 gain to reset early stopping patience")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.gradient_accumulation < 1 or args.epochs <= 0:
        parser.error("Batch size, gradient accumulation, and epochs must be positive")
    for name in ("max_train_samples", "max_eval_samples"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    output = Path(args.output_dir)
    set_seed(args.seed)
    torch.set_num_threads(4)
    splits, preprocessing = prepare_local_data(
        args.data_dir, output / "data", args.seed, args.verify_images
    )
    if args.prepare_only:
        return
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Fix the GPU environment or explicitly pass --cpu."
        )
    cuda = not args.cpu
    print(f"Device: {torch.cuda.get_device_name(0) if cuda else 'CPU'}", flush=True)
    print(f"PyTorch {torch.__version__}; CUDA runtime {torch.version.cuda}", flush=True)
    processor = AutoImageProcessor.from_pretrained(
        args.model_checkpoint, use_fast=False
    )
    datasets = {}
    for name, frame in splits.items():
        limit = args.max_train_samples if name == "train" else args.max_eval_samples
        if limit is not None:
            frame = frame.sample(n=min(limit, len(frame)), random_state=args.seed)
        datasets[name] = LocalSkinDataset(frame, processor, preprocessing)
    config = SkinCancerViTModelConfig(
        vision_model_checkpoint=args.model_checkpoint, **preprocessing
    )
    model = SkinCancerViTModel(config)
    model.vision_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=cuda,
        use_cpu=args.cpu,
        max_steps=args.max_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=10,
        logging_first_step=True,
        report_to="none",
        push_to_hub=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=cuda,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        disable_tqdm=True,
    )
    (output / "run_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    callbacks = []
    if args.early_stop_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stop_patience,
                early_stopping_threshold=args.early_stop_min_delta,
            )
        )
    if args.freeze_vision or args.freeze_vision_epochs > 0:
        for param in model.vision_model.parameters():
            param.requires_grad = False
        trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_cnt = sum(p.numel() for p in model.parameters())
        mode_str = "entire training" if args.freeze_vision else f"first {args.freeze_vision_epochs} epochs"
        print(
            f"[SkinCancerViT] Vision backbone frozen for {mode_str}. Trainable parameters: {trainable_cnt:,} / {total_cnt:,}",
            flush=True,
        )
        if not args.freeze_vision and args.freeze_vision_epochs > 0:
            callbacks.append(UnfreezeVisionCallback(args.freeze_vision_epochs, model))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=CustomDataCollator(),
        compute_metrics=compute_metrics,
        callbacks=callbacks if callbacks else None,
    )
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    metrics = trainer.evaluate(datasets["test"], metric_key_prefix="test")
    trainer.save_metrics("test", metrics)
    trainer.save_model(str(output / "final_model"))
    processor.save_pretrained(output / "final_model")
    print(
        f"Training complete. Model and metrics saved in {output.resolve()}", flush=True
    )


if __name__ == "__main__":
    main()
