"""Train and compare fourteen image classifiers on fixed lesion-separated HAM10000 splits."""

import argparse

from skincancer_vit.models.registry import DEFAULT_MODELS, MODEL_NAMES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_NAMES, default=list(DEFAULT_MODELS)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-dir", default="data/original_801010")
    parser.add_argument("--output-dir", default="results/benchmark_801010_manual")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Stop after this many epochs without a meaningful validation Macro-F1 gain; 0 disables",
    )
    parser.add_argument("--early-stop-min-delta", type=float, default=0.002)
    parser.add_argument("--early-stop-min-epochs", type=int, default=10)
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=0,
        help="Number of initial epochs to freeze backbone (only train classifier head); 0 disables",
    )
    parser.add_argument(
        "--freeze-ratio",
        type=float,
        default=0.0,
        help="Freeze the nearest shallow fraction of total parameters throughout training",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze backbone for the entire training run (linear probing only)",
    )
    parser.add_argument(
        "--auto-freeze-large",
        action="store_true",
        help="Automatically apply 5-epoch backbone freeze and early stopping for large models (vit_b_16, efficientnet_v2_l, swin_t)",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument(
        "--save-last",
        action="store_true",
        help="Save a full resumable last.pt after each completed epoch",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Resume an interrupted run from its full last.pt",
    )
    parser.add_argument(
        "--train-until",
        type=float,
        default=None,
        help="Unix timestamp to stop training updates and export the best checkpoint",
    )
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
    if args.freeze_ratio and (
        args.freeze_epochs or args.freeze_backbone or args.auto_freeze_large
    ):
        parser.error("--freeze-ratio cannot be combined with other freeze modes")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be in [0, 2**32)")
    if args.resume_existing and not args.save_last:
        parser.error("--resume-existing requires --save-last")
    if args.smoke:
        args.epochs, args.no_pretrained = 1, True
        if args.output_dir == "experiments/benchmark30":
            args.output_dir = "results/benchmark30_smoke"
    return args
