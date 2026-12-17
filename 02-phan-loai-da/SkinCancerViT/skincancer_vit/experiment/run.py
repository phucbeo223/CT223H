from pathlib import Path

import torch

from skincancer_vit.datasets.local import prepare_local_data
from skincancer_vit.datasets.splits import load_splits
from skincancer_vit.experiment.arguments import parse_args
from skincancer_vit.experiment.protocol import write_protocol
from skincancer_vit.reporting.files import save_json, summarize
from skincancer_vit.training.runner import run_model


def main():
    args = parse_args()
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
    config, protocol = write_protocol(args, device, splits, labels, output)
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
