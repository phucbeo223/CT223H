"""Verify downloaded paper sources and cache ImageNet weights; do not train."""

import gc
import json
import os
import subprocess
from pathlib import Path

import torch

from skincancer_vit.benchmark import save_json
from skincancer_vit.benchmark_models import build_model, weight_name


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ.setdefault("KERAS_BACKEND", "torch")
    os.environ.setdefault("KERAS_HOME", str(root / ".cache/keras"))
    torch.hub.set_dir(str(root / ".cache/torch"))
    torch.set_num_threads(4)
    papers_dir = root / "experiments/legacy_papers30"
    papers = json.loads((papers_dir / "sources.json").read_text(encoding="utf-8"))
    status = {}
    destination = root / "reports/legacy_papers30_preparation.json"
    destination.parent.mkdir(exist_ok=True)
    for paper in papers:
        source = papers_dir / paper["folder"] / "source"
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != paper["commit"]:
            raise ValueError(f"Source revision differs from manifest: {source}")
        name = paper["model"]
        print(f"Preparing pretrained {name}", flush=True)
        model = build_model(name, 7, pretrained=True).cpu().eval()
        with torch.inference_mode():
            logits = model(torch.zeros(1, 3, 224, 224))
        if logits.shape != (1, 7) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid pretrained model output: {name}")
        status[name] = {
            "source_commit": revision,
            "paper": paper["paper_url"],
            "weights": weight_name(name, True),
            "pretrained_forward_shape": list(logits.shape),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "training_started": False,
        }
        save_json(destination, status)
        del model
        gc.collect()
        print(f"Ready: {name}", flush=True)


if __name__ == "__main__":
    main()
