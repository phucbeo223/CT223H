import os
from pathlib import Path

from torch import nn


class YOLOLogits(nn.Module):
    """Ultralytics returns logits in train mode, (probabilities, logits) in eval."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, images):
        output = self.network(images)
        return output[1] if isinstance(output, tuple) else output


def build_yolo(name, num_classes, pretrained):
    cache = Path(".cache/ultralytics").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        from ultralytics import YOLO
        from ultralytics.nn.tasks import ClassificationModel
    except ImportError as exc:
        raise RuntimeError("Install requirements-benchmark.txt to use YOLO") from exc
    stem = name.replace("_cls", "-cls")
    if pretrained:
        network = YOLO(str(cache / f"{stem}.pt"), task="classify").model
        ClassificationModel.reshape_outputs(network, num_classes)
        # Ultralytics' checkpoint loader freezes parameters for prediction.
        network.requires_grad_(True)
    else:
        network = ClassificationModel(f"{stem}.yaml", nc=num_classes, verbose=False)
    return YOLOLogits(network.float())
