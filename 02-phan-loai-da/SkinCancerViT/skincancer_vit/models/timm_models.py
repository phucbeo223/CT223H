from pathlib import Path

from skincancer_vit.models.registry import TIMM_MODELS


def build_timm(name, num_classes, pretrained):
    import timm

    return timm.create_model(
        TIMM_MODELS[name],
        pretrained=pretrained,
        num_classes=num_classes,
        cache_dir=str(Path(".cache/huggingface/hub").resolve()),
    )
