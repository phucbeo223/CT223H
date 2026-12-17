from skincancer_vit.models.registry import MODEL_NAMES, TIMM_MODELS, YOLO_MODELS
from skincancer_vit.models.timm_models import build_timm
from skincancer_vit.models.torchvision_models import build_torchvision
from skincancer_vit.models.yolo import build_yolo


def build_model(name, num_classes, pretrained=True):
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name}")
    if name in ("legacy_efficientnet_b0", "legacy_resnet50"):
        from skincancer_vit.models.legacy import build_legacy_model

        return build_legacy_model(name, num_classes, pretrained)
    if name in TIMM_MODELS:
        return build_timm(name, num_classes, pretrained)
    if name in YOLO_MODELS:
        return build_yolo(name, num_classes, pretrained)
    return build_torchvision(name, num_classes, pretrained)
