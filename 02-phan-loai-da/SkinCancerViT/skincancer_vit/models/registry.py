from torchvision import models

DEFAULT_MODELS = (
    "resnet50",
    "efficientnet_b0",
    "vit_b_16",
    "convnextv2_tiny",
    "mobilenetv4_conv_small",
    "yolo26n_cls",
)
# Keep earlier checkpoints loadable, while the default experiment has exactly six models.
LEGACY_MODELS = ("legacy_efficientnet_b0", "legacy_resnet50", "yolov8n_cls")
OLDER_VERSION_MODELS = ("mobilenet_v3_small",)
YOLO_MODELS = ("yolo11n_cls", "yolo26n_cls", "yolov8n_cls")
LARGE_MODELS = ("vit_b_16", "efficientnet_v2_l", "swin_t")
MODEL_NAMES = (
    DEFAULT_MODELS
    + ("densenet121", "swin_t", "yolo11n_cls", "efficientnet_v2_l")
    + LEGACY_MODELS
    + OLDER_VERSION_MODELS
)
TIMM_MODELS = {
    "convnextv2_tiny": "convnextv2_tiny.fcmae_ft_in1k",
    "mobilenetv4_conv_small": "mobilenetv4_conv_small.e2400_r224_in1k",
}
WEIGHTS = {
    "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
    "densenet121": models.DenseNet121_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "efficientnet_v2_l": models.EfficientNet_V2_L_Weights.IMAGENET1K_V1,
    "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    "vit_b_16": models.ViT_B_16_Weights.IMAGENET1K_V1,
    "swin_t": models.Swin_T_Weights.IMAGENET1K_V1,
}


def weight_name(name, pretrained):
    if not pretrained:
        return "random_initialization"
    if name == "legacy_resnet50":
        return "Keras ResNet50 v1 ImageNet (paper baseline; Keras torch backend)"
    if name == "legacy_efficientnet_b0":
        return (
            "efficientnet-pytorch 0.7.1 / efficientnet-b0 ImageNet (paper constructor)"
        )
    if name in TIMM_MODELS:
        return TIMM_MODELS[name]
    if name in YOLO_MODELS:
        return f"{name.replace('_cls', '-cls')}.pt (ImageNet-1K)"
    return str(WEIGHTS[name])
