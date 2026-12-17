from torchvision import transforms

from skincancer_vit.models.registry import YOLO_MODELS


def image_transform(name, train=False):
    # Same geometry for every architecture; normalization follows pretraining.
    operations = [transforms.Resize((224, 224), antialias=True)]
    if train:
        operations.extend(
            [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
        )
    operations.append(transforms.ToTensor())
    if name == "legacy_resnet50":
        # Preserve the source notebook's inception_resnet_v2 preprocessing [-1, 1].
        operations.append(transforms.Normalize([0.5] * 3, [0.5] * 3))
    elif name not in YOLO_MODELS:
        operations.append(
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        )
    return transforms.Compose(operations)
