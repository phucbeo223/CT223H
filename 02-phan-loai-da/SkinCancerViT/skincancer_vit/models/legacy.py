"""Model constructors adapted from the verified 2020/2021 skin-lesion papers.

EfficientNet: ngessert/isic2019, models.py::efficientnet_b0.
ResNet50: skrantidatta/Attention-based-Skin-Cancer-Classification,
Ham10000 models/Model without Soft Attention/ResNet50.ipynb, cells 26-27.
The original model definitions are retained; the shared trainer consumes logits.
"""

import os
from pathlib import Path

from torch import nn


class KerasResNetLogits(nn.Module):
    """Run the paper's Keras ResNet-v1 definition on the PyTorch backend."""

    def __init__(self, num_classes, pretrained):
        super().__init__()
        os.environ.setdefault("KERAS_BACKEND", "torch")
        os.environ.setdefault("KERAS_HOME", str(Path(".cache/keras").resolve()))
        import keras

        if keras.backend.backend() != "torch":
            raise RuntimeError("This adapter requires KERAS_BACKEND=torch")
        # Same ResNet50, last convolutional feature map and GAP as paper cells 26-27.
        with keras.device("cpu"):
            backbone = keras.applications.ResNet50(
                include_top=False,
                weights="imagenet" if pretrained else None,
                input_shape=(224, 224, 3),
            )
            pooled = keras.layers.GlobalAveragePooling2D(name="paper_pool")(
                backbone.output
            )
            # Stable names allow checkpoints to load into a fresh model instance.
            logits = keras.layers.Dense(
                num_classes, activation=None, name="paper_classifier"
            )(pooled)
            self.network = keras.Model(
                inputs=backbone.input, outputs=logits, name="paper_resnet50"
            )

    def forward(self, images):
        import keras

        with keras.device(str(images.device)):
            return self.network(images.permute(0, 2, 3, 1), training=self.training)


def build_legacy_model(name, num_classes, pretrained):
    if name == "legacy_resnet50":
        return KerasResNetLogits(num_classes, pretrained)
    if name == "legacy_efficientnet_b0":
        from efficientnet_pytorch import EfficientNet

        # Adapted from the paper repository's efficientnet_b0(config).
        factory = EfficientNet.from_pretrained if pretrained else EfficientNet.from_name
        return factory("efficientnet-b0", num_classes=num_classes)
    raise ValueError(f"Unknown legacy paper model: {name}")
