from torch import nn
from torchvision import models

from skincancer_vit.models.registry import WEIGHTS


def build_torchvision(name, num_classes, pretrained):
    network = models.get_model(name, weights=WEIGHTS[name] if pretrained else None)
    if name == "resnet50":
        network.fc = nn.Linear(network.fc.in_features, num_classes)
    elif name == "densenet121":
        network.classifier = nn.Linear(network.classifier.in_features, num_classes)
    elif name in ("efficientnet_b0", "efficientnet_v2_l"):
        network.classifier[1] = nn.Linear(
            network.classifier[1].in_features, num_classes
        )
    elif name == "mobilenet_v3_small":
        network.classifier[3] = nn.Linear(
            network.classifier[3].in_features, num_classes
        )
    elif name == "vit_b_16":
        network.heads.head = nn.Linear(network.heads.head.in_features, num_classes)
    elif name == "swin_t":
        network.head = nn.Linear(network.head.in_features, num_classes)
    return network
