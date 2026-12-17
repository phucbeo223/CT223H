from torch import nn

from skincancer_vit.models.registry import TIMM_MODELS, YOLO_MODELS


def get_classifier_parameters(model, name):
    """Return the iterable or list of parameters belonging to the classification head."""
    if name == "vit_b_16":
        return list(model.heads.parameters())
    if name == "swin_t":
        return list(model.head.parameters())
    if name in ("efficientnet_b0", "efficientnet_v2_l"):
        return list(model.classifier[1].parameters())
    if name == "resnet50":
        return list(model.fc.parameters())
    if name == "densenet121":
        return list(model.classifier.parameters())
    if name == "mobilenet_v3_small":
        return list(model.classifier[3].parameters())
    if name in TIMM_MODELS:
        if hasattr(model, "get_classifier"):
            clf = model.get_classifier()
            if isinstance(clf, nn.Module):
                return list(clf.parameters())
        if hasattr(model, "head"):
            return list(model.head.parameters())
        if hasattr(model, "classifier"):
            return list(model.classifier.parameters())
    if name in YOLO_MODELS:
        net = getattr(model, "network", model)
        if hasattr(net, "model") and hasattr(net.model, "__getitem__"):
            return list(net.model[-1].parameters())
    if name == "legacy_resnet50":
        net = getattr(model, "network", model)
        if hasattr(net, "get_layer"):
            return list(net.get_layer("paper_classifier").parameters())
    if name == "legacy_efficientnet_b0":
        if hasattr(model, "_fc"):
            return list(model._fc.parameters())
    # Fallback: return last linear layer
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return list(module.parameters())
    return []


def freeze_backbone(model, name):
    """Freeze all backbone parameters, keeping only the classification head trainable."""
    head_param_ids = {id(p) for p in get_classifier_parameters(model, name)}
    for param in model.parameters():
        param.requires_grad = id(param) in head_param_ids


def unfreeze_all(model):
    """Unfreeze all parameters in the model for fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
