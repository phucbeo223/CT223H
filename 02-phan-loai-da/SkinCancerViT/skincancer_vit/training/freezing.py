import hashlib

from skincancer_vit.models.classifier import get_classifier_parameters


def freeze_parameter_prefix(model, name, ratio):
    head = {id(p) for p in get_classifier_parameters(model, name)}
    assert head
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.parameters() if id(p) not in head)
    left = frozen = round(backbone * ratio)
    names = []
    boundary = None
    for key, p in model.named_parameters():
        if id(p) in head or not left:
            continue
        if left >= p.numel():
            names.append(key)
            left -= p.numel()
            p.requires_grad_(False)
        else:
            count = left
            boundary = dict(name=key, frozen_prefix=count)
            p.register_hook(lambda g: masked_gradient(g, count))
            model._boundary_info = (key, count)
            left = 0
    assert left == 0
    return dict(
        requested_frozen_ratio=ratio,
        total_parameters=total,
        backbone_parameters=backbone,
        frozen_parameters=frozen,
        trainable_parameters=total - frozen,
        actual_frozen_ratio=frozen / backbone,
        fraction_of_total=frozen / total,
        frozen_names=names,
        boundary=boundary,
        method="backbone parameter prefix, excluding classifier; BatchNorm buffers update",
    )


def masked_gradient(g, count):
    result = g.contiguous().clone()
    result.view(-1)[:count].zero_()
    return result


def protect_boundary(model, optimizer):
    if not hasattr(model, "_boundary_info"):
        return
    key, count = model._boundary_info
    param = dict(model.named_parameters())[key]
    assert param.is_contiguous()
    prefix = param.detach().view(-1)[:count]
    initial = prefix.clone()

    # AdamW weight decay also updates entries with zero gradients.
    def restore(opt, args, kwargs):
        prefix.copy_(initial)

    optimizer.register_step_post_hook(restore)


def frozen_parameter_digest(model):
    digest = hashlib.sha256()
    boundary, count = getattr(model, "_boundary_info", (None, 0))
    for key, p in model.named_parameters():
        if not p.requires_grad or key == boundary:
            flat = p.detach().reshape(-1)
            if key == boundary:
                flat = flat[:count]
            digest.update(key.encode())
            digest.update(flat.cpu().numpy().tobytes())
    return digest.hexdigest()
