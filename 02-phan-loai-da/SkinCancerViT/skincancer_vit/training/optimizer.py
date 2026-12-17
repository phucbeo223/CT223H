import torch

from skincancer_vit.models.classifier import get_classifier_parameters
from skincancer_vit.training.epoch import autocast_dtype
from skincancer_vit.training.freezing import protect_boundary


def setup_optimizer(model, name, args, splits, labels, device):
    counts = splits["train"].dx.value_counts().reindex(labels).to_numpy()
    weights = torch.tensor(
        len(splits["train"]) / (len(labels) * counts),
        dtype=torch.float32,
        device=device,
    )
    head = list(get_classifier_parameters(model, name))
    head_ids = {id(p) for p in head}
    backbone = [
        p for p in model.parameters() if id(p) not in head_ids and p.requires_grad
    ]
    assert head and backbone and all(p.requires_grad for p in head)
    optimizer = torch.optim.AdamW(
        [
            dict(params=backbone, lr=args.learning_rate / 10),
            dict(params=head, lr=args.learning_rate),
        ],
        weight_decay=args.weight_decay,
    )
    print(
        "Initial LR backbone / classifier:",
        [g["lr"] for g in optimizer.param_groups],
        "class weights:",
        weights.tolist(),
        flush=True,
    )
    protect_boundary(model, optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and autocast_dtype(device) == torch.float16,
        init_scale=1024,
    )
    return weights, optimizer, scheduler, scaler
