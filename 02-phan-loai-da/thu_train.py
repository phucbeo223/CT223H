"""Một batch trên CPU, dùng ảnh train và mô hình khởi tạo ngẫu nhiên. Không lưu trọng số."""

# SỬA Ở ĐÂY. Một lần chạy chỉ minh họa quá trình cập nhật tham số.
MODEL = "mobilenet_v3_small"  # Hoặc "resnet50", "vit_b_16" (tốn RAM hơn)
FREEZE = 0.80                 # Thử 0.0 hoặc 0.50
LR = 1e-4
BATCH = 7                     # Thử 4, 7 hoặc 14
USE_WEIGHTS = True

import csv
import sys
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "SkinCancerViT"
if not (SOURCE / "skincancer_vit").is_dir():
    raise SystemExit("Cần dự án SkinCancerViT tại máy gốc. Dùng thu.py để xem chỉ số.")
sys.path.insert(0, str(SOURCE))


def load_batch():
    # Ghép đường dẫn ảnh theo thư mục hiện tại, giữ nguyên tập train.
    with (SOURCE / "data/original_801010/train.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(row["dx"] for row in rows)
    labels = sorted(counts)
    groups = {k: [row for row in rows if row["dx"] == k] for k in labels}
    sample = [groups[labels[i % len(labels)]][i // len(labels)] for i in range(BATCH)]
    paths = []
    for row in sample:
        parts = Path(row["image_path"]).parts
        path = SOURCE.joinpath(*parts[parts.index("data"):])
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(path)
    weights = [len(rows) / (len(labels) * counts[k]) for k in labels]
    return labels, paths, [labels.index(row["dx"]) for row in sample], weights


def main():
    if MODEL not in {"mobilenet_v3_small", "resnet50", "vit_b_16"}:
        raise SystemExit("Chọn mobilenet_v3_small, resnet50 hoặc vit_b_16.")
    if not 0 <= FREEZE < 1 or not 2 <= BATCH <= 14 or not 0 < LR <= 1:
        raise SystemExit("Cần 0 ≤ FREEZE < 1, 2 ≤ BATCH ≤ 14 và 0 < LR ≤ 1.")
    print("Minh họa 1 bước trên CPU. Không phải kết quả trên 990 ảnh test.", flush=True)
    import torch
    from PIL import Image
    from skincancer_vit.benchmark_801010 import (freeze_parameter_prefix, protect_boundary,
                                                 frozen_parameter_digest)
    from skincancer_vit.benchmark_models import build_model, image_transform, get_classifier_parameters

    torch.manual_seed(42)
    torch.set_num_threads(2)
    labels, paths, targets, weights = load_batch()
    transform = image_transform(MODEL, train=True)
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(transform(image.convert("RGB")))
    model = build_model(MODEL, len(labels), pretrained=False)
    head_params = get_classifier_parameters(model, MODEL)
    head_ids = {id(p) for p in head_params}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    total = sum(p.numel() for p in backbone)
    plan = freeze_parameter_prefix(model, MODEL, FREEZE) if FREEZE else None
    frozen = plan["frozen_parameters"] if plan else 0
    initial = frozen_parameter_digest(model)
    print(f"{MODEL} | Đóng băng backbone {frozen:,}/{total:,} ({frozen/total:.2%})")
    model.train()
    head = head_params[-1]
    before = head.detach().clone()
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in backbone if p.requires_grad], lr=LR / 10),
        dict(params=head_params, lr=LR),
    ], weight_decay=1e-4)
    protect_boundary(model, optimizer)
    optimizer.zero_grad(set_to_none=True)
    logits = model(torch.stack(images))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(targets),
                                             weight=torch.tensor(weights) if USE_WEIGHTS else None,
                                             reduction="sum") / BATCH
    loss.backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    assert frozen_parameter_digest(model) == initial, "Phần đóng băng bị cập nhật"
    change = (head.detach() - before).abs().max().item()
    print(f"Logits: {tuple(logits.shape)} | Loss: {loss.item():.5f} | LR backbone: {LR/10:g} | LR đầu: {LR}")
    print(f"Thay đổi lớn nhất của bias đầu phân loại: {change:.8f}")
    assert logits.shape == (BATCH, len(labels)) and torch.isfinite(loss) and change > 0


if __name__ == "__main__":
    main()
