"""Plot selected checkpoints and full histories of eight skin-lesion models."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "results" / "dataset2_overnight_20260923"
CONTINUED = ROOT / "results" / "dataset2_continue30_20260924"
OLDER = ROOT / "results" / "older_versions30_dataset2_20260924"
OUTPUT = ROOT / "reports" / "early_stopping8"
MODELS = (
    "resnet50",
    "efficientnet_b0",
    "vit_b_16",
    "convnextv2_tiny",
    "mobilenetv4_conv_small",
    "yolo26n_cls",
    "mobilenet_v3_small",
    "yolov8n_cls",
)
OLDER_MODELS = {"mobilenet_v3_small", "yolov8n_cls"}


def load(model):
    source = (OLDER if model in OLDER_MODELS else SOURCE) / model / "seed_42"
    continuation = CONTINUED / model / "seed_42"
    selected = (continuation if model not in OLDER_MODELS and
                (continuation / "metrics.json").exists() else source)
    source_metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    selected_metrics = json.loads((selected / "metrics.json").read_text(encoding="utf-8"))
    original = pd.read_csv(source / "history.csv")
    branch = pd.read_csv(continuation / "history.csv") if selected != source else None
    best = int(selected_metrics["best_epoch"])
    start = int(selected_metrics["source_best_epoch"]) if branch is not None else None
    chosen = branch if branch is not None and best > start else original
    row = chosen.loc[chosen.epoch == best]
    if (len(row) != 1 or not (selected / "best.pt").is_file()
            or abs(float(row.iloc[0].macro_f1) - selected_metrics["validation_macro_f1"]) > 1e-8
            or (branch is not None and len(original.loc[original.epoch == start]) != 1)
            or source_metrics["status"] not in ("completed", "time_limited")):
        raise ValueError(f"Checkpoint and validation history disagree: {model}")
    return original, branch, best, start, selected, float(row.iloc[0].macro_f1)


def plot(loaded, cropped):
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(15, 3.15 * len(MODELS)),
                             layout="constrained")
    for i, model in enumerate(MODELS):
        original, branch, best, start, _, score = loaded[model]
        for j, (field, ylabel) in enumerate(
            (("train_loss", "Train loss"), ("macro_f1", "Validation macro-F1"))
        ):
            ax = axes[i, j]
            if branch is None:
                primary = original.loc[original.epoch <= best] if cropped else original
                ax.plot(primary.epoch, primary[field], "-o", color="#2367a1",
                        markersize=2.7, linewidth=1.5, label="Original run")
            else:
                # The source after the fork is an alternative trajectory, not
                # the history leading to the selected continuation checkpoint.
                primary = original.loc[original.epoch <= min(start, best)]
                ax.plot(primary.epoch, primary[field], "-o", color="#2367a1",
                        markersize=2.7, linewidth=1.5, label="Original run")
                if not cropped:
                    alternative = original.loc[original.epoch >= start]
                    ax.plot(alternative.epoch, alternative[field], ":", color="#9ba6af",
                            linewidth=1.2, label="Other branch")
                if not cropped or best > start:
                    continuation = branch.loc[branch.epoch <= best] if cropped else branch
                    start_row = original.loc[original.epoch == start]
                    x = pd.concat([start_row.epoch, continuation.epoch])
                    y = pd.concat([start_row[field], continuation[field]])
                    ax.plot(x, y, "-o", color="#df812b", markersize=2.7,
                            linewidth=1.5, label="Continued from checkpoint")
            ax.axvline(best, color="#c73939", linestyle="--", linewidth=1.2)
            chosen = branch if branch is not None and best > start else original
            point = chosen.loc[chosen.epoch == best].iloc[0]
            ax.scatter([best], [point[field]], marker="*", s=140, color="#c73939",
                       edgecolors="white", linewidths=0.5, zorder=5)
            if not cropped:
                ax.axvspan(best + 0.5, 30.5, color="#c73939", alpha=0.06)
            ax.set_xlim(0.5, best + 0.7 if cropped else 30.5)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
            if j == 0:
                ax.set_title(f"{model} | selected epoch {best}", loc="left", fontsize=10)
            else:
                ax.set_title(f"Validation macro-F1 = {score:.4f}", loc="left", fontsize=10)
            if i == 0:
                ax.legend(fontsize=8, loc="best")
    fig.suptitle(f"{len(MODELS)} models | selected checkpoints" +
                 (" (chosen lineage only)" if cropped else " (all recorded epochs)"),
                 fontsize=17)
    path = OUTPUT / ("selected_checkpoints.png" if cropped else "full_history.png")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    loaded = {model: load(model) for model in MODELS}
    plot(loaded, cropped=True)
    plot(loaded, cropped=False)
    lines = [
        f"# Điểm dừng của {len(MODELS)} mô hình", "",
        "Checkpoint được chọn theo **Macro-F1 trên tập validation**. Hình cắt chỉ hiển thị "
        "đường huấn luyện dẫn đến checkpoint đó; không thay đổi trọng số hay xóa các epoch đã chạy. "
        "Hình đầy đủ giữ lại các epoch phía sau để đánh giá overfitting. Tập test không dùng để chọn epoch.",
        "", "Hai mô hình MobileNet V3 Small và YOLOv8n thuộc lượt chạy sau, cùng bộ chia "
        "`data/2/splits` nhưng có giao thức huấn luyện khác 6 mô hình trước. "
        "Không xem chênh lệch điểm số giữa hai lượt là so sánh kiến trúc được kiểm soát đầy đủ.",
        "", "![Lịch sử đến checkpoint được chọn](selected_checkpoints.png)", "",
        "![Lịch sử huấn luyện đầy đủ](full_history.png)", "",
        "| Mô hình | Epoch chọn | Macro-F1 validation | Nhánh tiếp tục từ epoch | Checkpoint |",
        "|---|---:|---:|---:|---|",
    ]
    for model in MODELS:
        _, _, best, start, selected, score = loaded[model]
        checkpoint = (selected / "best.pt").relative_to(ROOT).as_posix()
        lines.append(f"| {model} | {best} | {score:.4f} | {start or '—'} | `{checkpoint}` |")
    lines.extend(["", "Train loss giảm trong khi Macro-F1 validation giảm hoặc dao động "
                  "là dấu hiệu cần theo dõi. Điểm chọn là giá trị Macro-F1 validation "
                  "cao nhất đã ghi nhận, không phải thời điểm có train loss thấp nhất.", ""])
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Created {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
