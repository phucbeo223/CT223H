"""Create source-traceable figures for the six real 30-epoch benchmark models."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve


MODELS = (
    "resnet50",
    "efficientnet_b0",
    "vit_b_16",
    "convnextv2_tiny",
    "mobilenetv4_conv_small",
    "yolo26n_cls",
)
LABELS = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
FIGURES = (
    "learning_curves.png",
    "learning_curves_full.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "per_class_metrics.png",
    "roc_curves.png",
    "precision_recall_curves.png",
    "prediction_confidence.png",
)
FIGURE_TITLES = (
    "Loss train và Macro-F1 validation đến checkpoint được chọn",
    "Lịch sử huấn luyện đầy đủ, gồm cả các epoch sau checkpoint được chọn",
    "Confusion matrix theo số ảnh",
    "Confusion matrix chuẩn hóa theo lớp thật",
    "Precision, Recall và F1 từng lớp",
    "Đường ROC one-vs-rest",
    "Đường Precision–Recall one-vs-rest",
    "Phân bố độ tin cậy dự đoán",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def learning_curves(model, source, selected, output, source_metrics, metrics):
    original = pd.read_csv(source / "history.csv")
    continued = selected != source
    branch = pd.read_csv(selected / "history.csv") if continued else None
    best_epoch = int(metrics["best_epoch"])
    start = int(metrics["source_best_epoch"]) if continued else None
    if continued and len(original.loc[original.epoch == start]) != 1:
        raise ValueError(f"Missing branch checkpoint epoch {start}: {model}")
    for cropped, filename in ((True, "learning_curves.png"),
                              (False, "learning_curves_full.png")):
        # A cropped view follows only the lineage of the selected checkpoint.
        # Original epochs after the branch point are a different trajectory.
        shown_original = original
        shown_branch = branch
        if cropped:
            source_end = min(best_epoch, start) if continued else best_epoch
            shown_original = original.loc[original.epoch <= source_end]
            if continued:
                shown_branch = branch.loc[branch.epoch <= best_epoch] if best_epoch > start else None
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
        for ax, field, ylabel in zip(
            axes, ("train_loss", "macro_f1"), ("Training loss", "Validation macro-F1")
        ):
            ax.plot(shown_original.epoch, shown_original[field], marker="o", markersize=3,
                    color="#2374ab", label="Original run")
            if continued and shown_branch is not None and not shown_branch.empty:
                ax.plot(shown_branch.epoch, shown_branch[field], marker="o", markersize=3,
                        color="#e77d28", label="Continuation from best checkpoint")
                ax.axvline(start, color="#777777", linestyle=":", linewidth=1)
                ax.scatter([start], original.loc[original.epoch == start, field],
                           marker="D", s=44, color="#12466a", zorder=4,
                           label="Branch point")
            selected_history = (branch if continued and best_epoch > start else original)
            selected_row = selected_history.loc[selected_history.epoch == best_epoch]
            if len(selected_row) != 1:
                raise ValueError(f"Missing selected checkpoint epoch {best_epoch}: {model}")
            ax.scatter([best_epoch], selected_row[field], marker="*", s=150,
                       color="#c93734", edgecolor="white", linewidth=0.5,
                       zorder=5, label="Selected checkpoint")
            ax.set(xlabel="Epoch", ylabel=ylabel,
                   xlim=(0.5, best_epoch + 0.5 if cropped else 30.5))
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        if cropped:
            subtitle = f"selected checkpoint epoch {best_epoch}; cropped view"
        else:
            subtitle = (f"original {source_metrics['completed_epochs']} epochs; "
                        f"continued from epoch {start} to 30" if continued else "30 completed epochs")
        fig.suptitle(f"{model} | {subtitle}", fontsize=13)
        save(fig, output / filename)


def confusion_plots(model, matrix, output):
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                           where=row_totals != 0)
    for values, name, subtitle, cmap in (
        (matrix, "confusion_matrix.png", "Test counts", "Blues"),
        (normalized, "confusion_matrix_normalized.png", "Test recall by true class", "YlGnBu"),
    ):
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        im = ax.imshow(values, cmap=cmap, vmin=0,
                       vmax=1 if name.endswith("normalized.png") else None)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(xticks=range(7), yticks=range(7), xticklabels=LABELS,
               yticklabels=LABELS, xlabel="Predicted class", ylabel="True class",
               title=f"{model} | {subtitle} (n={matrix.sum():,})")
        threshold = values.max() / 2
        for row in range(7):
            for col in range(7):
                label = (f"{values[row, col]:.0%}" if name.endswith("normalized.png")
                         else str(matrix[row, col]))
                ax.text(col, row, label, ha="center", va="center",
                        color="white" if values[row, col] > threshold else "#142638",
                        fontsize=9)
        save(fig, output / name)


def class_metrics(model, matrix, output):
    tp = np.diag(matrix)
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(7), where=predicted != 0)
    recall = np.divide(tp, actual, out=np.zeros(7), where=actual != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(7), where=precision + recall != 0)
    x = np.arange(7)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for offset, values, label, color in (
        (-0.25, precision, "Precision", "#2374ab"),
        (0, recall, "Recall", "#e77d28"),
        (0.25, f1, "F1", "#398b69"),
    ):
        ax.bar(x + offset, values, width=0.24, label=label, color=color)
    ax.set(xticks=x, xticklabels=[f"{label}\n(n={n})" for label, n in zip(LABELS, actual)],
           ylim=(0, 1.05), ylabel="Score", title=f"{model} | Test metrics by class")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    save(fig, output / "per_class_metrics.png")


def probability_plots(model, predictions, output):
    actual = predictions.dx.to_numpy()
    probabilities = predictions[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
    colors = plt.cm.tab10(np.arange(7))
    for kind, filename in (("roc", "roc_curves.png"),
                           ("pr", "precision_recall_curves.png")):
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        for idx, label in enumerate(LABELS):
            binary = actual == label
            if not binary.any() or binary.all():
                raise ValueError(f"ROC/PR undefined for {model}: {label}")
            if kind == "roc":
                x, y, _ = roc_curve(binary, probabilities[:, idx])
                score = auc(x, y)
                caption = f"{label} (AUC {score:.3f})"
            else:
                y, x, _ = precision_recall_curve(binary, probabilities[:, idx])
                score = auc(x, y)
                caption = f"{label} (PR-AUC {score:.3f})"
            ax.plot(x, y, color=colors[idx], linewidth=1.8, label=caption)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1)
            xlabel, ylabel, title = "False positive rate", "True positive rate", "One-vs-rest ROC"
        else:
            xlabel, ylabel, title = "Recall", "Precision", "One-vs-rest precision–recall"
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=xlabel, ylabel=ylabel,
               title=f"{model} | Test {title} (n={len(actual):,})")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower left" if kind == "roc" else "lower right", fontsize=9)
        save(fig, output / filename)

    confidence = probabilities.max(axis=1)
    correct = predictions.predicted_dx.to_numpy() == actual
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    bins = np.linspace(0, 1, 21)
    ax.hist([confidence[correct], confidence[~correct]], bins=bins, stacked=True,
            color=["#398b69", "#d65e4f"], label=[f"Correct ({correct.sum()})",
                                                    f"Incorrect ({(~correct).sum()})"])
    ax.set(xlim=(0, 1), xlabel="Maximum predicted class probability",
           ylabel="Number of test images", title=f"{model} | Prediction confidence")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save(fig, output / "prediction_confidence.png")


def generate(root, output_root):
    original_root = root / "results" / "dataset2_overnight_20260923"
    continuation_root = root / "results" / "dataset2_continue30_20260924"
    output_root.mkdir(parents=True, exist_ok=True)
    summary = ["# Biểu đồ 6 mô hình", "", "Hình được dựng từ kết quả test thật của seed 42 "
               "(990 ảnh), không dùng dữ liệu smoke. Loss chỉ có ở tập train; "
               "Macro-F1 theo epoch chỉ có ở tập validation. ROC và PR lấy từ xác suất test.", "",
               "`learning_curves.png` dừng tại epoch của checkpoint được chọn theo Macro-F1 "
               "validation; đây là hình đã cắt, không phải toàn bộ lịch sử. "
               "`learning_curves_full.png` giữ mọi epoch để đối chiếu overfitting.", "",
               "Bốn mô hình có lượt chạy tiếp từ checkpoint tốt nhất và khởi tạo lại optimizer. "
               "Đường màu cam trong hình lịch sử là một nhánh huấn luyện; epoch trùng nhau "
               "giữa hai lượt không phải một đường liên tục.", "",
               "| Mô hình | Nguồn test | Điểm rẽ nhánh | Hình |",
               "|---|---|---:|---:|"]
    for model in MODELS:
        source = original_root / model / "seed_42"
        next_run = continuation_root / model / "seed_42"
        source_metrics = read_json(source / "metrics.json")
        selected = next_run if (next_run / "metrics.json").exists() else source
        metrics = read_json(selected / "metrics.json")
        if source_metrics["status"] not in ("completed", "time_limited"):
            raise ValueError(f"Unexpected source status: {model}")
        if selected == source and (metrics["status"] != "completed" or
                                   metrics["completed_epochs"] != 30):
            raise ValueError(f"No completed result: {model}")
        if selected != source and (metrics["status"] != "completed_continuation" or
                                   metrics["lineage_epoch"] != 30):
            raise ValueError(f"No completed continuation: {model}")
        predictions = pd.read_csv(selected / "predictions.csv")
        if len(predictions) != metrics["test_images"] or predictions.dx.isna().any():
            raise ValueError(f"Incomplete predictions: {model}")
        if not predictions.dx.isin(LABELS).all():
            raise ValueError(f"Unknown true label: {model}")
        probabilities = predictions[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
        if (not np.isfinite(probabilities).all() or
                not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4) or
                not np.array_equal(np.asarray(LABELS)[probabilities.argmax(axis=1)],
                                   predictions.predicted_dx.to_numpy())):
            raise ValueError(f"Invalid probabilities/predictions: {model}")
        matrix_csv = pd.read_csv(selected / "confusion_matrix.csv", index_col=0)
        if list(matrix_csv.index) != list(LABELS) or list(matrix_csv.columns) != list(LABELS):
            raise ValueError(f"Invalid confusion matrix labels: {model}")
        matrix = pd.crosstab(pd.Categorical(predictions.dx, categories=LABELS),
                             pd.Categorical(predictions.predicted_dx, categories=LABELS),
                             dropna=False).to_numpy()
        if not np.array_equal(matrix, matrix_csv.to_numpy()):
            raise ValueError(f"Matrix and predictions differ: {model}")
        output = output_root / model
        output.mkdir(parents=True, exist_ok=True)
        learning_curves(model, source, selected, output, source_metrics, metrics)
        confusion_plots(model, matrix, output)
        class_metrics(model, matrix, output)
        probability_plots(model, predictions, output)
        provenance = {
            "model": model, "seed": 42, "test_images": len(predictions),
            "source_history": str((source / "history.csv").relative_to(root)),
            "selected_run": str(selected.relative_to(root)),
            "selected_status": metrics["status"], "selected_best_epoch": metrics["best_epoch"],
            "continuation_from_epoch": metrics.get("source_best_epoch"),
            "continuation_history": (str((selected / "history.csv").relative_to(root))
                                      if selected != source else None),
            "figures": list(FIGURES),
        }
        (output / "provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        branch = metrics.get("source_best_epoch")
        note = (f"Lượt tiếp nối bắt đầu từ checkpoint epoch {branch}; optimizer khởi tạo lại."
                if branch is not None else "Lượt gốc hoàn tất đủ 30 epoch.")
        lines = [f"# {model}", "", f"Nguồn test: `{selected.relative_to(root)}`. "
                 f"Số ảnh: {len(predictions)}. Best epoch: {metrics['best_epoch']}.", "",
                 note, "", "Loss trong hình là train loss; Macro-F1 là validation. "
                 "Hình đầu đã cắt tại checkpoint được chọn, hình thứ hai giữ toàn bộ "
                 "lịch sử. Các hình còn lại là kết quả trên tập test.", "", "## Hình", ""]
        for name, title in zip(FIGURES, FIGURE_TITLES):
            lines.extend([f"### {title}", "", f"![{title}]({name})", ""])
        (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary.append(f"| [{model}]({model}/README.md) | "
                       f"`{selected.relative_to(root)}` | {branch or '—'} | {len(FIGURES)} |")
        print(f"{model}: {len(FIGURES)} figures from {selected.relative_to(root)}")
    (output_root / "README.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "reports" / "benchmark30_figures"
    generate(root, output)


if __name__ == "__main__":
    main()
