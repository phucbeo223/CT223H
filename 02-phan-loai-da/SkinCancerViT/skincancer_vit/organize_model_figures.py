"""Collect eight verified figures per model under PICTURE/."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .plot_benchmark30 import (
    FIGURES,
    FIGURE_TITLES,
    LABELS,
    class_metrics,
    confusion_plots,
    learning_curves,
    probability_plots,
)
from .plot_early_stopping import MODELS, OLDER, OLDER_MODELS, ROOT, SOURCE, load


OUTPUT = ROOT / "PICTURE"
EXISTING = ROOT / "reports" / "benchmark30_figures"


def check_predictions(model, selected):
    metrics = json.loads((selected / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(selected / "predictions.csv")
    if len(predictions) != metrics["test_images"] or predictions.dx.isna().any():
        raise ValueError(f"Incomplete test predictions: {model}")
    probabilities = predictions[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
    if (not predictions.dx.isin(LABELS).all()
            or not np.isfinite(probabilities).all()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)
            or not np.array_equal(np.asarray(LABELS)[probabilities.argmax(axis=1)],
                                   predictions.predicted_dx.to_numpy())):
        raise ValueError(f"Invalid test probabilities: {model}")
    recorded = pd.read_csv(selected / "confusion_matrix.csv", index_col=0)
    matrix = pd.crosstab(pd.Categorical(predictions.dx, categories=LABELS),
                         pd.Categorical(predictions.predicted_dx, categories=LABELS),
                         dropna=False).to_numpy()
    if (list(recorded.index) != list(LABELS)
            or list(recorded.columns) != list(LABELS)
            or not np.array_equal(matrix, recorded.to_numpy())):
        raise ValueError(f"Confusion matrix disagrees with predictions: {model}")
    return metrics, predictions, matrix


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = ["# Ảnh của 8 mô hình", "",
               "Mỗi thư mục chứa 8 hình. `learning_curves.png` dừng ở checkpoint "
               "Macro-F1 validation tốt nhất; `learning_curves_full.png` giữ đủ lịch sử. "
               "Các hình confusion matrix và chỉ số khác lấy từ dự đoán test "
               "của chính checkpoint đã chọn.", "",
               "| Mô hình | Epoch chọn | Số ảnh |",
               "|---|---:|---:|"]
    for model in MODELS:
        _, _, best, _, selected, _ = load(model)
        metrics, predictions, matrix = check_predictions(model, selected)
        output = OUTPUT / model
        output.mkdir(parents=True, exist_ok=True)
        if model in OLDER_MODELS:
            source = OLDER / model / "seed_42"
            learning_curves(model, source, selected, output, metrics, metrics)
            confusion_plots(model, matrix, output)
            class_metrics(model, matrix, output)
            probability_plots(model, predictions, output)
        else:
            for filename in FIGURES:
                shutil.copy2(EXISTING / model / filename, output / filename)
        missing = [name for name in FIGURES if not (output / name).is_file()]
        if missing:
            raise ValueError(f"Missing images for {model}: {missing}")
        lines = [f"# {model}", "",
                 f"Checkpoint: `{(selected / 'best.pt').relative_to(ROOT).as_posix()}`. "
                 f"Epoch chọn: {best}. Số ảnh test: {len(predictions)}.", "",
                 "Loss là của train; Macro-F1 theo epoch là của validation. "
                 "Confusion matrix và các hình còn lại dùng tập test.", ""]
        for name, title in zip(FIGURES, FIGURE_TITLES):
            lines.extend([f"## {title}", "", f"![{title}]({name})", ""])
        (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
        summary.append(f"| [{model}]({model}/README.md) | {best} | {len(FIGURES)} |")
        print(f"{model}: {len(FIGURES)} images")
    summary.extend(["", "Hai mô hình MobileNet V3 Small và YOLOv8n thuộc lượt "
                    "huấn luyện sau, cùng bộ chia ảnh nhưng khác giao thức với 6 mô hình trước.", ""])
    (OUTPUT / "README.md").write_text("\n".join(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
