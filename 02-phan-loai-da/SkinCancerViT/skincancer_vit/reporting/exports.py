"""Explicit multiclass metrics and publication-readable confusion matrices."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

REPORT_METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision (macro)",
    "recall_sensitivity": "Recall / Sensitivity (macro)",
    "specificity": "Specificity (macro, one-vs-rest)",
    "f1_score": "F1-score (weighted)",
    "macro_f1": "Macro-F1",
    "pr_auc": "PR-AUC (macro, trapezoidal)",
}


def export_metrics_csv(directory, metrics):
    """Export the requested test scores with explicit averaging and units."""
    rows = []
    for key, name in REPORT_METRICS.items():
        value = metrics[key]
        rows.append(
            {
                "metric": name,
                "value": value,
                "percent": None if value is None else 100 * value,
            }
        )
    pd.DataFrame(rows).to_csv(Path(directory) / "metrics.csv", index=False)


def add_diagnostic_metrics(targets, probabilities, labels, metrics, report, matrix):
    targets = np.asarray(targets)
    specificities, pr_aucs, aps = [], [], []
    for i, label in enumerate(labels):
        tp = int(matrix[i, i])
        fn = int(matrix[i].sum() - tp)
        fp = int(matrix[:, i].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        specificity = tn / (tn + fp) if tn + fp else None
        binary = targets == i
        pr_auc = ap = None
        if binary.any() and (~binary).any():
            precision, recall, _ = precision_recall_curve(binary, probabilities[:, i])
            pr_auc = float(auc(recall, precision))
            ap = float(average_precision_score(binary, probabilities[:, i]))
        report[label].update(
            sensitivity=report[label]["recall"],
            specificity=specificity,
            pr_auc=pr_auc,
            average_precision=ap,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
        )
        specificities.append(specificity)
        pr_aucs.append(pr_auc)
        aps.append(ap)

    def complete_mean(values):
        return float(np.mean(values)) if all(v is not None for v in values) else None

    metrics.update(
        macro_specificity=complete_mean(specificities),
        macro_pr_auc=complete_mean(pr_aucs),
        macro_average_precision=complete_mean(aps),
        # F1-score is support-weighted; Macro-F1 is separately reported.
        precision=metrics["macro_precision"],
        recall_sensitivity=metrics["macro_recall"],
        specificity=complete_mean(specificities),
        f1_score=metrics["weighted_f1"],
        pr_auc=complete_mean(pr_aucs),
    )


def export_figures(directory, labels, matrix, report, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    pd.DataFrame([{"class": label, **report[label]} for label in labels]).to_csv(
        directory / "per_class_metrics.csv", index=False
    )
    normalized = np.divide(
        matrix,
        matrix.sum(axis=1, keepdims=True),
        out=np.zeros_like(matrix, dtype=float),
        where=matrix.sum(axis=1, keepdims=True) != 0,
    )
    pd.DataFrame(normalized, index=labels, columns=labels).rename_axis(
        "true_dx"
    ).to_csv(directory / "confusion_matrix_normalized.csv")
    for values, filename, suffix in (
        (matrix, "confusion_matrix.png", "counts"),
        (normalized, "confusion_matrix_normalized.png", "row percentages"),
    ):
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        heatmap = ax.imshow(
            values, cmap="Blues", vmin=0, vmax=1 if suffix != "counts" else None
        )
        fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(len(labels)),
            yticks=np.arange(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted class",
            ylabel="True class",
            title=f"{title}\nTest confusion matrix ({suffix})",
        )
        for row in range(len(labels)):
            for col in range(len(labels)):
                value = values[row, col]
                text = str(int(value)) if suffix == "counts" else f"{value:.1%}"
                ax.text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    color="white" if value > values.max() / 2 else "black",
                    fontsize=10,
                )
        fig.savefig(directory / filename, dpi=180)
        plt.close(fig)
    definitions = {
        "accuracy": "Overall fraction of correctly classified test images",
        "precision": "Unweighted mean of per-class precisions (macro)",
        "recall_sensitivity": "Unweighted mean of per-class recalls (macro)",
        "specificity": "Unweighted mean TN/(TN+FP), one class versus all other classes",
        "f1_score": "Support-weighted average of per-class F1 scores",
        "macro_f1": "Unweighted mean of per-class F1 scores",
        "pr_auc": "Macro one-versus-rest area under precision-recall curve; trapezoidal integration",
        "macro_average_precision": "Separate step-weighted AP; not interchangeable with trapezoidal PR-AUC",
        "missing_class": "AUC and macro-specificity are null if any component is undefined",
        "units": "All scalar scores are fractions in [0,1]; multiply by 100 for percentages",
        "confusion_matrix": "Rows are true labels, columns are predicted labels",
    }
    (directory / "metric_definitions.json").write_text(
        json.dumps(definitions, indent=2), encoding="utf-8"
    )
