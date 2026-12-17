import json
from pathlib import Path

import pandas as pd

from skincancer_vit.reporting.exports import REPORT_METRICS


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def summarize(output):
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(output).glob("*/seed_*/metrics.json"))
    ]
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(output) / "comparison.csv", index=False)
    # Keep training status beside the scores so smoke/partial runs remain visible.
    identifiers = ["model", "seed", "status", "requested_epochs", "completed_epochs"]
    presentation = frame.reindex(columns=identifiers + list(REPORT_METRICS)).copy()
    for key in REPORT_METRICS:
        presentation[key] = pd.to_numeric(presentation[key], errors="coerce") * 100
    presentation.rename(
        columns={key: f"{label} (%)" for key, label in REPORT_METRICS.items()}
    ).to_csv(Path(output) / "comparison_metrics.csv", index=False)
    columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_auc_ovr",
        "weighted_f1",
        "macro_specificity",
        "macro_pr_auc",
        "macro_average_precision",
        "train_seconds",
    ]
    summary = frame.groupby(["protocol", "status", "model"])[columns].agg(
        ["mean", "std", "count"]
    )
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(Path(output) / "comparison_summary.csv")
