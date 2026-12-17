import pandas as pd
import torch

from skincancer_vit.reporting.exports import export_figures
from skincancer_vit.reporting.files import save_json
from skincancer_vit.reporting.metrics import calculate_metrics, predict


def evaluate_best(model, loader, device, labels, frame, directory, name):
    checkpoint = torch.load(
        directory / "best.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    targets, probabilities = predict(model, loader, device)
    metrics, report, matrix = calculate_metrics(targets, probabilities, labels)
    predictions = frame[["image_id", "lesion_id", "dx"]].copy()
    predictions["predicted_dx"] = [labels[i] for i in probabilities.argmax(1)]
    for i, label in enumerate(labels):
        predictions[f"prob_{label}"] = probabilities[:, i]
    predictions.to_csv(directory / "predictions.csv", index=False)
    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("true_dx").to_csv(
        directory / "confusion_matrix.csv"
    )
    save_json(directory / "classification_report.json", report)
    export_figures(directory, labels, matrix, report, name)
    return metrics, len(targets)
