import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

from skincancer_vit.reporting.exports import add_diagnostic_metrics


def calculate_metrics(targets, probabilities, labels):
    predicted = probabilities.argmax(1)
    ids = list(range(len(labels)))
    metrics = {
        "accuracy": float(accuracy_score(targets, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predicted)),
        "macro_precision": float(
            precision_score(
                targets, predicted, labels=ids, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                targets, predicted, labels=ids, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(targets, predicted, labels=ids, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                targets, predicted, labels=ids, average="weighted", zero_division=0
            )
        ),
        "macro_auc_ovr": None,
    }
    # An absent class makes its one-vs-rest AUC undefined.
    if set(targets) == set(ids):
        metrics["macro_auc_ovr"] = float(
            np.mean(
                [
                    roc_auc_score(np.asarray(targets) == i, probabilities[:, i])
                    for i in ids
                ]
            )
        )
    report = classification_report(
        targets,
        predicted,
        labels=ids,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predicted, labels=ids)
    add_diagnostic_metrics(targets, probabilities, labels, metrics, report, matrix)
    return metrics, report, matrix


@torch.inference_mode()
def predict(model, loader, device, return_loss=False):
    model.eval()
    targets, probabilities = [], []
    loss_sum = 0.0
    for images, labels in loader:
        logits = model(images.to(device))
        if return_loss:
            loss_sum += nn.functional.cross_entropy(
                logits.float(), labels.to(device), reduction="sum"
            ).item()
        probabilities.append(logits.float().softmax(1).cpu().numpy())
        targets.extend(labels.tolist())
    result = np.asarray(targets), np.concatenate(probabilities)
    return (*result, loss_sum / len(targets)) if return_loss else result
