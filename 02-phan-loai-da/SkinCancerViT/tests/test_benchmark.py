import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from skincancer_vit.benchmark import (
    calculate_metrics,
    load_splits,
    split_fingerprint,
    train_epoch,
    TrainingDeadline,
    update_early_stopping,
)
from skincancer_vit.benchmark_models import YOLOLogits
from skincancer_vit.evaluation import export_figures, export_metrics_csv


class BenchmarkTests(unittest.TestCase):
    def test_early_stopping_requires_meaningful_macro_f1_gain(self):
        reference, stale = -1.0, 0
        for score, expected_stale in [(0.5, 0), (0.501, 1), (0.499, 2), (0.503, 0)]:
            reference, stale = update_early_stopping(score, reference, stale, 0.002)
            self.assertEqual(stale, expected_stale)
        self.assertEqual(reference, 0.503)

    def test_export_preserves_scores_labels_and_matrix_orientation(self):
        targets = np.array([0, 0, 0, 1])
        probabilities = np.array([[0.9, 0.1]] * 4)
        labels = ["a", "b"]
        metrics, report, matrix = calculate_metrics(targets, probabilities, labels)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            export_metrics_csv(directory, metrics)
            export_figures(directory, labels, matrix, report, "Test")
            scores = pd.read_csv(directory / "metrics.csv").set_index("metric")
            self.assertEqual(len(scores), 7)
            self.assertEqual(scores.loc["Accuracy", "percent"], 75)
            self.assertAlmostEqual(scores.loc["F1-score (weighted)", "value"], 9 / 14)
            self.assertAlmostEqual(scores.loc["Macro-F1", "value"], 3 / 7)
            normalized = pd.read_csv(directory / "confusion_matrix_normalized.csv", index_col=0)
            self.assertEqual(normalized.index.tolist(), labels)
            self.assertEqual(normalized.columns.tolist(), labels)
            np.testing.assert_array_equal(normalized.to_numpy(), [[1, 0], [1, 0]])
            for name in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
                with Image.open(directory / name) as figure:
                    figure.verify()
            per_class = pd.read_csv(directory / "per_class_metrics.csv").set_index("class")
            self.assertEqual(per_class.loc["a", "specificity"], 0)
            self.assertEqual(per_class.loc["b", "sensitivity"], 0)

    def test_csv_keeps_undefined_pr_auc_empty(self):
        metrics, _, _ = calculate_metrics(
            np.array([0]), np.array([[0.8, 0.2]]), ["a", "b"]
        )
        with tempfile.TemporaryDirectory() as temporary:
            export_metrics_csv(temporary, metrics)
            scores = pd.read_csv(Path(temporary) / "metrics.csv").set_index("metric")
            self.assertTrue(pd.isna(scores.loc["PR-AUC (macro, trapezoidal)", "value"]))
            self.assertTrue(pd.isna(scores.loc["PR-AUC (macro, trapezoidal)", "percent"]))

    def test_deadline_stops_before_any_model_update(self):
        model = torch.nn.Linear(3, 2)
        original = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loader = DataLoader(TensorDataset(torch.ones(2, 3), torch.tensor([0, 1])), batch_size=2)
        with self.assertRaises(TrainingDeadline):
            train_epoch(model, loader, optimizer, torch.amp.GradScaler("cuda", enabled=False),
                        torch.device("cpu"), 1, torch.ones(2), deadline=0)
        for key, value in original.items():
            torch.testing.assert_close(value, model.state_dict()[key])

    def test_imbalanced_predictions_do_not_hide_poor_minority_recall(self):
        targets = np.array([0, 0, 0, 1])
        probabilities = np.array([[0.9, 0.1]] * 4)
        metrics, report, matrix = calculate_metrics(targets, probabilities, ["a", "b"])
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 3 / 7)
        self.assertEqual(metrics["macro_auc_ovr"], 0.5)
        self.assertEqual(report["b"]["recall"], 0)
        self.assertEqual(matrix.tolist(), [[3, 0], [1, 0]])
        self.assertEqual(metrics["macro_specificity"], 0.5)
        self.assertEqual(report["a"]["specificity"], 0)
        self.assertEqual(report["b"]["specificity"], 1)
        self.assertEqual(report["a"]["fp"], 1)
        self.assertAlmostEqual(metrics["weighted_f1"], 9 / 14)
        self.assertEqual(metrics["macro_average_precision"], 0.5)
        self.assertEqual(metrics["macro_pr_auc"], 0.75)

    def test_perfect_multiclass_diagnostic_metrics(self):
        targets = np.array([0, 0, 1, 2])
        probabilities = np.eye(3)[targets]
        metrics, report, _ = calculate_metrics(targets, probabilities, ["a", "b", "c"])
        for key in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "macro_f1", "pr_auc", "macro_average_precision"):
            self.assertEqual(metrics[key], 1.0)
        self.assertEqual(report["a"]["tn"], 2)

    def test_auc_is_absent_when_a_test_class_is_missing(self):
        metrics, _, matrix = calculate_metrics(
            np.array([0]), np.array([[0.8, 0.2]]), ["a", "b"]
        )
        self.assertIsNone(metrics["macro_auc_ovr"])
        self.assertIsNone(metrics["macro_pr_auc"])
        self.assertIsNone(metrics["macro_specificity"])
        self.assertEqual(matrix.shape, (2, 2))

    def test_last_partial_accumulation_group_matches_full_batch(self):
        torch.manual_seed(1)
        images, labels = torch.randn(5, 3), torch.tensor([0, 1, 0, 1, 0])
        initial = torch.nn.Linear(3, 2)
        results = []
        for batch_size, accumulation in [(2, 4), (5, 1)]:
            model = copy.deepcopy(initial)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size)
            train_epoch(
                model,
                loader,
                optimizer,
                torch.amp.GradScaler("cuda", enabled=False),
                torch.device("cpu"),
                accumulation,
                torch.tensor([0.7, 1.3]),
            )
            results.append(model)
        for left, right in zip(results[0].parameters(), results[1].parameters()):
            torch.testing.assert_close(left, right)

    def test_yolo_eval_returns_logits_not_probabilities(self):
        class FakeYOLO(torch.nn.Module):
            def forward(self, inputs):
                return inputs if self.training else (inputs.softmax(1), inputs)

        model = YOLOLogits(FakeYOLO())
        logits = torch.tensor([[2.0, -1.0]])
        torch.testing.assert_close(model(logits), logits)
        model.eval()
        torch.testing.assert_close(model(logits), logits)

    def test_split_loader_rejects_shared_lesion_and_fingerprint_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.jpg"
            Image.new("RGB", (8, 8)).save(image)
            for name in ["train", "validation", "test"]:
                pd.DataFrame(
                    [
                        {
                            "image_id": f"{name}_{label}",
                            "lesion_id": f"{name}_{label}",
                            "dx": label,
                            "image_path": str(image),
                        }
                        for label in ["a", "b"]
                    ]
                ).to_csv(root / f"{name}.csv", index=False)
            splits, labels = load_splits(root)
            self.assertEqual(labels, ["a", "b"])
            original = split_fingerprint(splits)
            splits["test"].loc[0, "lesion_id"] = "train_a"
            self.assertNotEqual(original, split_fingerprint(splits))
            splits["test"].to_csv(root / "test.csv", index=False)
            with self.assertRaisesRegex(ValueError, "leakage"):
                load_splits(root)


if __name__ == "__main__":
    unittest.main()
