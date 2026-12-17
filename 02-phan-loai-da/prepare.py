"""Validate the completed 80/10/10 runs and export an offline comparison."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from datetime import datetime

import numpy as np
from sklearn import metrics as sk

HERE = Path(__file__).resolve().parent
SKIN = HERE / "SkinCancerViT"
SUITE = SKIN / "results/benchmark_801010"
SPLITS = SKIN / "data/original_801010"
WEB = HERE / "web"
NAMES = {
    "vit_b_16": "ViT-B/16", "swin_t": "Swin-T", "resnet50": "ResNet-50",
    "convnextv2_tiny": "ConvNeXt V2-Tiny", "efficientnet_b0": "EfficientNet-B0",
    "legacy_efficientnet_b0": "EfficientNet-B0 (legacy)", "efficientnet_v2_l": "EfficientNetV2-L",
    "densenet121": "DenseNet-121", "mobilenetv4_conv_small": "MobileNetV4-Conv-Small",
    "mobilenet_v3_small": "MobileNetV3-Small", "yolo26n_cls": "YOLO26n-cls",
    "yolo11n_cls": "YOLO11n-cls", "yolov8n_cls": "YOLOv8n-cls",
}
FIELDS = {
    "Accuracy": "accuracy", "Macro-F1": "macro_f1", "Precision (macro)": "macro_precision",
    "Recall (macro)": "macro_recall", "Specificity (macro)": "macro_specificity",
    "F1 (weighted)": "weighted_f1", "ROC-AUC (macro)": "macro_auc_ovr",
    "PR-AUC (macro)": "macro_pr_auc", "AP (macro)": "macro_average_precision",
}
CONDITIONS = {"before": 0, "after": 80}
# Keep the same illustrations across reports. First is the akiec/bkl example.
SAMPLES = ["ISIC_" + n for n in "0024539 0024511 0024360 0024408 0027488 0024449 0024335 0025250 0024710".split()]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(valid, message):
    if not valid:
        raise ValueError(message)


def check_scores(probs, targets, predicted, matrix, result):
    # Match the training code's per-class one-vs-rest evaluation.
    check(np.all(np.isfinite(probs)) and np.all((probs >= 0) & (probs <= 1))
          and np.allclose(probs.sum(axis=1), 1, atol=2e-6), "Invalid probabilities")
    check(np.array_equal(probs.argmax(axis=1), predicted), "Prediction differs from argmax")
    check(np.array_equal(sk.confusion_matrix(targets, predicted), matrix), "Confusion matrix mismatch")
    counts = matrix.sum(axis=1)
    tp = matrix.diagonal()
    fp = matrix.sum(axis=0) - tp
    precision, recall, f1, _ = sk.precision_recall_fscore_support(targets, predicted, zero_division=0)
    values = [tp.sum() / len(targets), f1.mean(), precision.mean(), recall.mean(),
              (1 - fp / (len(targets) - counts)).mean(), np.average(f1, weights=counts)]
    roc, pr, ap = [], [], []
    for i, score in enumerate(probs.T):
        positive = targets == i
        roc.append(sk.roc_curve(positive, score)[:2])
        p, r, _ = sk.precision_recall_curve(positive, score)
        pr.append((r, p))
        ap.append(sk.average_precision_score(positive, score))
    values.extend([np.mean([sk.auc(*curve) for curve in group]) for group in (roc, pr)])
    values.append(np.mean(ap))
    for field, value in zip(FIELDS.values(), values):
        check(abs(result[field] - value) < 1e-6, (result["model"], field, result[field], value))
    return dict(roc=roc, pr=pr, f1=f1, matrix=matrix)


def export(folder):
    status = load(SUITE / "status.json")
    summary = rows(SUITE / "summary.csv")
    check(not status["failed"] and not status["running"] and status["active"] is None and
          status["completed"] == status["total"] == len(summary) == 2 * len(NAMES), "Incomplete queue")
    by_job = {(int(row["freeze_percent"]), row["model"]): row for row in summary}
    timestamp = datetime.strptime(status["updated"], "%a %b %d %H:%M:%S %Y").strftime("%d/%m/%Y %H:%M")
    docs = folder / "docs"
    for sub in ["docs", "samples", "figures"]:
        (folder / sub).mkdir()
    split_info, split_hashes = {}, {}
    seen = {key: set() for key in ["image_id", "lesion_id", "sha256"]}
    for split, count in [("train", 8020), ("validation", 1005), ("test", 990)]:
        source = SPLITS / f"{split}.csv"
        part = rows(source)
        check(len(part) == count and len({r["image_id"] for r in part}) == count, split)
        for key, used in seen.items():
            keys = {r[key] for r in part}
            check(used.isdisjoint(keys), f"{key} leaks into {split}")
            used.update(keys)
        split_hashes[split] = digest(source)
        split_info[split] = dict(images=count, classes=Counter(r["dx"] for r in part))
    meta = {r["image_id"]: r for r in part}
    labels = sorted(split_info["test"]["classes"])
    test_keys = {(r["image_id"], r["lesion_id"], r["dx"]) for r in part}
    samples = {}
    for image_id in SAMPLES:
        item = meta[image_id]
        photo = SKIN / "data/archive (2)" / Path(item["image_path"]).parent.name / (image_id + ".jpg")
        check(digest(photo) == item["sha256"], image_id)
        shutil.copyfile(photo, folder / "samples" / photo.name)
        samples[image_id] = dict(id=image_id, label=item["dx"], predictions={c: {} for c in CONDITIONS})
    models, matrices, plots, history_rows = [], {}, {}, []
    fingerprints = set()
    details = {}
    for condition, percent in CONDITIONS.items():
        matrices[condition], plots[condition], details[condition] = {}, {}, {}
        for model, name in NAMES.items():
            job = by_job[percent, model]
            matches = list((SUITE / f"freeze_{percent}" / model).glob(f"run_*/{model}/seed_42/metrics.json"))
            check(len(matches) == 1, f"Ambiguous completed run for {name}, {percent}%")
            file = matches[0]
            base = file.parent
            run = base.parents[1]
            protocol = load(run / "protocol.json")
            fingerprints.add(protocol["split_fingerprint"])
            result = load(file)
            check(result["model"] == model and result["seed"] == 42 and result["test_images"] == 990 and
                  protocol["labels"] == labels and not protocol["smoke"] and
                  protocol["batch_size"] * protocol["gradient_accumulation"] == 16 and
                  abs(result.get("freeze_ratio", 0) - percent / 100) < 1e-6, str(file))
            for field in ("accuracy", "macro_f1", "macro_auc_ovr", "best_epoch", "completed_epochs", "validation_macro_f1"):
                check(float(job[field]) == result[field], (name, field))
            for split, expected in split_hashes.items():
                snapshot = run / "data" / f"{split}.csv"
                if digest(snapshot) != expected:
                    check(rows(snapshot) == rows(SPLITS / snapshot.name), f"Different split: {snapshot}")
            pred = rows(base / "predictions.csv")
            check(len(pred) == 990 and {(r["image_id"], r["lesion_id"], r["dx"]) for r in pred} == test_keys,
                  f"Test IDs or labels differ: {base}")
            probs = np.array([[float(r["prob_" + label]) for label in labels] for r in pred], dtype=np.float32)
            targets, predicted = (np.array([labels.index(r[key]) for r in pred]) for key in ("dx", "predicted_dx"))
            raw_matrix = rows(base / "confusion_matrix.csv")
            check([r["true_dx"] for r in raw_matrix] == labels, "Matrix labels")
            matrix = np.array([[int(r[k]) for k in labels] for r in raw_matrix])
            matrices[condition][name] = [dict(true_class=r["true_dx"], **{k: int(r[k]) for k in labels}) for r in raw_matrix]
            hist = rows(base / "history.csv")
            best = max(hist, key=lambda r: float(r["macro_f1"]))
            check(len(hist) == result["completed_epochs"] and int(best["epoch"]) == result["best_epoch"]
                  and abs(float(best["macro_f1"]) - result["validation_macro_f1"]) < 1e-8, f"History: {base}")
            for entry in hist:
                history_rows.append(dict(model=name, freeze_percent=percent, epoch=entry["epoch"],
                                         train_loss=entry["train_loss"], validation_loss=entry["validation_loss"],
                                         validation_accuracy=entry["accuracy"], validation_macro_f1=entry["macro_f1"]))
            chart = check_scores(probs, targets, predicted, matrix, result)
            chart["history"] = [float(r["macro_f1"]) for r in hist]
            plots[condition][name] = chart
            for row in pred:
                if row["image_id"] in samples:
                    samples[row["image_id"]]["predictions"][condition][name] = dict(
                        label=row["predicted_dx"], probabilities=[float(row["prob_" + k]) for k in labels])
            info = dict(folder=base.relative_to(SUITE).as_posix(), predictions_sha256=digest(base/"predictions.csv"),
                        metrics_sha256=digest(file), batch_size=protocol["batch_size"],
                        accumulation=protocol["gradient_accumulation"], metrics=result)
            if percent:
                frozen = load(base / "freeze_verification.json")
                check(frozen["frozen_parameters_unchanged"] and frozen["initial_frozen_sha256"] == frozen["final_frozen_sha256"]
                      and frozen["frozen_parameters"] == round(.8 * frozen["backbone_parameters"]), name)
                info["freeze"] = {key: frozen[key] for key in ("backbone_parameters", "fraction_of_total",
                                  "initial_frozen_sha256", "final_frozen_sha256", "frozen_parameters_unchanged")}
            details[condition][name] = info
        dump(docs / f"skin-{condition}-provenance.json", dict(benchmark=SUITE.name, freeze_percent=percent, runs=details[condition]))
    check(len(fingerprints) == 1, "Different split fingerprints")
    for name in NAMES.values():
        parameters = details["before"][name]["metrics"]["parameters"]
        check(parameters == details["after"][name]["metrics"]["parameters"] and parameters > 0,
              f"Inconsistent parameter count: {name}")
        model = dict(model=name, parameters=parameters, n_test=len(meta))
        for condition in CONDITIONS:
            result = details[condition][name]["metrics"]
            for k in ("best_epoch", "completed_epochs", "validation_macro_f1", "train_seconds"):
                model[f"{k}_{condition}"] = result[k]
        for label, key in FIELDS.items():
            for c in CONDITIONS:
                model[f"{label}_{c}_percent"] = 100 * details[c][name]["metrics"][key]
            model[f"{label}_delta_pp"] = model[f"{label}_after_percent"] - model[f"{label}_before_percent"]
        models.append(model)
    verification = dict(benchmark=SUITE.name, completed_at=timestamp, runs=len(summary), seed=42,
                        shared_split_fingerprint=fingerprints.pop(), split_file_sha256=split_hashes, splits=split_info,
                        distinct_lesions=len(seen["lesion_id"]), same_test_ids_and_labels=True, cross_split_overlap=False,
                        verified_predictions=len(meta)*len(summary), verified_freeze_digests=len(NAMES),
                        recomputed_metrics=list(FIELDS), metric_tolerance=1e-6)
    dump(docs / "skin-verification.json", verification)
    write_csv(docs / "skin-comparison.csv", models)
    write_csv(docs / "skin-history.csv", history_rows)
    shutil.copyfile(SUITE / "summary.csv", docs / "skin-summary.csv")
    data = dict(models=models, matrices=matrices, labels=labels, samples=list(samples.values()),
                dataset=dict(splits=split_info), benchmark=SUITE.name, completedAt=timestamp)
    (folder / "data.js").write_text("window.SKIN_DATA=" + json.dumps(data, ensure_ascii=False, allow_nan=False,
                                   separators=(",", ":")) + ";\n", encoding="utf-8")
    print("Verified:", verification, flush=True)
    from figures import render_figures
    render_figures(folder / "figures", models, plots, labels, FIELDS)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        output = Path(tmp)
        export(output)
        shutil.copytree(output, WEB, dirs_exist_ok=True)
    print("Updated", WEB)
