"""Tính lại chỉ số từ ma trận đã lưu. Không huấn luyện và không cần GPU."""

# SỬA Ở ĐÂY. Tên mô hình và nhãn phải giống trong bảng kết quả.
MO_HINH = "ViT-B/16"  # Ví dụ: "YOLO26n-cls", "ResNet-50", "ConvNeXt V2-Tiny"
NHAN = "mel"           # akiec, bcc, bkl, df, mel, nv, vasc
XEP_THEO = "Macro-F1"  # Hoặc "Accuracy", "Weighted-F1", "Recall", "F2"
PHIEN_BAN = "before"   # "before" = 0%, "after" = 80% backbone
TOP = 3                # Số mô hình cần in, từ 1 đến 13

import json
from pathlib import Path


def load_data():
    text = Path(__file__).with_name("web").joinpath("data.js").read_text(encoding="utf-8")
    return json.loads(text.split("=", 1)[1].strip().removesuffix(";"))


def ratio(a, b):
    return a / b if b else 0.0


def metrics(rows, labels, target):
    # Hàng = nhãn thật, cột = nhãn dự đoán.
    matrix = {row["true_class"]: {k: int(row[k]) for k in labels} for row in rows}
    total = sum(sum(row.values()) for row in matrix.values())
    correct = sum(matrix[k][k] for k in labels)
    per_class = {}
    for k in labels:
        tp = matrix[k][k]
        fn = sum(matrix[k].values()) - tp
        fp = sum(row[k] for row in matrix.values()) - tp
        per_class[k] = dict(TP=tp, FP=fp, FN=fn, support=tp+fn,
                            precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                            f1=ratio(2*tp, 2*tp+fp+fn),
                            f2=ratio(5*tp, 5*tp+fp+4*fn))
    macro = sum(c["f1"] for c in per_class.values()) / len(labels)
    weighted = sum(c["f1"] * c["support"] for c in per_class.values()) / total
    scores = {"Accuracy": correct / total, "Macro-F1": macro,
              "Weighted-F1": weighted, "Recall": per_class[target]["recall"],
              "F2": per_class[target]["f2"]}
    return scores, per_class[target], correct, total, matrix[target]


if __name__ == "__main__":
    data = load_data()
    labels, matrices = data["labels"], data["matrices"]
    if PHIEN_BAN not in matrices or NHAN not in labels:
        raise SystemExit(f"Chọn before/after và một nhãn trong {labels}.")
    models = matrices[PHIEN_BAN]
    if MO_HINH not in models or not 1 <= TOP <= len(models):
        raise SystemExit(f"TOP từ 1 đến {len(models)}. Chọn mô hình trong {list(models)}.")
    levels = {"before": "0%", "after": "80%"}
    for condition in levels:
        scores, c, correct, total, row = metrics(matrices[condition][MO_HINH], labels, NHAN)
        print(f"{MO_HINH} | đóng băng {levels[condition]} | {correct}/{total} ảnh đúng")
        print("  " + " | ".join(f"{key}: {scores[key]:.2%}" for key in ("Accuracy", "Macro-F1", "Weighted-F1")))
        print(f"  {NHAN}: TP={c['TP']} FP={c['FP']} FN={c['FN']} | Precision={c['precision']:.2%}"
              f" Recall={c['recall']:.2%} F1={c['f1']:.2%} F2={c['f2']:.2%}")
        print(f"  Nhãn thật {NHAN} → dự đoán: {row}")
    if XEP_THEO not in scores:
        raise SystemExit(f"Chọn XEP_THEO trong {list(scores)}.")
    ranking = [(name, metrics(rows, labels, NHAN)[0][XEP_THEO]) for name, rows in models.items()]
    ranking.sort(key=lambda item: item[1], reverse=True)
    metric = f"{XEP_THEO} {NHAN}" if XEP_THEO in ("Recall", "F2") else XEP_THEO
    print(f"Top {TOP} theo {metric} (đóng băng {levels[PHIEN_BAN]})")
    for name, score in ranking[:TOP]:
        print(f"  {name:25} {score:.2%}")
