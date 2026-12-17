"""Sequential bounded overnight runs, with separate logs and explicit completion status."""

import argparse
import csv
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORDER = ["mobilenetv4_conv_small", "yolo26n_cls", "efficientnet_b0", "resnet50", "convnextv2_tiny", "vit_b_16"]


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def export_summary(output, state):
    metrics = []
    for name in ORDER:
        path = output / name / "seed_42" / "metrics.json"
        if path.exists():
            metrics.append(json.loads(path.read_text(encoding="utf-8")))
    columns = ["model", "status", "completed_epochs", "requested_epochs", "best_epoch",
               "accuracy", "precision", "recall_sensitivity", "specificity", "f1_score",
               "macro_f1", "pr_auc", "macro_average_precision", "train_seconds", "test_images"]
    if metrics:
        with (output / "requested_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(metrics)
    lines = ["# Kết quả huấn luyện dataset 2", "",
             f"Trạng thái: {state['status']}. Hạn kết thúc: {state['finish_by']}.", "",
             "8.020 train / 1.005 validation / 990 test. Seed 42. Mục tiêu 30 epoch mỗi mô hình.",
             "Chọn checkpoint theo Macro-F1 validation; chỉ đánh giá test sau khi kết thúc lượt train.",
             "Các lượt time_limited chưa hoàn tất 30 epoch; không coi các lượt này là so sánh cùng số epoch.", "",
             "Precision, Recall/Sensitivity và Specificity là macro; F1-score là weighted-F1, Macro-F1 tách riêng.",
             "PR-AUC là trung bình one-vs-rest, tích phân hình thang; Average Precision được lưu riêng.",
             "Chỉ số trong CSV ở thang 0–1; bảng dưới hiển thị phần trăm.", "",
             "| Model | Trạng thái | Epoch hoàn tất | Accuracy | Precision | Recall | Specificity | F1 weighted | Macro-F1 | PR-AUC |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def percent(value):
        return "N/A" if value is None else f"{100 * value:.2f}"
    for row in metrics:
        scores = [percent(row.get(key)) for key in columns[5:12]]
        lines.append(f"| {row['model']} | {row['status']} | {row['completed_epochs']} | " + " | ".join(scores) + " |")
    for name in ORDER:
        info = state["models"].get(name, {"status": "pending"})
        lines.extend(["", f"## {name}", "", f"Trạng thái: {info['status']}."])
        if (output / name / "seed_42" / "metrics.json").exists():
            lines.extend([f"[Checkpoint tốt nhất]({name}/seed_42/best.pt)",
                          f"[Chỉ số từng lớp]({name}/seed_42/per_class_metrics.csv)",
                          f"![Confusion Matrix]({name}/seed_42/confusion_matrix.png)",
                          f"![Confusion Matrix phần trăm]({name}/seed_42/confusion_matrix_normalized.png)"])
        elif "error" in info:
            lines.append(info["error"])
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--finish-by", required=True, help="Timezone-aware ISO datetime")
    args = parser.parse_args()
    finish = datetime.fromisoformat(args.finish_by)
    if finish.tzinfo is None:
        parser.error("finish-by must include timezone")
    # Reserve five minutes for final reporting before the user's cutoff.
    deadline = finish.timestamp() - 300
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "overnight_status.json").exists():
        raise FileExistsError("Refusing to launch a duplicate overnight queue")
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    state = {"status": "running", "pid": os.getpid(), "finish_by": args.finish_by,
             "started_at": datetime.now().astimezone().isoformat(), "models": {}}
    write_json(output / "overnight_status.json", state)
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", HF_HOME=str(ROOT / ".cache/huggingface"),
               MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"), YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"))
    awake = False
    if os.name == "nt":
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    state["prevent_system_sleep"] = awake
    try:
        for index, name in enumerate(ORDER):
            remaining = deadline - time.time()
            if remaining < 300:
                state["models"][name] = {"status": "not_started_deadline"}
                continue
            # Every model gets a fair share of remaining wall time; unused time carries forward.
            allocation = remaining / (len(ORDER) - index)
            if allocation < 300:
                state["models"][name] = {"status": "not_started_deadline"}
                continue
            train_until = min(deadline - 180, time.time() + allocation - 180)
            cmd = [sys.executable, "-u", "-m", "skincancer_vit.benchmark", "--models", name,
                   "--split-dir", str(ROOT / "data/2/splits"), "--output-dir", str(output),
                   "--epochs", "30", "--batch-size", "4", "--gradient-accumulation", "4",
                   "--device", "cuda", "--train-until", str(train_until)]
            print(f"Starting {name}; training cutoff {datetime.fromtimestamp(train_until).astimezone().isoformat()}", flush=True)
            with (logs / f"{name}.log").open("w", encoding="utf-8") as handle:
                child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                state["models"][name] = {"status": "running", "pid": child.pid,
                                         "train_until": train_until, "allocated_seconds": allocation}
                write_json(output / "overnight_status.json", state)
                export_summary(output, state)
                while child.poll() is None:
                    if time.time() >= min(deadline, train_until + 180):
                        child.terminate()
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=15)
                        state["models"][name]["error"] = "Worker exceeded its evaluation reserve and was stopped; inspect checkpoint and log."
                        break
                    time.sleep(10)
                path = output / name / "seed_42" / "metrics.json"
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                    state["models"][name]["status"] = result["status"]
                    state["models"][name]["completed_epochs"] = result["completed_epochs"]
                else:
                    state["models"][name]["status"] = "failed"
                    state["models"][name].setdefault("error", f"Exit code {child.returncode}; see logs/{name}.log")
                state["models"][name]["finished_at"] = datetime.now().astimezone().isoformat()
                state["models"][name]["exit_code"] = child.returncode
                write_json(output / "overnight_status.json", state)
                export_summary(output, state)
        state["status"] = "finished" if all(v["status"] == "completed" for v in state["models"].values()) else "finished_with_limits_or_errors"
    except BaseException as exc:
        state["status"] = "supervisor_failed"
        state["error"] = str(exc)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        state["finished_at"] = datetime.now().astimezone().isoformat()
        write_json(output / "overnight_status.json", state)
        export_summary(output, state)
    print(f"Finished. Results: {output / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
