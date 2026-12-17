"""Prepare model folders and optionally cache papers/weights; never train."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from skincancer_vit.benchmark_models import DEFAULT_MODELS, build_model, weight_name

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "benchmark30"


def prepare_folders(papers):
    for paper in papers:
        model = paper["model"]
        directory = EXPERIMENT / model
        directory.mkdir(parents=True, exist_ok=True)
        url = f"https://arxiv.org/abs/{paper['arxiv']}"
        group = "cũ" if paper["group"] == "old" else "mới"
        readme = f"""# {paper["display_name"]} — 30 epoch

Nhóm **{group}**, năm {paper["year"]}. {paper["role"]}

## Bài báo

**{paper["title"]}**  
{paper["authors"]}. {paper["venue"]}.

[Nguồn chính thức]({url}) · [PDF trực tuyến](https://arxiv.org/pdf/{paper["arxiv"]}) · [BibTeX](reference.bib)

`paper.url` mở PDF trên mạng. `paper.pdf` chỉ xuất hiện sau khi chạy lệnh tải
trong hướng dẫn chung; hiện chưa xác nhận đã tải PDF/trọng số trên máy.

Đây là bài báo nền tảng của mô hình, không phải kết quả thực nghiệm HAM10000.
Thí nghiệm fine-tune bằng cấu hình chung, không tái lập toàn bộ recipe của bài báo.

## Chạy tối nay

Mở PowerShell tại thư mục này và chạy `.\\run.ps1`.
Hoặc từ `D:\\SkinCancerViT`:

```powershell
.\\experiments\\benchmark30\\{model}\\run.ps1
```

Mặc định 30 epoch, seed 42, batch 4, tích lũy 4 bước; CUDA nếu có.
Checkpoint pretrained: `{weight_name(model, True)}`.
Ảnh dùng chung: 8.020 train / 1.005 validation / 990 test.
Chỉ chạy một mô hình tại một thời điểm trên GPU này.

## Kết quả sau khi chạy

Thư mục `seed_42/` được tạo khi bắt đầu train:

- `best.pt`: model có Macro-F1 validation tốt nhất trong 30 epoch.
- `history.csv`: chỉ số từng epoch và số lần cập nhật trọng số.
- `metrics.json`: chỉ số test cuối cùng, số tham số, thời gian train.
- `classification_report.json`: Precision/Recall/F1 của từng lớp.
- `confusion_matrix.csv`: hàng nhãn thật, cột nhãn dự đoán.
- `predictions.csv`: nhãn và xác suất từng ảnh test.

Bảng chung: `../comparison.csv`. Chưa có kết quả chất lượng trước khi train.
Lệnh bỏ qua lượt đã hoàn tất. Lượt dở dang chưa hỗ trợ resume; dùng
`--output-dir results/{model}_retry` để chạy lại vào thư mục mới.
"""
        (directory / "README.md").write_text(readme, encoding="utf-8")
        (directory / "paper.url").write_text(
            f"[InternetShortcut]\nURL=https://arxiv.org/pdf/{paper['arxiv']}\n",
            encoding="utf-8",
        )
        launcher = f"""$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\\..\\..')).Path
& "$ProjectRoot\\benchmark.ps1" --models {model} --epochs 30 --skip-completed @args
"""
        (directory / "run.ps1").write_text(launcher, encoding="utf-8")
        entry_type = "article" if model == "yolo26n_cls" else "inproceedings"
        venue_field = "journal" if entry_type == "article" else "booktitle"
        bib = (
            f"@{entry_type}{{{model}_{paper['year']},\n"
            f"  title = {{{paper['title']}}},\n"
            f"  author = {{{paper['bib_authors']}}},\n"
            f"  year = {{{paper['year']}}},\n"
            f"  {venue_field} = {{{paper['venue']}}},\n"
            f"  eprint = {{{paper['arxiv']}}},\n"
            "  archivePrefix = {arXiv},\n"
            f"  url = {{{url}}}\n"
            "}\n"
        )
        (directory / "reference.bib").write_text(bib, encoding="utf-8")


def download_paper(paper):
    destination = EXPERIMENT / paper["model"] / "paper.pdf"
    if destination.exists():
        content = destination.read_bytes()
    else:
        request = Request(
            f"https://arxiv.org/pdf/{paper['arxiv']}",
            headers={"User-Agent": "HAM10000-research-paper-preparation/1.0"},
        )
        with urlopen(request, timeout=120) as response:
            content = response.read()
        if not content.startswith(b"%PDF-"):
            raise ValueError(f"Expected a PDF for {paper['model']}")
        destination.write_bytes(content)
    if not content.startswith(b"%PDF-") or len(content) < 10000:
        raise ValueError(f"Invalid PDF at {destination}")
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-papers", action="store_true")
    parser.add_argument("--download-weights", action="store_true")
    args = parser.parse_args()
    papers = json.loads((EXPERIMENT / "papers.json").read_text(encoding="utf-8"))
    if [paper["model"] for paper in papers] != list(DEFAULT_MODELS):
        raise ValueError("Paper manifest must match the six default models in order")
    prepare_folders(papers)
    status_path = EXPERIMENT / "preparation_status.json"
    status = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.exists()
        else {}
    )
    torch.hub.set_dir(str(ROOT / ".cache" / "torch"))
    torch.set_num_threads(4)
    for paper in papers:
        name = paper["model"]
        entry = status.setdefault(name, {})
        if args.download_papers:
            entry["paper"] = download_paper(paper)
            print(f"PDF ready: {name}", flush=True)
        if args.download_weights:
            print(f"Preparing pretrained weights: {name}", flush=True)
            network = build_model(name, 7, pretrained=True)
            network.eval()
            with torch.inference_mode():
                output = network(torch.zeros(1, 3, 224, 224))
            if output.shape != (1, 7) or not torch.isfinite(output).all():
                raise ValueError(f"Invalid forward pass for {name}")
            entry["weights"] = weight_name(name, True)
            entry["pretrained_forward_shape"] = list(output.shape)
            entry["trainable_parameters"] = sum(
                p.numel() for p in network.parameters() if p.requires_grad
            )
            if not entry["trainable_parameters"]:
                raise ValueError(f"All parameters frozen for {name}")
            del network
            gc.collect()
            print(f"Pretrained forward check passed: {name}", flush=True)
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("Prepared folders; no training was started.", flush=True)


if __name__ == "__main__":
    main()
