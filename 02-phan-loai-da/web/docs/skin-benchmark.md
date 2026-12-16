# 6 bài báo, 3 mô hình cũ + 3 mô hình mới, mỗi mô hình 30 epoch

## Bộ mô hình đã chốt

| Nhóm | Mô hình | Năm | Bài báo gốc |
|---|---|---:|---|
| Cũ | ResNet50 | CVPR 2016 | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) |
| Cũ | EfficientNet-B0 | ICML 2019 | [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946) |
| Cũ | ViT-B/16 | ICLR 2021 | [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) |
| Mới | ConvNeXt V2-Tiny | CVPR 2023 | [ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders](https://arxiv.org/abs/2301.00808) |
| Mới | MobileNetV4-Conv-Small | ECCV 2024 | [MobileNetV4 -- Universal Models for the Mobile Ecosystem](https://arxiv.org/abs/2404.10518) |
| Mới | YOLO26n-cls | arXiv 2026 | [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/abs/2606.03748) |

“Cũ/mới” ở đây là 2016–2021 so với 2023–2026. YOLO26 có preprint chính thức
của tác giả Ultralytics công bố 02/06/2026; không gán bài YOLO 2016 cho YOLO26.
Đây là bài báo nền tảng kiến trúc, **không phải sáu bài cùng đánh giá HAM10000**.
Thí nghiệm chuyển giao học này dùng cấu hình chung, không tái lập toàn bộ
training recipe hoặc kết quả trong từng bài báo.

## Mỗi mô hình một thư mục

```text
experiments/benchmark30/
  resnet50/                  # cũ
  efficientnet_b0/           # cũ
  vit_b_16/                  # cũ
  convnextv2_tiny/           # mới
  mobilenetv4_conv_small/    # mới
  yolo26n_cls/               # mới
```

Trong mỗi thư mục có `README.md` (bài báo và hướng dẫn), `paper.url` (mở PDF
trên mạng), `reference.bib` (trích dẫn) và `run.ps1` (lệnh chạy 30 epoch).
`seed_42/` được tạo khi bạn bắt đầu train để lưu riêng kết quả mô hình.
Ảnh dùng chung trong `data/`, không nhân sáu lần dung lượng.

**Hiện chưa tải PDF và toàn bộ trọng số pretrained** vì yêu cầu tải chưa được
cấp quyền. Các liên kết bài báo đã sẵn sàng. Lần đầu chạy mô hình cần Internet
để tải trọng số. Lệnh tải sẵn ở cuối tài liệu; sau khi tải bài báo sẽ có thêm
`paper.pdf` trong mỗi thư mục.

## Tối về chạy

Mở PowerShell tại `D:\SkinCancerViT`. Chạy cả 6 lần lượt:

```powershell
.\run_benchmark30.ps1
```

Hoặc chạy riêng từng mô hình:

```powershell
.\experiments\benchmark30\resnet50\run.ps1
.\experiments\benchmark30\efficientnet_b0\run.ps1
.\experiments\benchmark30\vit_b_16\run.ps1
.\experiments\benchmark30\convnextv2_tiny\run.ps1
.\experiments\benchmark30\mobilenetv4_conv_small\run.ps1
.\experiments\benchmark30\yolo26n_cls\run.ps1
```

Bạn cũng có thể mở PowerShell ngay trong thư mục một mô hình rồi chạy `.\run.ps1`.
Chỉ chạy một lượt trên GPU 6 GB tại một thời điểm. Không tự lên lịch hay chạy
nền; các lệnh chỉ bắt đầu khi bạn gọi. Giữ máy thức và cắm nguồn khi train.

Mỗi mô hình chạy đủ 30 epoch, không early stopping; checkpoint đem test có
Macro-F1 validation cao nhất. Lệnh tự bỏ qua lượt đã hoàn tất (`--skip-completed`).
Lượt dở dang không bị ghi đè và chưa hỗ trợ resume; dùng thư mục mới để chạy lại:

```powershell
.\experiments\benchmark30\yolo26n_cls\run.ps1 --output-dir results/yolo26_retry
```

Nếu cần giảm VRAM, chạy cả bộ với cấu hình batch mới trong thư mục khác:

```powershell
.\run_benchmark30.ps1 --batch-size 2 --gradient-accumulation 8 --output-dir results/benchmark30_batch2
```

## Ghi và so sánh kết quả

Trong `experiments/benchmark30/`, `comparison.csv` có một dòng cho mỗi mô hình
và seed hoàn tất; `comparison_summary.csv` tổng hợp mean/std khi có nhiều seed.
Chỉ xuất bảng khi có kết quả thật. `protocol.json` ghi cấu hình, thư viện, GPU
và mã kiểm tra bộ chia; `data/` lưu danh sách ảnh mỗi tập.

Trong `<model>/seed_42/`:

| File | Nội dung |
|---|---|
| `best.pt` | Trọng số tốt nhất, tên model, thứ tự nhãn, epoch và seed |
| `history.csv` | Loss train và chỉ số validation từng epoch, số lần cập nhật trọng số |
| `metrics.json` | Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, Weighted-F1, Macro-AUC OvR, số tham số và thời gian train |
| `classification_report.json` | Precision/Recall/F1/support từng lớp; lấy recall mel tại đây |
| `confusion_matrix.csv` | Hàng = nhãn thật, cột = nhãn dự đoán |
| `predictions.csv` | Nhãn và xác suất 7 lớp cho từng ảnh test |
| `failure.json` | Nguyên nhân nếu lượt chạy thất bại |

Chỉ số CSV nằm trong khoảng 0–1; nhân 100 để trình bày %. Ưu tiên Macro-F1,
Balanced Accuracy và recall từng lớp vì các lớp mất cân bằng. Thời gian train
bao gồm validation và lưu checkpoint, không phải tốc độ suy luận. Không lấy
kết quả trong bài báo hay số liệu smoke làm kết quả thực nghiệm của dự án.

## Cấu hình so sánh chung

- HAM10000: 10.015 ảnh, 7.470 tổn thương, 7 nhãn akiec/bcc/bkl/df/mel/nv/vasc.
- Dùng lại bộ chia seed 42: 8.020 train / 1.005 validation / 990 test từ
  `results/ham10000/data/`. Kiểm tra không trùng lesion_id/image_id giữa các tập.
  Không có patient_id nên chưa khẳng định độc lập theo bệnh nhân.
- Tất cả chỉ dùng ảnh RGB 224×224; resize toàn ảnh, lật ngang/dọc khi train.
  Chuẩn hóa ImageNet cho Torchvision/timm, [0,1] cho YOLO26-cls.
- Pretrained có sẵn, thay đầu phân loại thành 7 nhãn, fine-tune toàn bộ mạng.
  AdamW, learning rate 1e-4, weight decay 1e-4, cosine decay, **30 epoch**,
  batch 4, tích lũy 4 bước, gradient clipping 1, AMP trên CUDA. Máy RTX 4050
  dùng BF16 để tránh tràn gradient; GPU không hỗ trợ BF16 dùng FP16 + GradScaler.
- Cross-entropy với trọng số nghịch đảo tần suất tập train. BatchNorm nhìn batch
  vật lý 4; tích lũy gradient không biến batch BatchNorm thành 16.
- Chọn checkpoint bằng Macro-F1 validation, đánh giá test sau khi train.
  Không tuning learning rate hoặc chọn epoch bằng test.
- Các checkpoint có recipe pretrained khác nhau; ConvNeXt V2 có pretrain FCMAE.
  Đây là so sánh mô hình pretrained thực dụng, không cô lập ảnh hưởng kiến trúc.
- ViT-B/16 ở đây chỉ dùng ảnh, khác SkinCancerViT hiện có thêm tuổi/vị trí.
  Kết quả đa phương thức cần trình bày riêng.

## Chuẩn bị và kiểm tra

Đã cài PyTorch 2.7.1 + CUDA 11.8, torchvision 0.22.1,
Ultralytics 8.4.0 (hỗ trợ YOLO26) và timm 1.0.20.
Dựng lại thư viện, tải sẵn bài báo/trọng số, kiểm tra bộ chia mà không train:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-benchmark.txt
.\.venv\Scripts\python.exe -m skincancer_vit.prepare_benchmark30 --download-papers --download-weights
.\run_benchmark30.ps1 --prepare-only
```

Lệnh chuẩn bị chỉ tải PDF/trọng số và kiểm tra forward. Trọng số lưu tại
`.cache/torch/`, `.cache/huggingface/hub/` và `.cache/ultralytics/`.
`preparation_status.json` ghi riêng tài nguyên thực sự đã kiểm tra.

Smoke tách riêng, 1 epoch, khởi tạo ngẫu nhiên, 14/7/7 ảnh:

```powershell
.\benchmark.ps1 --smoke --output-dir results/benchmark30_my_smoke
```

Smoke không đại diện chất lượng mô hình. Nếu muốn 3 seed để báo cáo mean ± std:

```powershell
.\run_benchmark30.ps1 --seeds 42 52 62 --output-dir results/benchmark30_3seeds
```

Giữ nguyên bộ chia khi đổi seed huấn luyện. Std để trống khi chỉ có một seed;
std giữa các seed không phải khoảng tin cậy hay cross-validation.

## Trạng thái bàn giao

Đã kiểm tra thành công cả 6 mô hình bằng smoke trên GPU (khởi tạo ngẫu nhiên),
bao gồm cập nhật trọng số, lưu checkpoint và xuất kết quả. Đã kiểm tra lệnh
chạy từ thư mục riêng và cấu hình đầy đủ 30 epoch. 8 kiểm thử tự động đã đạt.
Chi tiết tại `reports/benchmark30_validation.json`; số liệu smoke nằm riêng ở
`results/benchmark30_smoke_bf16/`. Chưa chạy huấn luyện đầy đủ và chưa kiểm tra
đường tải/nạp trọng số pretrained qua mạng.
