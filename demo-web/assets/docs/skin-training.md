# Huấn luyện với dữ liệu HAM10000 tại máy

Ảnh và `HAM10000_metadata.csv` được đọc trực tiếp từ `data/archive (2)/`.
Không cần tải lại bộ dữ liệu hoặc giải nén lại file ZIP.

## Môi trường

Môi trường riêng: `.venv`, Python 3.12, PyTorch 2.7.1 + CUDA 11.8,
torchvision 0.22.1, Transformers 4.53.2.
Cấu hình mặc định dành cho RTX 4050 Laptop 6 GB.

Để dựng lại môi trường với Python 3.12 đã cài:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
```

`requirements-train.lock.txt` ghi lại toàn bộ phiên bản thư viện đã cài ở máy
này. Có thể dùng file đó thay cho `requirements-train.txt` sau bước cài PyTorch.

Danh sách này phục vụ train; các thư viện giao diện Gradio và giải thích ảnh
không nằm trong môi trường tối thiểu này. Bản CUDA được chọn theo
[hướng dẫn PyTorch](https://pytorch.org/get-started/previous-versions/) và
[yêu cầu driver NVIDIA](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/).

## Chạy train

Mở PowerShell trong thư mục dự án:

```powershell
.\train.ps1
```

Nếu máy chặn script PowerShell, có thể chạy trực tiếp:

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
.\.venv\Scripts\python.exe -u -m skincancer_vit.train_local
```

Mặc định: 3 epoch, batch 4, tích lũy gradient 4 bước (batch hiệu dụng 16),
FP16 và gradient checkpointing. Nếu thiếu VRAM, dùng `--batch-size 2`.
Lần đầu cần mạng để tải backbone `google/vit-base-patch16-224-in21k`;
ảnh huấn luyện được đọc tại máy. Không gửi ảnh hoặc model lên Hub.

Kiểm tra dữ liệu mà chưa train:

```powershell
.\.venv\Scripts\python.exe -m skincancer_vit.train_local --prepare-only --verify-images
```

Chạy thử hai bước với một phần nhỏ dữ liệu:

```powershell
.\.venv\Scripts\python.exe -m skincancer_vit.train_local --max-steps 2 --max-train-samples 32 --max-eval-samples 16 --output-dir results/smoke
```

Tiếp tục từ checkpoint, thay đường dẫn bằng checkpoint thực tế:

```powershell
.\train.ps1 -ResumeFromCheckpoint 'results/ham10000/checkpoint-N'
```

## Dữ liệu và kết quả

- Chia khoảng 80/10/10 theo **lesion_id**, phân tầng theo nhãn. Tỷ lệ số ảnh
  có thể lệch vì một tổn thương có nhiều ảnh.
- Một `lesion_id` chỉ thuộc một tập. Metadata không có patient_id nên
  không thể khẳng định các tập độc lập theo bệnh nhân.
- Giá trị tuổi thiếu được thay bằng tuổi trung bình tập train; các tham số
  chuẩn hóa được tính trên tập train và lưu cùng cấu hình model.
- Backbone ViT được fine-tune cùng phần dữ liệu bảng và lớp phân loại.
- Model tốt nhất được chọn theo macro F1 trên validation; tập test chỉ
  được đánh giá sau khi hoàn tất train.
- `results/ham10000/data/`: danh sách ảnh mỗi tập và báo cáo kiểm tra.
- `results/ham10000/checkpoint-*/`: checkpoint để tiếp tục train.
- `results/ham10000/final_model/`: model tốt nhất và image processor.
- `results/ham10000/train_results.json`, `test_results.json`: các chỉ số.

HAM10000 có nhãn mất cân bằng; cần đọc thêm macro F1 và balanced accuracy,
không chỉ accuracy. Chỉ số của lượt chạy thử không đại diện chất lượng model.
Không chạy hai lượt train đồng thời trên GPU này.

Lượt train đang được khởi chạy nền trong lần thiết lập này ghi nhật ký vào
`results/train.stdout.log` và `results/train.stderr.log`, PID nằm trong
`results/train.pid`. Đọc tiến độ trực tiếp bằng:

```powershell
Get-Content .\results\train.stdout.log -Wait -Tail 15
```

## Mở giao diện web sau khi train

```powershell
.\web.ps1
```

Truy cập http://127.0.0.1:7860. Giao diện dùng model trong
`results/ham10000/final_model` và lấy mẫu ngẫu nhiên từ 990 ảnh test đã chia.
Có thể tải ảnh lên, nhập tuổi và vị trí tổn thương để dự đoán, hoặc tạo bản đồ
EigenCAM/ảnh GIF qua các lớp. EigenCAM biểu diễn đặc trưng ảnh, không phải bản
đồ xác suất bệnh. Dùng Ctrl+C trong cửa sổ chạy web để dừng.

Nếu dựng lại môi trường, cài thêm giao diện sau môi trường train:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
```
