# Bài 02 · Phân loại tổn thương da

[Tra nhanh](../ON_TAP.md) · [Tính lại chỉ số](thu.py) · [Thử huấn luyện](thu_train.py) · [Bảng số liệu](web/docs/skin-comparison.csv)

## 1. Nếu thầy đổi mô hình, nhãn hoặc chỉ số

Sửa đầu `thu.py`, lưu, bấm **2**. Có thể thay `MO_HINH`, `NHAN`, `XEP_THEO`, `PHIEN_BAN` và `TOP`. Dữ liệu lấy từ 16 ma trận đã xuất trong `web/data.js`. Mỗi ma trận có 990 ảnh. `PHIEN_BAN` chỉ chọn bảng xếp hạng, phần chi tiết luôn in cả hai lần chạy.

**Câu hỏi đáng tập nhất** là vì sao Accuracy tăng mà một lớp lại có thể kém đi. Chọn ViT-B/16 và nhãn `mel`.

| Chỉ số | Trước | Sau |
| --- | ---: | ---: |
| Dự đoán đúng toàn bộ | 776/990 | 794/990 |
| Accuracy | 78,38% | 80,20% |
| Macro-F1 | 65,36% | 65,85% |
| Nhận đúng lớp mel | 84/102 | 45/102 |
| Recall lớp mel | 82,35% | 44,12% |
| Số ảnh mel bị gán nhầm thành nv | 12 | 40 |

Accuracy tăng vì tổng số ảnh đúng tăng 18. Riêng mel giảm 39 ảnh đúng. Các lớp còn lại cộng lại tăng 57 ảnh đúng. Nhãn nv có 669/990 ảnh nên điểm chung chịu ảnh hưởng lớn từ lớp này. Khi báo cáo cần nói rõ chỉ số nào, lớp nào và phiên bản nào.

**Tự tính từ ma trận.** Trong `thu.py:23–40`, hàng là nhãn thật, cột là dự đoán. Với mel sau freezing, TP = 45, FN = 57, FP = 34. Recall = 45/102 = 44,12%. Precision = 45/79 = 56,96%. F1 = 90/181 = 49,72%. Macro-F1 lấy trung bình F1 của 7 lớp. Weighted-F1 dùng số ảnh thật của từng lớp làm trọng số.

**Nếu thầy yêu cầu thêm Specificity**, thêm ba dòng sau trong hàm `metrics`, sau khi tạo `scores` và trước `return`, đúng mức thụt lề của `return`. Đặt `XEP_THEO = "Specificity"`.

```python
c = per_class[target]
tn = total - c["TP"] - c["FP"] - c["FN"]
scores["Specificity"] = ratio(tn, tn + c["FP"])
```

Đây là chỉ số một lớp so với tất cả lớp còn lại. Đối chiếu mel sau freezing bằng 854/888 ≈ 96,17%. Cột Specificity trên web lấy trung bình theo lớp nên có thể khác. Nếu thầy hỏi AUC hoặc đổi ngưỡng xác suất, phải quay lại xác suất dự đoán từng ảnh trong `predictions.csv`. Ma trận đếm không đủ để dựng lại đường ROC.

## 2. Nếu thầy yêu cầu chạy một bước học thật

Mở `thu_train.py`, sửa **một biến mỗi lượt**, bấm **4** trên máy gốc. Tệp dùng PyTorch trên CPU, lấy ảnh từ tập train, khởi tạo lại mô hình ngẫu nhiên với seed 42, cập nhật một lần rồi thoát. Các đường dẫn ảnh cũ được ghép lại trong bộ nhớ. Không ghi CSV hay checkpoint, không dùng tập test để học.

| Sửa gì | Quan sát gì |
| --- | --- |
| `FREEZE = 0.0`, `0.30` hoặc `0.50` | MobileNetV3-Small có 1.525.031 tham số với đầu ra 7 lớp. Mức 0,30 đóng băng 437.456 tham số (28,69%). Mức 0,50 đóng băng 731.552 (47,97%). Hàm chọn ranh giới tensor gần nhất và giữ đầu phân loại được học. |
| `BATCH = 4` thay vì 7 | Kích thước logits chuyển từ (7, 7) thành (4, 7). Chiều thứ nhất là số ảnh, chiều thứ hai là số nhãn. |
| `LR = 1e-5` thay vì `1e-4` | Quan sát độ thay đổi bias sau `optimizer.step()`. Với cùng đầu vào, loss in ra được tính trước cập nhật nên đổi LR chưa làm thay đổi loss bước đầu. |
| `USE_WEIGHTS = False` | Bỏ trọng số lớp trong cross-entropy. Khi bật, trọng số lớp k là N / (7 × số ảnh train của lớp k). |
| `MODEL = "resnet50"` | Xem số tham số thay đổi. `vit_b_16` cần nhiều RAM hơn. Tránh thay số lớp nếu chưa ánh xạ lại nhãn. |

Chỗ cần chỉ trực tiếp trong `thu_train.py` là `load_batch` dòng 21, `build_model` dòng 59, đóng băng dòng 61, AdamW dòng 68, tính loss và lan truyền ngược từ dòng 70. `requires_grad=False` ngăn tính gradient cho tham số đó. Thống kê chạy của BatchNorm vẫn có thể thay đổi khi ở chế độ train.

**Giới hạn** · Một batch kiểm chứng hình dạng đầu ra, loss và việc cập nhật tham số. Muốn biết mô hình mới đạt bao nhiêu phần trăm, cần huấn luyện, chọn checkpoint bằng validation rồi đánh giá riêng. Không coi loss của một batch là độ chính xác mới.

## 3. Nếu thầy muốn xem hoặc sửa mã gốc

Đường dẫn dưới đây tính từ `02-phan-loai-da/SkinCancerViT/` trên máy gốc. Đây là kho riêng. Dùng Ctrl+O nếu VS Code không liệt kê thư mục được liên kết.

| Yêu cầu | Tệp và dòng | Điểm cần lưu ý |
| --- | --- | --- |
| Chia 70/15/15 thay 80/10/10 | `skincancer_vit/local_data.py:52–73` | Đổi `test_size=0.2` thành `0.3` ở lần chia đầu, giữ 0.5 ở lần hai. Chia theo lesion_id, phân tầng theo dx. Tỷ lệ số ảnh có thể lệch. Phải tạo bộ chia mới và kiểm tra giao nhau bằng 0. |
| Đổi seed tách dữ liệu | `local_data.py:15`, `benchmark.py:640–653` | `--seeds` dùng cho lượt học. Khi chưa có CSV, `benchmark.py` gọi tạo bộ chia với seed 42. Nếu CSV đã tồn tại thì tái sử dụng. Dùng thư mục chia và đầu ra mới. |
| Đổi kiến trúc, đầu ra, tăng cường ảnh | `skincancer_vit/benchmark_models.py:51–123` | `build_model` thay đầu phân loại thành 7 lớp. `image_transform` resize 224×224, lật ngẫu nhiên chỉ khi train. Đổi kích thước ảnh cần kiểm tra đầu vào của ViT. |
| Chỉnh epoch, batch, LR, tích lũy gradient | `skincancer_vit/benchmark.py:573–619` | Các cờ `--epochs`, `--batch-size`, `--learning-rate`, `--gradient-accumulation`. Batch 4 tích lũy 4 cho tối đa 16 ảnh/lần cập nhật. |
| Đổi cách đóng băng, loss, checkpoint | `benchmark.py:238–256, 275–310, 212–219, 428` | Chọn gần tỷ lệ tham số, cross-entropy có trọng số, chọn validation Macro-F1 cao nhất. `--freeze-ratio` khác `--freeze-epochs`. |
| Xem nhánh ViT timm dùng cho so sánh sau freezing | `benchmark_frozen.py:309–375, 661–683, 723, 1057–1104` | `--freeze-ratio`, `--lr`, `--max-epochs`. Đầu phân loại dùng LR gấp 3 lần backbone. Nhánh này khai báo CrossEntropyLoss không trọng số. |
| Ghép metadata vào ảnh | `skincancer_vit/model.py:81–104` | `torch.cat` ghép đặc trưng thị giác và bảng. Đây là nhánh đa phương thức riêng, không được tự gán kết quả ViT-B/16 của bảng so sánh cho nhánh này. |

**Đừng nhầm hai quy trình.** [Nguồn trước](web/docs/skin-before-provenance.json) và [nguồn sau](web/docs/skin-after-provenance.json) của ViT-B/16 dùng hai nhánh lưu kết quả khác nhau. Bản sau ở `results/benchmark_70train_30frozen/vit_base_patch16_224/report_source.json` ghi epoch 3, 26.731.008/85.804.039 tham số đóng băng theo cấu hình dựng lại, xấp xỉ 31,15%. Các lượt chạy có cùng 990 ảnh kiểm thử nhưng không cô lập được tác động nhân quả của freezing. Đừng dùng tỷ lệ 28,69% của ví dụ MobileNet để giải thích số tham số của ViT.
