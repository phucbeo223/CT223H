# Bài 02 · Phân loại tổn thương da

[Tra nhanh](../ON_TAP.md) · [Tính lại chỉ số](thu.py) · [Thử huấn luyện](thu_train.py) · [Bảng số liệu](web/docs/skin-comparison.csv)

## 1. Nếu thầy đổi mô hình, nhãn hoặc chỉ số

Sửa đầu `thu.py`, lưu, bấm **2**. `PHIEN_BAN = "before"` là mức 0%, `"after"` là 80% backbone. Biến này chọn bảng xếp hạng. Phần chi tiết luôn in cả hai cấu hình. Thử `XEP_THEO = "Accuracy"` rồi `"Macro-F1"` tại 0%. Dẫn đầu lần lượt là ViT-B/16 và Swin-T.

**Câu hỏi nên tập** · Tại sao độ chính xác chung giảm nhưng recall lớp mel tăng? Chọn `MO_HINH = "ViT-B/16"` và `NHAN = "mel"`.

| Chỉ số | 0% | 80% |
| --- | ---: | ---: |
| Ảnh đúng | 826/990 | 786/990 |
| Accuracy | 83,43% | 79,39% |
| Macro-F1 | 68,96% | 66,84% |
| Nhận đúng lớp mel | 58/102 | 67/102 |
| Recall lớp mel | 56,86% | 65,69% |
| Số ảnh mel bị gán nhầm thành nv | 26 | 21 |

Ở mức 80%, ViT-B/16 nhận đúng thêm 9 ảnh mel nhưng nhận đúng ít hơn 49 ảnh ở sáu lớp còn lại, nên toàn bộ giảm 40 ảnh đúng. Số ảnh lớp khác bị gán nhầm thành mel tăng từ 41 lên 86. Recall cao hơn đi kèm precision thấp hơn.

**Tự tính từ ma trận.** Trong `thu.py:23–40`, hàng là nhãn thật và cột là dự đoán. Tại 80%, với lớp mel có TP = 67, FN = 35, FP = 86. Recall = 67/102 = 65,69%. Precision = 67/153 = 43,79%. F1 = 134/255 = 52,55%.

**Nếu thầy yêu cầu thêm Specificity**, thêm ba dòng sau trong hàm `metrics`, sau khi tạo `scores` và trước `return`, đúng mức thụt lề của `return`. Đặt `XEP_THEO = "Specificity"`.

```python
c = per_class[target]
tn = total - c["TP"] - c["FP"] - c["FN"]
scores["Specificity"] = ratio(tn, tn + c["FP"])
```

Đây là chỉ số một lớp so với tất cả lớp còn lại. Đối chiếu mel sau freezing bằng 802/888 ≈ 90,32%. Cột Specificity trên web lấy trung bình theo lớp nên có thể khác. Nếu thầy hỏi AUC hoặc đổi ngưỡng xác suất, phải quay lại xác suất dự đoán từng ảnh trong `predictions.csv`. Ma trận đếm không đủ để dựng lại đường ROC.

## 2. Nếu thầy yêu cầu chạy một bước học thật

Mở `thu_train.py`, sửa **một biến mỗi lượt**, bấm **4** trên máy gốc. Tệp dùng PyTorch trên CPU, lấy ảnh từ tập train, khởi tạo lại mô hình ngẫu nhiên với seed 42, cập nhật một lần rồi thoát. Các đường dẫn ảnh cũ được ghép lại trong bộ nhớ. Không ghi CSV hay checkpoint, không dùng tập test để học.

| Sửa gì | Quan sát gì |
| --- | --- |
| `FREEZE = 0.0`, `0.50` hoặc `0.80` | MobileNetV3-Small có 1.517.856 tham số backbone. Mức 0,50 cố định 758.928 và mức 0,80 cố định 1.214.285. Đầu phân loại luôn được học. |
| `BATCH = 4` thay vì 7 | Kích thước logits chuyển từ (7, 7) thành (4, 7). Chiều thứ nhất là số ảnh, chiều thứ hai là số nhãn. |
| `LR = 1e-5` thay vì `1e-4` | Quan sát độ thay đổi bias sau `optimizer.step()`. Với cùng đầu vào, loss in ra được tính trước cập nhật nên đổi LR chưa làm thay đổi loss bước đầu. |
| `USE_WEIGHTS = False` | Bỏ trọng số lớp trong cross-entropy. Khi bật, trọng số lớp k là N / (7 × số ảnh train của lớp k). |
| `MODEL = "resnet50"` | Xem số tham số thay đổi. `vit_b_16` cần nhiều RAM hơn. Tránh thay số lớp nếu chưa ánh xạ lại nhãn. |

Chỗ cần chỉ trực tiếp trong `thu_train.py` là `load_batch` dòng 21, `build_model` dòng 60, đóng băng dòng 65, AdamW dòng 72, tính loss và lan truyền ngược từ dòng 78. `requires_grad=False` ngăn tính gradient cho tham số đó. Thống kê chạy của BatchNorm vẫn có thể thay đổi khi ở chế độ train.

**Giới hạn** · Một batch kiểm chứng hình dạng đầu ra, loss và việc cập nhật tham số. Muốn biết mô hình mới đạt bao nhiêu phần trăm, cần huấn luyện, chọn checkpoint bằng validation rồi đánh giá riêng. Không coi loss của một batch là độ chính xác mới.

## 3. Nếu thầy muốn xem hoặc sửa mã gốc

Đường dẫn dưới đây tính từ `02-phan-loai-da/SkinCancerViT/` trên máy gốc. Đây là kho riêng. Dùng Ctrl+O nếu VS Code không liệt kê thư mục được liên kết.

| Yêu cầu | Tệp và dòng | Điểm cần lưu ý |
| --- | --- | --- |
| Chia dữ liệu | `scripts/prepare_original_801010.py` | Dùng lại ID theo bộ chia gốc, đối chiếu nhãn và kiểm tra ảnh không trùng giữa các tập. Muốn đổi tỷ lệ phải tạo lại các tập và dữ liệu RGB tương ứng. |
| Đổi mô hình, tỷ lệ, số epoch | `scripts/run_801010.py` | Tạo danh sách công việc và truyền tham số. Chọn thư mục đầu ra mới để không bỏ qua lượt đã hoàn tất hoặc ghi vào bản báo cáo. |
| Thay tăng cường ảnh | `skincancer_vit/benchmark_801010.py:101–120` | Chỉ áp dụng ngẫu nhiên khi train. |
| Chỉnh cách đóng băng | `benchmark_801010.py:245–301` | Tính theo số tham số backbone, che gradient ở tensor biên và khôi phục phần cố định sau AdamW. |
| Thay learning rate và loss | `benchmark_801010.py:219–220, 335–352` | Backbone dùng một phần mười LR của đầu phân loại. Trọng số lớp lấy từ tập học. |
| Chọn epoch | `benchmark_801010.py:473` | Chọn Macro-F1 xác thực cao nhất, sau đó mới đánh giá trên 990 ảnh kiểm thử. |

Hai mức 0% và 80% đều dùng cùng bộ chia. Không chạy lại hàng đợi 26 lượt khi chỉ muốn thử một thay đổi. Phím 4 dùng CPU và một batch mẫu, không thay thế phép đo kiểm thử.
