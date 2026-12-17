# HAM10000 · Huấn luyện 13 mô hình

Hoàn tất lúc 06:23 ngày 17/12/2026. Thư mục kết quả trên máy gốc là `SkinCancerViT/results/benchmark_801010/`. Cả 26 lượt đều có bộ chỉ số kiểm thử, 13 lượt ở mỗi cấu hình.

## Dữ liệu

- 10.015 ảnh, 7.470 tổn thương và 7 lớp. Các tập học, xác thực, kiểm thử có lần lượt 8.020, 1.005 và 990 ảnh. Không có mã ảnh, mã tổn thương hay mã SHA-256 ảnh trùng giữa các tập.
- `scripts/prepare_original_801010.py` kiểm tra nhãn, mã tổn thương và lưu ảnh RGB 224 × 224. Bộ chia được giữ cố định từ kết quả gốc.
- Chỉ khi huấn luyện mới lật ngang/dọc, xoay tối đa 15°, phóng 1–1,1 lần và thay đổi độ sáng, độ tương phản tối đa 10%. Chuẩn hóa theo nhánh mô hình.

## Thiết kế thực nghiệm

`scripts/run_801010.py` chạy `skincancer_vit/benchmark_801010.py` với seed 42 cho từng mô hình, dùng cùng bộ chia. Mức 0% cho phép cập nhật toàn bộ tham số. Mức 80% cố định 80% tham số đầu của backbone, giữ đầu phân loại 7 lớp được học. Mốc 80% có thể nằm giữa một tensor. Phần tương ứng được che gradient và khôi phục sau bước AdamW để tránh thay đổi do weight decay. Các thống kê BatchNorm vẫn có thể cập nhật.

Tốc độ học ban đầu của backbone là 10⁻⁵ và của đầu phân loại là 10⁻⁴. Dùng AdamW, weight decay 10⁻⁴, lịch cosine và cross-entropy có trọng số nghịch đảo tần suất lớp. Batch 2, 4 hoặc 16, tích lũy gradient tương ứng 8, 4 hoặc 1 lần. Dùng RTX 4050 Laptop GPU và CUDA AMP.

Mỗi lượt chạy tối đa 30 epoch. Dừng sớm từ epoch 10 với patience 5 và min_delta 0,002. Chọn epoch có Macro-F1 xác thực cao nhất, giữ epoch sớm nhất khi bằng điểm. Đánh giá checkpoint đó trên 990 ảnh kiểm thử.

## Đối chiếu

Trong thư mục kết quả, tìm `freeze_0` hoặc `freeze_80`, tên mô hình, lượt có `metrics.json` rồi `seed_42`. Tên thư mục cụ thể được ghi trong hai tệp provenance. Kiểm tra `protocol.json`, `history.csv`, `predictions.csv` và `confusion_matrix.csv`. Với 80%, xem thêm `freeze_verification.json`. Mã băm của phần bị đóng băng khớp trước và sau học trong cả 13 lượt.

Báo cáo này dùng dữ liệu đã lưu. Không có bước huấn luyện hay suy luận mới khi mở web.
