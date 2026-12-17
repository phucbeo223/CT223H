# 02 — Phân loại tổn thương da

[Hướng dẫn sửa code](SUA_CODE.md) · [Chạy thử](thu.py) · [Bảng tra cả ba bài](../ON_TAP.md)

Đợt `benchmark_801010` hoàn tất 06:23 ngày 17/12/2026, gồm 13 mô hình × 2 cấu hình trên cùng 990 ảnh kiểm thử. ViT-B/16 đạt Accuracy 83,43% và Swin-T đạt Macro-F1 70,60%, đều tại mức 0% đóng băng. Mức 80% tính trên tham số backbone.

- [Cách huấn luyện](web/docs/skin-training.md), [phân tích kết quả](web/docs/skin-benchmark.md), [bảng so sánh](web/docs/skin-comparison.csv), [lịch sử epoch](web/docs/skin-history.csv) và [kiểm tra dữ liệu](web/docs/skin-verification.json).
- Mở `index.html` tại thư mục chính, chọn bài 02. `web/demo.js` hiển thị bảng so sánh và ma trận, `web/figures/` chứa biểu đồ. Chín ảnh trong `web/samples/` có 234 dự đoán đã lưu cho đủ 26 lượt.
- Chạy `python 02-phan-loai-da/thu.py` để tính lại chỉ số từ ma trận. Trên máy gốc, `thu_train.py` minh họa một bước học trên CPU.

## Xuất lại dữ liệu

Chỉ cần khi có đầy đủ thư mục `SkinCancerViT/data/original_801010`, ảnh gốc và `SkinCancerViT/results/benchmark_801010`. Lệnh xuất dùng NumPy, scikit-learn và Matplotlib. Web đã xuất chạy ngoại tuyến không cần các thư viện này.

```powershell
python -X utf8 02-phan-loai-da/prepare.py
node demo-web/verify.mjs
```

Trình xuất chỉ lấy lượt có metrics.json. Trước khi cập nhật web, chương trình đối chiếu bộ chia, dự đoán từng ảnh, ma trận, 9 chỉ số, epoch đã chọn và mã băm phần đóng băng. Khi đổi đợt thực nghiệm, cần đối chiếu cả các nhận xét trong demo.js và tài liệu hướng dẫn.
