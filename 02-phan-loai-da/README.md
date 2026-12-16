# 02 — Phân loại tổn thương da

[Hướng dẫn sửa code](SUA_CODE.md) · [Chạy thử](thu.py) · [Bảng tra cả ba bài](../ON_TAP.md)

**Mục tiêu** là so sánh 8 mô hình phân loại ảnh HAM10000 vào 7 nhóm, trước và sau khi cố định một phần trọng số.

**Kết quả** trên cùng 990 ảnh kiểm thử cho thấy độ chính xác của ViT-B/16 thay đổi từ 78,38% lên 80,20%. Các lượt huấn luyện có một số điều kiện khác nhau nên chưa thể quy toàn bộ thay đổi cho việc cố định trọng số.

- [Cách huấn luyện](web/docs/skin-training.md), [bảng kết quả](web/docs/skin-comparison.csv) và [đối chiếu tập kiểm thử](web/docs/skin-verification.json)
- `web/demo.js` chứa nội dung, bảng so sánh và ma trận nhầm lẫn. `web/figures/` chứa biểu đồ, `web/samples/` chứa 9 ảnh minh họa.
- `SkinCancerViT/` là dự án huấn luyện riêng ở máy gốc. Khi có đầy đủ dữ liệu và kết quả, chạy `python 02-phan-loai-da/prepare.py` từ thư mục chính để xuất lại.

Mở `index.html` ở thư mục chính và chọn **Xem demo** ở bài 02. Web chỉ hiển thị các dự đoán đã lưu.
