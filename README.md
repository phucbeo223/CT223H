# CT223H — Báo cáo bài tập Trí tuệ nhân tạo

Mở **`index.html`** ở thư mục chính hoặc nhấp đúp **`MO_WEB.bat`** trên Windows. Nếu tải ZIP, hãy giải nén toàn bộ trước khi mở. Web hoạt động ngoại tuyến.

## Ba bài tập

| Thư mục | Mục tiêu | Kết quả chính |
| --- | --- | --- |
| [01-tim-duong](01-tim-duong/) | Tìm đường ngắn nhất có điểm ghé trên bản đồ Stanford bằng UCS và A*. | Tuyến Gates → Rains dài 2.256,329 m. A* xét 4.864 trạng thái, UCS xét 25.604. |
| [02-phan-loai-da](02-phan-loai-da/) | So sánh 8 mô hình phân loại ảnh HAM10000 vào 7 nhóm. | ViT-B/16 phân loại đúng 794/990 ảnh ở lần chạy sau, đạt 80,20%. |
| [03-logic](03-logic/) | Biểu diễn câu bằng logic, suy luận và kiểm tra giả thiết. | Đạt 35/35 kiểm thử mã nguồn tại máy. Phần tự luận chưa chấm. |

Mỗi thư mục có `web/` chứa giao diện, dữ liệu và tài liệu riêng, cùng `prepare.py` để xuất lại dữ liệu từ bài gốc. [demo-web](demo-web/) chứa điều hướng, giao diện chung và công cụ kiểm tra.

## Trình bày

- Từ bảng tổng quan, chọn **Nội dung**, **Cách làm** hoặc **Xem demo** của từng bài.
- Chọn **Trình chiếu** và dùng phím ← / → để chuyển phần, Esc để thoát.
- Mở **Tài liệu** để xem lời giải, bảng số liệu và nhật ký kiểm tra.

Bài 01 và 02 dùng kết quả Python đã lưu. Web không huấn luyện mô hình hay dự đoán ảnh mới. Bài 03 tính trực tiếp trên trình duyệt. Các thư mục mã nguồn đầy đủ của bài 01 và 02 ở máy gốc, không cần cho demo. Kho CT223H không chứa bộ ảnh huấn luyện, môi trường Python hay trọng số mô hình.

Mã khung bài 01 và 03 thuộc Stanford CS221. Dữ liệu bản đồ từ OpenStreetMap. Bài 02 dùng HAM10000 và báo cáo SkinCancerViT. Thư viện logic và phân tích ngôn ngữ do Percy Liang viết.
