# CT223H — Báo cáo bài tập Trí tuệ nhân tạo

Mở **`index.html`** ở thư mục chính hoặc nhấp đúp **`MO_WEB.bat`** trên Windows. Nếu tải ZIP, hãy giải nén toàn bộ trước khi mở. Web hoạt động ngoại tuyến.

## Sửa code và kiểm tra

Mở [bảng tra nhanh](ON_TAP.md), sau đó chạy `CHAY_THU.bat` trên Windows. Mỗi bài có `thu.py` để thử thay đổi đầu vào và `SUA_CODE.md` ghi vị trí hàm, cách sửa, kết quả dự kiến. Bài 02 có thêm `thu_train.py` để thử một bước huấn luyện trên máy gốc.

## Ba bài tập

| Thư mục | Mục tiêu | Kết quả chính |
| --- | --- | --- |
| [01-tim-duong](01-tim-duong/) | Tìm đường ngắn nhất có điểm ghé trên bản đồ Stanford bằng UCS và A*. | Tuyến Gates → Rains dài 2.256,329 m. A* xét 4.864 trạng thái, UCS xét 25.604. |
| [02-phan-loai-da](02-phan-loai-da/) | So sánh 13 mô hình HAM10000 với 0% và 80% đóng băng backbone, hoàn tất 06:23 ngày 17/12/2026. | ViT-B/16 đúng 826/990 ảnh (83,43%). Swin-T dẫn đầu Macro-F1 (70,60%). |
| [03-logic](03-logic/) | Biểu diễn câu bằng logic, suy luận và kiểm tra giả thiết. | Đạt 35/35 kiểm thử mã nguồn tại máy. Phần tự luận chưa chấm. |

Mỗi thư mục có `web/` chứa giao diện, dữ liệu và tài liệu riêng, cùng `prepare.py` để xuất lại dữ liệu từ bài gốc. [demo-web](demo-web/) chứa điều hướng, giao diện chung và công cụ kiểm tra.

## Trình bày

- Từ bảng tổng quan, chọn **Nội dung**, **Cách làm** hoặc **Xem demo** của từng bài.
- Chọn **Trình chiếu** và dùng phím ← / → để chuyển phần, Esc để thoát.
- Mở **Tài liệu** để xem lời giải, bảng số liệu và nhật ký kiểm tra.

Bài 01 và 02 dùng kết quả Python đã lưu. Web không huấn luyện mô hình hay dự đoán ảnh mới. Bài 03 tính trực tiếp trên trình duyệt. Bài 01 có mã tìm đường và bản đồ Stanford trong `01-tim-duong/route`. Dự án huấn luyện đầy đủ của bài 02 nằm riêng ở máy gốc. Kho CT223H không chứa bộ ảnh huấn luyện, môi trường Python hay trọng số mô hình.

Mã khung bài 01 và 03 thuộc Stanford CS221. Dữ liệu bản đồ từ OpenStreetMap. Bài 02 dùng HAM10000 và báo cáo SkinCancerViT. Thư viện logic và phân tích ngôn ngữ do Percy Liang viết.
