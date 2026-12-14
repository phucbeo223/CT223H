# CT223H — AI Lab

Website trình bày hai bài làm thực tế trong `D:\CT223H`. Giao diện tiếng Việt, ba chủ đề riêng, chạy hoàn toàn offline và không cần cài thư viện.

## Mở để demo

Nhấp đúp **`D:\CT223H\MO_WEB.bat`** hoặc mở **`demo-web/index.html`** bằng Chrome/Edge.

Trên web, bấm **Hướng dẫn demo** để xem kịch bản 8–10 phút. Bấm **Trình chiếu** để ẩn thanh bên và mở điều khiển các phần. Dùng phím **← / →** để chuyển phần, **Esc** để thoát trình chiếu. Có thể dùng F11 của trình duyệt nếu muốn toàn màn hình.

## Nội dung

- **Chủ đề 1 — Tìm đường đi tối ưu:** mô hình trạng thái, UCS, hai heuristic A*, lời giải lý thuyết; chọn 3 tình huống × 3 thuật toán; phát lại tuyến thật trên dữ liệu bản đồ Stanford; so sánh khoảng cách, trạng thái và thời gian; tài liệu, mã nguồn và số đo gốc.
- **Chủ đề 2 — Phân loại tổn thương da:** quy trình dữ liệu HAM10000 và học sâu; 8 mô hình trước/sau freezing; chọn 9 chỉ số để xem biểu đồ; bảng có sắp xếp; ma trận nhầm lẫn theo mô hình và phiên bản; 9 ảnh test với xác suất dự đoán thật đã lưu; biểu đồ gốc có thể phóng lớn.
- **Chủ đề 3:** trang độc lập, ghi rõ sẽ cập nhật sau. Không có nội dung hay kết quả giả định.

## Phạm vi demo

Web tái hiện **kết quả đã lưu** của hai bài làm, không chạy lại Python, không train mô hình và không suy luận ảnh mới. Không cần GPU, Internet, map tile hoặc CDN. Mọi ảnh, dữ liệu, CSS và JavaScript đều nằm trong `demo-web`.

Số liệu thời gian tìm đường là trung vị các lần chạy Python gốc, không phải thời gian phát hoạt ảnh. Ma trận và bảng SkinCancerViT cùng dùng bộ `PICTURE/benchmark_8models_before_after`, có 990 ảnh test giống nhau ở cả 16 tập dự đoán. Điều kiện huấn luyện giữa mọi mô hình không hoàn toàn giống nhau. Không dùng số 97,35% trong README nguồn thay cho kết quả benchmark tại máy.

Mã khung và bản đồ của bài tìm đường có nguồn Stanford CS221 / OpenStreetMap. Tài liệu sao chép giữ thông tin nguồn. Nhãn ảnh và thống kê lấy từ HAM10000 và các báo cáo của bài làm.

## Cấu trúc để chỉnh sửa

```text
demo-web/
  index.html          Khung trang và hộp hướng dẫn
  styles.css          Giao diện desktop, tablet, điện thoại, trình chiếu
  app.js              Nội dung và thao tác tương tác
  data.js             Dữ liệu thực nghiệm đã xuất (chạy được qua file://)
  assets/docs/        Tài liệu và dữ liệu nguồn đã sao chép
  assets/figures/     Hình minh chứng và biểu đồ gốc
  assets/samples/     9 ảnh test minh họa
  prepare_data.py     Xuất lại dữ liệu từ hai bài gốc bằng Python chuẩn
  verify.mjs          Kiểm tra dữ liệu, trang, tài nguyên và thao tác
  server.mjs          Máy chủ Node tùy chọn
```

Để cập nhật **Chủ đề 3**, sửa hàm `topic3Page()` trong `app.js` và tên mục ở `index.html`. Khi có đầy đủ nội dung có thể thêm bốn tab như hai chủ đề đầu. Để thêm thông tin sinh viên/nhóm, chỉnh `index.html` và phần mở đầu trong `homePage()`.

Nếu kết quả hai bài gốc thay đổi, mở PowerShell tại `D:\CT223H`:

```powershell
python .\demo-web\prepare_data.py
node .\demo-web\verify.mjs
```

`prepare_data.py` chỉ cần thư viện chuẩn Python và hai thư mục bài làm còn nguyên vị trí. Không sửa dữ liệu hay checkpoint của bài gốc.

Nếu muốn dùng HTTP thay vì mở file trực tiếp:

```powershell
node .\demo-web\server.mjs --open
```

Mở `http://localhost:3000`, dùng Ctrl+C để dừng. Có thể đổi cổng bằng biến môi trường `PORT`. Máy chủ chỉ lắng nghe trên loopback của máy.

Để mang đi demo trên máy khác, chép nguyên thư mục **demo-web**, mở `index.html`. Không cần chép dataset đầy đủ, model checkpoint hoặc môi trường Python.
