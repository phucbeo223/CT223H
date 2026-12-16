# CT223H — AI Lab

Website tiếng Việt trình bày các bài làm học phần Trí tuệ nhân tạo: **nội dung, cách làm, demo tương tác và kết quả thực nghiệm**. Chạy hoàn toàn offline, không cần cài thư viện.

## Mở web

1. Tải repo bằng **Code → Download ZIP**, sau đó giải nén; hoặc clone repo:

   ```sh
   git clone https://github.com/phucbeo223/CT223H.git
   cd CT223H
   ```

2. Mở **`index.html`** bằng Chrome/Edge. Trên Windows có thể nhấp đúp **`MO_WEB.bat`**.
3. Bấm **Hướng dẫn demo** để xem kịch bản báo cáo, hoặc **Trình chiếu** để chuyển sang chế độ trình bày. Dùng **← / →** để chuyển phần, **Esc** để thoát.

Nếu muốn chạy qua máy chủ HTTP và đã có Node.js:

```sh
node demo-web/server.mjs --open
```

Truy cập `http://localhost:3000`. Không cần `npm install`.

## Ba chủ đề độc lập

| Chủ đề | Nội dung |
| --- | --- |
| **01 — Tìm đường đi tối ưu** | Mô hình trạng thái, UCS và hai heuristic A*. Chọn 3 tình huống × 3 thuật toán, phát tuyến thật trên bản đồ Stanford và so sánh khoảng cách, số trạng thái, thời gian. |
| **02 — Phân loại tổn thương da** | Quy trình HAM10000, so sánh 8 mô hình trước/sau freezing với 9 chỉ số, ma trận nhầm lẫn, mẫu dự đoán đã lưu và các biểu đồ thực nghiệm. |
| **03 — Từ ngôn ngữ đến logic** | CS221 HW7: bảng chân trị, logic vị từ, liar puzzle, chứng minh chẵn/lẻ, semantic parsing và bài tự luận về giải thích, soundness, completeness. |

Mỗi bài đã hoàn thành có bốn phần: **Tổng quan · Cách làm · Demo & kết quả · Tài liệu**.

## Dữ liệu và phạm vi

Hai chủ đề đầu sử dụng **kết quả thật đã lưu**: 9 tuyến đường, 8 mô hình × 2 phiên bản với cùng 990 ảnh test, và 9 ảnh minh họa cùng xác suất dự đoán. Web không chạy huấn luyện hay suy luận ảnh mới. Số đo thời gian là kết quả Python gốc, không phải tốc độ hoạt ảnh.

Chủ đề 3 tính trực tiếp bảng chân trị, công thức trên một miền hữu hạn, các mô hình của liar puzzle và công thức ngữ nghĩa. Kết quả được đối chiếu với mã Python trong `CS221_HW7_Logic/`. Grader cục bộ đạt **30/30 + 6/6** qua 35 kiểm tra code; phần tự luận chưa được chấm. [Hướng dẫn Chủ đề 3](demo-web/assets/docs/logic-guide.md).

Các lượt huấn luyện có dữ liệu train và recipe không hoàn toàn giống nhau; bảng trước/sau mô tả kết quả thực nghiệm, chưa cô lập tác động nhân quả của freezing. Tài liệu và dữ liệu kiểm chứng nằm trong `demo-web/assets/docs/`.

Dataset đầy đủ, môi trường Python và model checkpoint của SkinCancerViT không nằm trong repo này. Dự án logic nhẹ được lưu trong `CS221_HW7_Logic/`, kèm gói tải từ web. Các tài nguyên cần để mở cả ba chủ đề đều có sẵn.

## Chỉnh sửa và kiểm tra

- `demo-web/app.js`: điều hướng, các chủ đề 1–2 và thư viện tài liệu.
- `demo-web/topic3.js`, `logic-engine.js`, `logic-data.js`, `logic.css`: nội dung, bộ tính logic, dữ liệu đối chiếu và giao diện Chủ đề 3.
- `demo-web/styles.css`: giao diện, bố cục responsive và chế độ trình chiếu.
- `demo-web/data.js`: dữ liệu thực nghiệm đã xuất, dùng được cả khi mở bằng `file://`.
- `demo-web/assets/`: tài liệu, hình minh chứng, biểu đồ và ảnh test.
- [Hướng dẫn chi tiết](demo-web/README.md): cách demo, cấu trúc và cách xuất lại dữ liệu từ bài gốc.

Kiểm tra dữ liệu, tài nguyên, trang và các thao tác chính bằng Node.js, không cần cài package:

```sh
node demo-web/verify.mjs
```

Kiểm tra và xuất lại dữ liệu Chủ đề 3:

```sh
cd CS221_HW7_Logic
python run_checked_grader.py --json basic
cd ..
python demo-web/prepare_logic.py
node demo-web/verify.mjs
```

## Nguồn

Mã khung bài Route Planning và HW7 Logic có nguồn **Stanford CS221**; bản đồ từ **OpenStreetMap**. Tác giả thư viện logic/parser: **Percy Liang**. Bài phân loại ảnh sử dụng **HAM10000** và các báo cáo thực nghiệm của **SkinCancerViT**. Tài liệu gốc giữ thông tin nguồn và giới hạn đánh giá.
