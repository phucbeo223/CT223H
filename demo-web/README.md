# Phần dùng chung của web CT223H

Mở `index.html` ở thư mục chính. Đường dẫn cũ `demo-web/index.html` vẫn chuyển về trang chính và giữ phần sau dấu #.

- `app.js` điều khiển điều hướng, bảng tổng quan và chế độ trình chiếu.
- `styles.css` định dạng báo cáo trên máy tính và điện thoại.
- Mỗi thư mục bài tập chứa `web/demo.js`, dữ liệu JavaScript và `web/docs/`. Không cần cài thư viện để mở báo cáo.

Từ thư mục chính, chạy `node demo-web/verify.mjs` để kiểm tra nội dung, tài nguyên và các thao tác. Chạy `node demo-web/server.mjs` để mở máy chủ cục bộ tại `http://localhost:3000` nếu cần.

Để đóng gói, chạy `python demo-web/package_demo.py`. Giải nén toàn bộ `AI_LAB_CT223H.zip` rồi mở `index.html`. Gói này chứa phần trình bày ngoại tuyến và các tài liệu tải từ web. Mã nguồn Python bài 03 nằm trong `03-logic/web/docs/logic-source.zip`.
