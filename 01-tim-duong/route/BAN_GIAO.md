# Hướng dẫn nhận và tích hợp Route Planning

Giải nén ZIP và mở terminal trong thư mục `route`.
Mã nguồn, dữ liệu và kết quả demo được giữ nguyên. Không kèm môi trường .venv của máy cũ.

## Cài đặt trên Windows (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest test_project -v
.\.venv\Scripts\python.exe run_project.py
```

Đọc thêm HUONG_DAN_CHAY.md và README.md. Kết quả có sẵn trong results/;
chạy run_project.py sẽ tạo lại các kết quả. Có thể mở results/index.html để xem demo có sẵn.

## Các file cần chú ý khi tích hợp

- submission.py: mô hình bài toán và các heuristic tìm đường.
- util.py: thuật toán UCS và các kiểu hỗ trợ.
- mapUtil.py và data/: đọc bản đồ và dữ liệu Stanford.
- run_project.py: ví dụ phối hợp các thành phần và xuất kết quả.
- visualization.py: hiển thị bản đồ.
- test_project.py, grader.py, graderUtil.py: kiểm tra chương trình.

Giữ cấu trúc thư mục và chạy từ thư mục route để các đường dẫn dữ liệu tương đối hoạt động.
Khi ghép vào project khác, kiểm tra import và đường dẫn data/; tham khảo run_project.py
để nối phần tìm đường vào luồng xử lý của project đích.

Mã khung và dữ liệu có nguồn Stanford như ghi trong tài liệu gốc; giữ thông tin nguồn khi bàn giao.
Gói ZIP được kiểm tra tính toàn vẹn khi nén, không phải một lần chạy lại kiểm thử thuật toán.
