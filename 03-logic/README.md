# CT223H · Bài 03 · Từ ngôn ngữ đến logic

[Mã lời giải](CS221_HW7_Logic/submission.py) · [Bộ chấm](CS221_HW7_Logic/grader.py) · [Tự luận](CS221_HW7_Logic/hw7_logic_writeup.tex) · [Nhật ký chạy lại](tests.txt)

## Chạy từ thư mục gốc

Grader Stanford CS221 khuyến nghị Python 3.12. Không cần cài thêm thư viện. Giữ thư mục models vì các tệp nhỏ này chứa đáp án để kiểm tra công thức.

~~~powershell
python -X utf8 thu.py
cd CS221_HW7_Logic
python -X utf8 run_checked_grader.py
~~~

## Đánh giá

Đạt 35/35 kiểm thử mã nguồn tại máy, tương ứng 30/30 điểm chính và 6/6 điểm cộng. Chạy bằng Python 3.14.2 có cảnh báo phiên bản. Phần tự luận chưa chấm.

Trong bài toán người nói dối, chỉ 1 trong 256 phép gán thỏa mãn toàn bộ giả thiết. Mark gây sự cố và Susan nói thật. Có thể đổi giả thiết ở đầu thu.py rồi chạy lại để kiểm tra kết luận.

Mã khung của Stanford CS221. Thư viện logic và phân tích ngôn ngữ do Percy Liang viết. Demo web tổng hợp nằm trên nhánh main.
