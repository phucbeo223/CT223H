# CT223H · Bài 01 · Tìm đường trên bản đồ Stanford

[Lời giải](route/LOI_GIAI.md) · [Mã nguồn](route/submission.py) · [So sánh](route/results/comparison.csv) · [Số đo từng lần](route/results/raw_runs.json)

## Chạy từ thư mục gốc

Dùng môi trường Python riêng. Grader Stanford khuyến nghị Python 3.12. Lần kiểm tra này dùng 3.14.2 và có cảnh báo phiên bản.

~~~powershell
python -m pip install -r route/requirements.txt
python -X utf8 thu.py
cd route
python -m unittest test_project -v
python -X utf8 grader.py
~~~

## Đánh giá

Đạt [6/6 kiểm thử bổ sung](tests.txt) và [15,5/15,5 điểm công khai](grader.txt). Test ẩn tại máy chỉ kiểm tra lỗi chạy và giới hạn thời gian.

Ở cả ba tình huống đã lưu, hai biến thể A* tìm được đường hợp lệ có cùng độ dài với UCS. Chạy lại Gates → Rains qua nhà sách và điểm ăn uống cho kết quả 2.256,329 m. A* bỏ qua điểm ghé khi ước lượng xét 4.864 trạng thái, giảm 81% so với 25.604 của UCS. Chi phí chuẩn bị heuristic có thể khiến A* chậm hơn trên tuyến ngắn như nearest_food.

Chạy python run_project.py trong route để tạo lại số đo và bản đồ HTML lớn. Các tài liệu gốc trong route có thể nhắc đến hình minh chứng đã lược bỏ. Bản đồ nhỏ đi kèm dùng dữ liệu © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Mã khung của Stanford CS221.
