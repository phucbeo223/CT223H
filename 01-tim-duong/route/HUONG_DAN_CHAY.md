# Route Planning: bản chạy hoàn chỉnh

Mở PowerShell tại thư mục chứa file này. Python của dự án là `.venv\Scripts\python.exe` (3.12).

## Chạy lại toàn bộ thử nghiệm

```powershell
.\.venv\Scripts\python.exe run_project.py
```

Lệnh chạy 3 tình huống, mỗi tình huống dùng UCS, A* đường chim bay và A* bỏ qua điểm ghé. Mỗi tổ hợp chạy 3 lần với heuristic mới; kiểm tra đường hợp lệ và chi phí bằng UCS. Không mở trình duyệt tự động.

Đầu ra trong `results/`:
- `comparison.csv`: trung vị thời gian, khoảng cách thực và số trạng thái lấy ra xét.
- `raw_runs.json`: số đo từng lần, dùng để kiểm chứng số liệu tổng hợp.
- `environment.json`: phiên bản môi trường và phương pháp đo.
- 9 file JSON tuyến đường và 9 bản đồ HTML tương ứng. HTML chứa Plotly, không cần máy chủ hoặc tải bản đồ nền; tọa độ trên trục là kinh độ/vĩ độ.

Ví dụ mở tuyến có điểm ghé:

```powershell
Start-Process .\results\home_via_stops_Astar_no_waypoints.html
```

## Chạy bộ kiểm tra

```powershell
.\.venv\Scripts\python.exe grader.py
.\.venv\Scripts\python.exe -m unittest test_project -v
```

Lần kiểm tra hiện tại: 15,5/15,5 điểm công khai; 6 kiểm tra bổ sung đạt. Bộ kiểm tra ẩn không xác nhận tính đúng của đáp án khi chạy tại máy. Đây không phải điểm toàn bài hoặc điểm chấm chính thức.

## Các phần đã làm

- `submission.py`: mô hình tìm đường theo tag; bộ nhớ các tag chưa ghé; A* qua biến đổi chi phí; hai heuristic và ví dụ Stanford.
- `run_project.py`: thực nghiệm tái lập, kiểm chứng đường đi, đo thời gian, lưu số liệu và bản đồ.
- `test_project.py`: kiểm tra không có đích/không thể đến đích, điểm ghé không thể tới, nhiều đích, nhiều tag cùng địa điểm, quay lại điểm đầu và yêu cầu được thỏa ngay tại điểm đầu.
- UCS, dữ liệu Stanford, mã đọc bản đồ và grader thuộc mã khung Stanford, không phải phần tự xây dựng.

## Cách đọc kết quả

Khoảng cách báo cáo được cộng từ các cạnh thật của bản đồ, không dùng chi phí đã biến đổi của A*. `states` bao gồm đích được lấy ra xét nhưng không bao gồm trạng thái xét lúc chuẩn bị heuristic. `setup_ms` bao gồm chuẩn bị heuristic; `search_ms` là tìm kiếm; `total_ms` gồm cả hai. Mỗi cột là trung vị độc lập nên tổng hai trung vị thành phần có thể khác trung vị tổng.

Không tính tải bản đồ, kiểm chứng đường hoặc xuất HTML vào thời gian thuật toán. Heuristic đường chim bay tính lười và cache trong một lần chạy, nên chi phí tính lúc tìm kiếm nằm trong `search_ms`.

A* có thể xét ít trạng thái nhưng tổng thời gian vẫn cao hơn UCS do chi phí chuẩn bị. Không kết luận A* luôn nhanh hơn. Dữ liệu tĩnh không biểu diễn giao thông trực tiếp, an toàn, giờ mở cửa hoặc khả năng tiếp cận.

## Tài liệu bàn giao

Xem [lời giải câu 1–4](LOI_GIAI.md) và ảnh tuyến trong thư mục minh_chung/.

