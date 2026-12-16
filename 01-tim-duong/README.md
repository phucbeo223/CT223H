# 01 — Tìm đường đi tối ưu

[Hướng dẫn sửa code](SUA_CODE.md) · [Chạy thử](thu.py) · [Bảng tra cả ba bài](../ON_TAP.md)

**Mục tiêu** là tìm đường ngắn nhất trên bản đồ Stanford, kể cả khi phải ghé nhiều địa điểm. So sánh UCS với A* dùng khoảng cách đường chim bay và A* ước lượng chi phí còn lại khi bỏ qua ràng buộc ghé điểm.

**Kết quả** trên tuyến Gates → Rains có hai điểm ghé là 2.256,329 m ở cả ba cách. A* dùng ước lượng bỏ qua điểm ghé xét ít hơn khoảng 81% số trạng thái so với UCS. Tổng thời gian còn phụ thuộc bước chuẩn bị.

- [Lời giải](web/docs/route-solution.md) và [mã Python](web/docs/route-submission.py)
- [Bảng so sánh](web/docs/route-comparison.csv) và [số đo gốc](web/docs/route-raw-runs.json)
- `web/demo.js` chứa nội dung và phần phát lại tuyến đường. `web/figures/` chứa ảnh minh chứng.
- `route/` chứa mã tìm đường và bản đồ Stanford. `thu.py` chỉ cần osmium. Để xuất lại web cần thêm `route/results/` và `route/minh_chung/` trên máy gốc. Các tệp trong `web/docs/` là bản sao tại lúc xuất báo cáo.

Mở `index.html` ở thư mục chính và chọn **Xem demo** ở bài 01.

Bản đồ Stanford CS221 sử dụng dữ liệu © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), giấy phép ODbL.
