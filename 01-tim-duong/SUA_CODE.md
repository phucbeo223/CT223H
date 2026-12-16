# Bài 01 · Tìm đường

[Tra nhanh](../ON_TAP.md) · [Chạy thử](thu.py) · [Lời giải Python](route/submission.py) · [UCS](route/util.py)

## 1. Đổi đầu vào

Sửa dòng 4–8 của `thu.py` rồi bấm **1**. Mỗi dòng dưới đây là một thí nghiệm riêng với `HE_SO_H = 1`. Số đo thực lấy từ tổng chi phí các cạnh.

| Xuất phát | Đích | Điểm ghé | Thứ tự | Quãng đường đã kiểm tra |
| --- | --- | --- | --- | ---: |
| `gates` | `amenity=food` | `[]` | Không | 659,152 m |
| `oval` | `amenity=food` | `[]` | Không | 625,183 m |
| `gates` | `landmark=rains` | `[]` | Không | 2.005,439 m |
| `gates` | `landmark=rains` | nhà sách, ăn | Không | 2.256,329 m |
| `gates` | `landmark=rains` | nhà sách, ăn | Có | 2.539,332 m |
| `gates` | `landmark=rains` | ăn, nhà sách | Có | 2.256,329 m |

`XUAT_PHAT` dùng tên trần, ví dụ `"AOERC"` có phân biệt hoa thường. `DICH` và `DIEM_GHE` dùng tag đầy đủ. Xem [danh sách địa điểm](route/data/stanford-landmarks.json). Đi đến `amenity=food` cho phép chọn bất kỳ điểm ăn thỏa điều kiện. Để chỉ định đúng một nơi, dùng `landmark=tresidder`.

**Ba đường chạy khác nhau.** Sửa `getStanfordShortestPathProblem` dòng 79–80 hoặc `getStanfordWaypointsShortestPathProblem` dòng 148–150 nếu thầy yêu cầu sửa ví dụ 2b hoặc 3c trong `submission.py`. [run_project.py](route/run_project.py) dòng 60 tự tạo ba tình huống khác và ghi vào `results/`. [thu.py](thu.py) dòng 63 cũng tự tạo bài toán để chạy nhanh và không ghi tệp. Cả ba dùng chung các lớp trong `submission.py`.

Để chạy đúng hai hàm ví dụ vừa sửa, mở PowerShell tại thư mục chính rồi dùng lệnh sau. Hàm tạo bản đồ gốc dùng đường dẫn tương đối.

```powershell
Push-Location 01-tim-duong/route
..\.venv\Scripts\python.exe -c "import submission as s; from util import UniformCostSearch; p=s.getStanfordWaypointsShortestPathProblem(); u=UniformCostSearch(); u.solve(p); print(u.pathCost, u.numStatesExplored)"
Pop-Location
```

Thay tên hàm bằng `getStanfordShortestPathProblem` nếu sửa bài 2b.

## 2. Những câu hỏi về thuật toán

| Yêu cầu | Chỗ cần chỉ | Cách giải thích hoặc thay đổi |
| --- | --- | --- |
| Chỉ cần đến đúng đích | `submission.py:37–56` · `ShortestPathProblem` | Trạng thái chỉ cần vị trí. Đạt đích khi tag đích nằm trong danh sách tag tại nút. |
| Thêm điểm ghé bắt buộc | `submission.py:107–130` · `WaypointsShortestPathProblem` | Lưu `(location, remaining_tags)`. Lọc cả ở nút đầu và mỗi nút mới. Đến đích sớm mà còn thiếu tag thì tiếp tục tìm. |
| Tại sao dùng tuple đã sắp xếp? | `util.py:9`, `submission.py:107` | Tuple dùng được làm khóa. Cùng một tập tag chưa ghé phải cho cùng khóa. Với k tag khác nhau có tối đa n × 2ᵏ trạng thái. |
| Bắt buộc thứ tự | `thu.py:32–53` · `advance` và `OrderedRoute` | Giữ thứ tự nhập, chỉ xóa phần đầu đã thỏa. Đi ngang điểm sau trước lượt chưa được tính. Tối đa k+1 hậu tố cho mỗi vị trí. |
| UCS chọn nút tiếp theo ở đâu? | `util.py:111–154` và `PriorityQueue.update` dòng 167 | Lấy chi phí nhỏ nhất khỏi heap, lưu cha khi tìm được đường rẻ hơn, dừng khi lấy đích ra. Dừng ngay khi vừa thêm đích có thể cho kết quả sai. |
| Biến A* thành UCS | `submission.py:169–193` · `aStarReduction` | Chi phí mới là `c + h(v) − h(u)`. Cộng dồn được `g(v) + h(v) − h(start)`. Số hạng cuối không đổi giữa các đường. |
| Tại sao hai heuristic khác nhau? | `submission.py:200–224` và `231–298` | Một cách dùng đường chim bay gần nhất. Cách còn lại chạy UCS từ đích giả, bỏ ràng buộc ghé trong ước lượng. Bài toán chính vẫn kiểm tra điểm ghé. Đồ thị một chiều phải dùng cạnh đảo khi tính ngược. |
| Không có đường | `util.py:119–124`, [test_project.py](route/test_project.py) | Hàng đợi hết thì `pathCost` bằng `None`. Không cộng `actions` vào đường đi trước khi kiểm tra. |

**Thử giảm sức mạnh của heuristic.** Tuyến Gates → Rains có hai điểm ghé tự do, giữ nguyên chi phí 2.256,329 m. Đặt `HE_SO_H` lần lượt bằng 1, 0.5 và 0. A* dùng ước lượng bỏ điểm ghé xét lần lượt 4.864, 14.297 và 25.604 trạng thái. Ở 0, UCS cũng xét 25.604. Bước chuẩn bị heuristic vẫn có thể tốn thời gian. Không tự nhân h quá 1 rồi khẳng định còn tối ưu.

**Bẫy hay gặp.** Với UCS trực tiếp, `pathCost` là chi phí thật. Với A* đã quy đổi, phải dùng `getTotalCost(path, city)`. So sánh cùng đầu vào, kiểm tra ghé đủ điểm bằng `checkValid` và so sánh số mét với UCS. Nếu bắt buộc thứ tự, cần kiểm tra riêng thứ tự như trong `thu.py`.

## 3. Nếu thầy cấm một đoạn đường

Trong `thu.py`, sau `city = load_map()` và trước `solve(...)`, xóa hai chiều của cạnh bị cấm trên bản đồ trong bộ nhớ. Dùng hai mã nút **kề nhau** theo yêu cầu. Để thử với cạnh đầu tiên của tuyến gốc, thay dòng gọi `rows = solve(...)` trong khối `try` bằng đoạn sau, giữ cùng mức thụt lề.

```python
import json
city = load_map()
saved = (ROOT.parent / "web/data.js").read_text(encoding="utf-8")
routes = json.loads(saved.split("=", 1)[1].strip().removesuffix(";"))["routes"]
route = next(r for r in routes if r["scenario"] == "home_via_stops" and r["algorithm"] == "UCS")
u, v = route["path"][:2]
del city.distances[u][v]
del city.distances[v][u]
rows = solve(city, XUAT_PHAT, DICH, DIEM_GHE, THEO_THU_TU, HE_SO_H)
```

Đã thử cấm cạnh `5060846126 ↔ 6333452711` trên tuyến mặc định. Cả ba phương pháp đều tìm được đường dài 2.369,935 m. Cấm cạnh không thể làm đường tối ưu ngắn hơn. Kết quả có thể giữ nguyên nếu có tuyến khác cùng chi phí, dài hơn hoặc không còn đường. Không sửa tệp bản đồ. Chạy lại từ đầu sẽ nạp lại bản đồ.

## 4. Kiểm thử từ thư mục chính

```powershell
.\01-tim-duong\.venv\Scripts\python.exe -m unittest discover -s 01-tim-duong/route -p test_project.py -v
```

Sáu ca bao gồm xuất phát đã thỏa đích, một nút có nhiều tag, đích bị tách rời, thiếu tag đích, điểm ghé không tới được và nhiều đích cùng tag. Bản đồ do Stanford CS221 cung cấp, dữ liệu © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
