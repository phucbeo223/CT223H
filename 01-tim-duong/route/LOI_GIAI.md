# Route Planning — lời giải và minh chứng

Nguồn đề và mã khung: https://stanford-cs221.github.io/spring2025/assignments/route/index.html

## 1. Grid City

**1a.** Chi phí nhỏ nhất là n + m(m+1)/2. Đi lên n bước tại cột 0 rồi sang phải m bước. Mỗi đường phải có ít nhất n bước dọc giá ít nhất 1 và phải đi sang phải qua từng cột từ 0 đến m−1, lần lượt tốn 1 đến m. Đường trên đạt cận đó và là duy nhất: đi vòng thêm bước sẽ tăng phí, còn đi lên ở cột dương sẽ tốn hơn 1. Lập luận cũng áp dụng khi m hoặc n bằng 0.

**1b.** (i) Sai. Mỗi bước tốn ít nhất 1 nên chỉ có hữu hạn vị trí đạt được trong ngân sách bằng chi phí tối ưu. (ii) Sai. Chẳng hạn với đích (2,2) giá 5, UCS xét cả (−1,0) giá 1. (iii) Đúng. UCS lấy trạng thái theo chi phí đã đi tăng dần và dừng khi lấy đích ra, nên mọi trạng thái đã lấy ra có chi phí không vượt giá tối ưu.

**1c.** (i) Đúng. Sau khi thêm cạnh, mọi đường cũ vẫn khả dụng với giá cũ. (ii) Sai. Một cạnh trong thành phần liên thông khác không thể thuộc đường từ đầu tới đích dù giá thấp đến đâu. (iii) Sai. Nếu đường trực tiếp giá 5 và đường vòng có ba cạnh giá 1, ban đầu đường vòng thắng (3 so với 5). Để thấy nghiệm đổi hẳn, chọn cạnh trực tiếp giá 4: sau khi cộng 1 vào từng cạnh thì đường trực tiếp giá 5 và đường vòng giá 6.

## 2. Đích theo tag

**2a.** ShortestPathProblem trong submission.py lưu vị trí hiện tại. Mỗi hành động đi sang một nút kề và trả chi phí bằng chiều dài cạnh. UCS dừng ở vị trí đầu tiên được lấy ra có tag đích.

**2b. Hai truy vấn UCS trên dữ liệu Stanford.**

- Từ landmark=gates tới amenity=food, đích tìm được là Cantor Arts Center, dài 659,152 m. Nếu chỉ cần biết điểm có tag đồ ăn gần Gates nhất theo mạng đường, truy vấn này hữu ích vì không phải biết trước tên địa điểm. [Ảnh tuyến](minh_chung/2b_gates.png)
- Từ landmark=oval tới amenity=food, đích tìm được là Coupa Green Library, dài 625,183 m. Giả sử người đi muốn ăn cùng bạn tại Tresidder: tuyến này kết thúc ở một quán khác. Trong dữ liệu, cả hai nơi đều có amenity=food. Tag chung mô tả loại địa điểm nhưng bỏ sót yêu cầu gặp nhau tại một địa chỉ cụ thể. Có thể dùng landmark=tresidder cho nhu cầu đó. [Ảnh tuyến](minh_chung/2b_oval.png) · [Kết quả UCS](minh_chung/oval_food.json)

**2c.** Nếu nhiều người dùng cùng nhận một lối tắt, dòng người dồn vào đó có thể khiến chính họ phải đi chậm dù quãng đường ngắn. Người không dùng hệ thống nhưng thường xuyên qua lối đó cũng có thể gặp khó khăn khi sang đường. Có thể cập nhật chi phí cạnh theo mật độ người qua lại và phân bổ các yêu cầu sang những tuyến có thời gian gần tương đương.

## 3. Điểm ghé không có thứ tự cố định

**3a.** WaypointsShortestPathProblem lưu vị trí và tập tag còn thiếu. Khi bắt đầu hoặc tới nút mới, mô hình loại tất cả tag được đáp ứng tại đó. Đạt đích khi vị trí có endTag và tập còn thiếu rỗng.

**3b.** Cận trên là n × 2^k: n cách chọn vị trí và 2^k tập con của k tag. Trên một bản đồ cụ thể, một số tổ hợp có thể không đạt tới được.

**3c.** Từ landmark=gates tới landmark=rains, yêu cầu landmark=bookstore và amenity=food. Tuyến UCS dài 2.256,329 m. Dù danh sách đầu vào ghi nhà sách trước, đường thực tế ghé Coupa Green Library ăn trước rồi mới ghé nhà sách. Thứ tự đó phù hợp với mục tiêu giảm quãng đường, nhưng nếu quán chưa mở khi tới thì tuyến có thể bất tiện vì mô hình bỏ qua giờ mở cửa. [Ảnh tuyến có đánh số](minh_chung/3c_rains.png) · [Chuỗi nút và tag](results/home_via_stops_UCS.json)

**3d.** Giữa điểm trả khách và điểm đón tiếp theo, tài xế có thể chọn thêm nhà vệ sinh hoặc điểm dừng nghỉ. Chẳng hạn, tài xế dùng xe lăn có thể ưu tiên nơi có nhà vệ sinh tiếp cận được và tự chọn có chia sẻ nhu cầu này hay không. Công ty có thể lợi dụng tính năng để ưu tiên điểm dừng có đối tác trả phí, khiến tài xế phải đi xa hơn và còn ít thời gian nghỉ. Việc lưu lịch sử điểm nghỉ cùng thông tin sức khỏe cũng có thể làm lộ dữ liệu cá nhân.

## 4. A* và bằng chứng thực nghiệm

**4a.** aStarReduction thay giá cạnh u→v bằng c(u,v)+h(v)−h(u). Tổng trên đường đến v bằng g(v)+h(v)−h(start), nên UCS trên bài toán đã biến đổi xếp ưu tiên theo g+h.

**4b.** StraightLineHeuristic lấy khoảng cách đường chim bay nhỏ nhất tới các vị trí có tag đích. Đây là cận dưới của quãng đường qua mạng đường.

**4c.** NoWaypointsHeuristic tính trước khoảng cách ngắn nhất trên mạng đường tới một đích hợp lệ, bỏ ràng buộc ghé điểm khi ước lượng. Bỏ ràng buộc chỉ có thể làm chi phí tối ưu giảm hoặc giữ nguyên. Khi tìm tuyến thật, mô hình vẫn bắt buộc ghé đủ các tag.

Trong ca Gates → Rains có hai điểm ghé, ba thuật toán cùng tìm được 2.256,329 m. UCS xét 25.604 trạng thái, A* đường chim bay xét 8.477 và A* bỏ qua điểm ghé xét 4.864. Tổng thời gian trung vị tương ứng là 141,910 ms, 60,622 ms và 61,943 ms. Heuristic thứ hai xét ít trạng thái hơn nhưng cần thời gian tính trước. [Bảng kết quả](results/comparison.csv)

Các ảnh PNG trong minh_chung được vẽ từ tọa độ, cạnh và chuỗi nút thực của từng nghiệm UCS. Bảng benchmark gốc có ba tình huống × ba phương pháp × ba lần chạy. Truy vấn Oval là minh chứng riêng cho 2b. Log grader lưu 15,5/15,5 điểm công khai; sáu kiểm thử bổ sung đạt. Kết quả test ẩn do Gradescope chấm.
