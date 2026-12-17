# CT223H · Sửa code khi báo cáo

**Mở `CHAY_THU.bat` → nhấn 6 → mở `ON_TAP.md` trong VS Code, nhấn Ctrl+Shift+V để đọc.** Giữ cửa sổ menu mở. Sửa biến ở đầu tệp, nhấn Ctrl+S, quay lại menu và bấm số tương ứng. Mỗi lần chạy dùng một tiến trình Python mới.

Đây là những tình huống dự kiến dựa trên mã nguồn. Ưu tiên tập các dòng in đậm. Khi thầy thay đề, hãy nêu điều kiện mới, dự đoán kết quả, sửa một chỗ rồi chạy đối chiếu.

## Tra nhanh trong lúc trình bày

| Nếu được yêu cầu | Mở tệp và sửa | Phím | Điều cần kiểm tra |
| --- | --- | --- | --- |
| **Cho đi thẳng Gates → Rains** | [01/thu.py](01-tim-duong/thu.py) · `DIEM_GHE = []` | 1 | Quãng đường giảm từ 2.256,329 xuống 2.005,439 m. |
| **Buộc ghé nhà sách trước chỗ ăn** | Khôi phục danh sách gốc, đặt `THEO_THU_TU = True` | 1 | Tăng lên 2.539,332 m. Chỉ đảo danh sách ở bài gốc không ép được thứ tự. |
| **Chứng minh UCS là A* khi h = 0** | Khôi phục `THEO_THU_TU = False` và đặt `HE_SO_H = 0` | 1 | Cả ba cùng xét 25.604 trạng thái, quãng đường không đổi. |
| **Đổi tiêu chí chọn mô hình** | [02/thu.py](02-phan-loai-da/thu.py) · đổi `XEP_THEO` giữa `"Accuracy"` và `"Macro-F1"`, giữ `"before"` (0%) | 2 | Dẫn đầu đổi từ ViT-B/16 sang Swin-T. |
| **Tính recall cho một nhãn** | `NHAN = "mel"`, `MO_HINH = "ViT-B/16"`, `XEP_THEO = "Recall"` | 2 | Ở 0% nhận đúng 58/102 ảnh mel. Ở 80% nhận đúng 67/102 ảnh mel. |
| **Thử đóng băng 50%** | [02/thu_train.py](02-phan-loai-da/thu_train.py) · `FREEZE = 0.50` | 4 | Với MobileNetV3-Small, 758.928/1.517.856 tham số backbone được giữ cố định. Kiểm tra bias thay đổi sau bước cập nhật. |
| **Nếu có 2 người nói thật** | [03/thu.py](03-logic/thu.py) · `SO_NGUOI_NOI_THAT = 2` | 3 | Có 2 nghiệm, người gây sự cố có thể là John hoặc Susan. |
| **Thay XOR bằng OR** | `DUNG_OR_THUONG = True` | 3 | Chỉ dòng Day = Night = 1 đổi từ 0 sang 1. |
| **Đổi “mỗi người thích một con mèo” thành “có một con mèo mọi người đều thích”** | `CAU = "There is some cat that every person likes."` | 3 | Công thức bắt đầu bằng Exists thay vì Forall. |

**Phím 5** chạy các ca kiểm tra với đầu vào cố định, độc lập với biến thử ở đầu tệp. Phím 0 thoát. Để trở lại đề gốc sau khi sửa, dùng Ctrl+Z rồi Ctrl+S trong đúng tệp đã thay đổi. Nếu sửa logic của thuật toán, quay lại đề gốc trước khi mong các kiểm thử cũ đều đạt.

## Đọc sâu theo bài

1. [Tìm đường](01-tim-duong/SUA_CODE.md) · trạng thái, thứ tự, heuristic, cạnh bị cấm và kiểm tra tối ưu.
2. [Phân loại ảnh](02-phan-loai-da/SUA_CODE.md) · ma trận, chia dữ liệu, đóng băng, learning rate và chọn mô hình.
3. [Logic](03-logic/SUA_CODE.md) · đổi công thức, lời khai, lượng từ, ngữ pháp và chẵn lẻ.

**Phím tắt VS Code** · Ctrl+P rồi gõ đường dẫn kèm số dòng, ví dụ `01-tim-duong/route/submission.py:118`. Nếu số dòng xê dịch, dùng Ctrl+F tìm tên hàm. Có hai tệp `submission.py`, hãy kiểm tra tên thư mục trước khi sửa. Nếu VS Code ẩn tệp trong kho Git riêng của bài 02, dùng Ctrl+O để mở đường dẫn đầy đủ.

## Nếu thầy yêu cầu sửa giao diện

| Muốn thay | Mở tệp | Tìm |
| --- | --- | --- |
| Trang mặc định, thuật toán, mẫu ảnh, mô hình, chỉ số | [demo-web/app.js](demo-web/app.js) | `const state` ở dòng 7 cho các lựa chọn. `render` chọn trang theo phần sau dấu #. |
| Đổi nội dung trong bảng trang chủ | `web/demo.js` ở từng bài | `title`, `objective`, `method`, `result`, `detail`. Đây là tóm tắt mốc báo cáo đã lưu. |
| Nét vẽ, tốc độ phát tuyến | [01/web/demo.js](01-tim-duong/web/demo.js) | `drawMap` và `duration=2400` trong `replay`, đơn vị mili giây |
| Cột sắp xếp, biểu đồ, ma trận, ảnh mẫu | [02/web/demo.js](02-phan-loai-da/web/demo.js) | `comparisonTable`, `comparisonChart`, `matrixMarkup`, `sampleMarkup` |
| Số người nói thật mặc định | [03/web/demo.js](03-logic/web/demo.js) | `logicState` dòng 23, ví dụ `truthCount:'2'`. Nút khôi phục đưa về giả thiết đề gốc. |
| Kiểu chữ và bố cục | [demo-web/styles.css](demo-web/styles.css) | `body`, `.report-row`, `.panel` |

**Phân biệt khi demo.** Sửa JavaScript hoặc CSS thì lưu và Ctrl+F5. Sửa Python thì chạy lại Python và đọc kết quả ở cửa sổ lệnh. Ba tệp `thu.py` không ghi kết quả vào web. Web bài 01 và 02 đọc kết quả đã lưu. Web bài 03 có bộ tính JavaScript riêng. Không cần thay số trên giao diện để minh họa một biến thể. Sau khi chỉnh web, chạy `node demo-web/verify.mjs` tại thư mục chính.

## Trên máy khác

Mở web chỉ cần giải nén gói demo. Để sửa code, tải **cả kho Git**. Các lệnh dưới đây chạy ở thư mục chính trên Windows với Python 3.12 trở lên. Máy đã chuẩn bị có sẵn môi trường cho bài 01, chỉ cần chạy menu.

```powershell
python -m venv 01-tim-duong/.venv
.\01-tim-duong\.venv\Scripts\python.exe -m pip install osmium==4.3.1
.\CHAY_THU.bat
```

Phím 2 và 3 chỉ cần Python. Phím 4 cần dự án SkinCancerViT đầy đủ, môi trường PyTorch và ảnh train trên máy gốc. Các chức năng khác không cần GPU. Không chạy cả quá trình huấn luyện khi chỉ cần giải thích một thay đổi.
