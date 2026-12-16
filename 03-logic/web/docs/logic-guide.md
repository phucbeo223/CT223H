# Chủ đề 3 — From Language to Logic

Tích hợp từ file `CS221_HW7_Logic.zip` được cung cấp ngày 16/12/2026. Bài tập gốc: CS221 Autumn 2025, HW7. Thư viện logic và parser có ghi tác giả Percy Liang.

## Nội dung

1. Logic mệnh đề: ba câu về mùa hè/mưa, ướt/vòi phun và ngày/đêm.
2. Logic vị từ: cha/mẹ, người không có con, quan hệ cha và quan hệ cháu gái.
3. Liar puzzle: tìm người làm sập server với bốn phát biểu và hai giả thiết “đúng một”.
4. Chẵn/lẻ: sáu tiên đề và chứng minh mỗi số có một số chẵn lớn hơn.
5. Semantic parsing: ba quy tắc tạo công thức từ câu tiếng Anh.
6. Tự luận về khả năng giải thích.
7. Tự luận về soundness và completeness.

## Kịch bản demo 4–5 phút

- Vào Tổng quan, nêu mục tiêu và phạm vi kết quả grader.
- Trong Demo & kết quả, chọn 1a. Bật Summer và California, rồi bật Rain để tạo một phản ví dụ.
- Chọn 1c, thử cả Day và Night: công thức sai vì yêu cầu XOR.
- Ở logic vị từ, chọn Person(jon), tắt Parent(jon,garfield): công thức 2a sai. Tắt mọi Person: công thức phổ quát đúng vì tiền đề không thỏa.
- Ở liar puzzle, giữ đề gốc: có đúng một mô hình, Mark gây sự cố và Susan nói thật. Đổi số người nói thật hoặc bỏ một phát biểu để xem số mô hình thay đổi; không kết luận thủ phạm khi không đủ thông tin hoặc KB mâu thuẫn.
- Nhập x=4 rồi x=5 để minh họa hai trường hợp của chứng minh số chẵn lớn hơn.
- So sánh `Every person likes some cat.` và `There is some cat that every person likes.`: ∀x∃y khác ∃y∀x.
- Mở log grader hoặc mã nguồn trong mục Tài liệu.

## Cách chạy bài Python gốc

Tải `logic-source.zip`, giải nén và mở terminal tại thư mục `CS221_HW7_Logic`.

```powershell
py -3.12 run_checked_grader.py --json basic
py -3.12 nli.py --inference modelChecking
```

Nếu không có Python launcher, dùng `python` thay `py -3.12`. Đề yêu cầu Python 3.12; máy tích hợp dùng Python 3.14.2 và grader đã phát cảnh báo phiên bản. Xem cảnh báo trong `logic-grader.txt` và phiên bản xuất dữ liệu trên web.

Không cần thư viện ngoài với bộ từ vựng cơ sở. Trong NLI có thể thử:

```text
Every person likes some cat.
Jon is a person.
Jon likes some cat?
```

Gói tải giữ mã nguồn và mô hình kiểm tra, loại `.git`, `.venv`, cache Python và metadata macOS. `run_checked_grader.py` là wrapper bổ sung khi tích hợp, giới hạn các lớp được nạp từ dữ liệu mô hình; lời giải `submission.py` không bị sửa.

## Kết quả và cách hiểu

Grader cục bộ: **30/30 điểm code chính + 6/6 điểm code bổ sung**, gồm 35 kiểm tra. Chưa chấm tự luận 6–7. Đây không phải điểm toàn bài hoặc điểm xác nhận của Gradescope.

Bài người nói dối có một mô hình thỏa toàn bộ sáu giả thiết:

```text
CrashedServer(mark) = True
TellTruth(susan) = True
Các atom còn lại = False
```

Nói “bỏ một phát biểu” trên web là gỡ công thức tương đương liên kết TellTruth với phát biểu đó; không tự giả định người nói còn thật hay giả.

## Phạm vi demo trình duyệt

- Bảng chân trị, kiểm tra công thức trên miền hai đối tượng và bài liar được tính trực tiếp bằng JavaScript từ AST xuất ra từ lời giải Python.
- Kiểm tra miền hữu hạn giả định atom không được chọn là sai trong mô hình đang xét. Đây không phải kết luận entailment từ một KB mở.
- Bài liar chỉ kết luận đúng/sai chắc chắn khi có ít nhất một mô hình thỏa giả thiết; khi không có mô hình, giao diện báo mâu thuẫn và không quy kết người nào.
- Parser trình duyệt hỗ trợ ba quy tắc lời giải và các mẫu cơ sở trên danh từ cat/tabby/mammal/person, động từ likes/feeds, tên Jon/Garfield/Pluto. Parser không thực hiện ASK/TELL lên KB hội thoại; NLI Python có đầy đủ luồng này.
- Minh họa chẵn/lẻ dùng giá trị x hữu hạn; chứng minh tổng quát nằm ở Cách làm. Các tiên đề gốc không thêm tính phi phản xạ hay bất đối xứng của Larger.
- Cả ba chủ đề mở được trực tiếp qua `index.html`, không cần máy chủ hoặc Internet.

## Xuất lại dữ liệu

Từ thư mục repo, với dự án gốc trong `03-logic/CS221_HW7_Logic`:

```powershell
cd 03-logic/CS221_HW7_Logic
python run_checked_grader.py --json basic
cd ../..
python 03-logic/prepare.py
node demo-web/verify.mjs
```

Exporter xuất AST, bảng chân trị, đánh giá sáu giả thiết cho toàn bộ 256 phép gán liar, 24 ví dụ logic vị từ và 128 trường hợp của ba quy tắc grammar để kiểm chứng bản JavaScript độc lập với Python.
