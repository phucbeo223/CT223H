# CS221 HW7 — From Language to Logic

Mã nguồn bài làm gốc từ `CS221_HW7_Logic.zip`, được tích hợp vào Chủ đề 3 của website CT223H AI Lab. Mã khung Stanford CS221, thư viện logic và semantic parser ghi tác giả Percy Liang. Lời giải nằm trong `submission.py`; tự luận phần 6–7 nằm trong `hw7_logic_writeup.tex`.

## Chạy

Theo đề, dùng Python 3.12; không có dependency bắt buộc.

```powershell
py -3.12 run_checked_grader.py --json basic
py -3.12 nli.py --inference modelChecking
```

Wrapper `run_checked_grader.py` được bổ sung khi tích hợp, chỉ cho nạp các lớp mô hình dữ liệu của thư viện logic. `grader.py` và lời giải giữ nguyên.

## Kết quả cục bộ

35 kiểm tra code đạt: 30/30 điểm chính và 6/6 điểm bổ sung. Xem `grader-basic.json` và `grader-output.txt`. Phần tự luận chưa được chấm. Máy tích hợp dùng Python khác 3.12, grader có cảnh báo trong nhật ký.

Nghiệm liar puzzle: Mark làm sập server; Susan nói thật. Truy vấn số chẵn lớn hơn được suy ra từ sáu tiên đề.

## Mở website

Quay về thư mục repo và mở `index.html`, chọn Chủ đề 3 → Demo & kết quả. Demo web chạy offline; xem [hướng dẫn chi tiết](../demo-web/assets/docs/logic-guide.md).

Các thư mục Git lồng nhau, môi trường .venv, cache Python và metadata macOS từ ZIP đã được loại khỏi bản tích hợp.
