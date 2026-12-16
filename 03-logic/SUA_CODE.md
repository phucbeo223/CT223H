# Bài 03 · Từ ngôn ngữ đến logic

[Tra nhanh](../ON_TAP.md) · [Chạy thử](thu.py) · [Lời giải Python](CS221_HW7_Logic/submission.py) · [Bộ tính trên web](web/logic-engine.js)

## 1. Thay số người nói thật hoặc bỏ lời khai

Mở `thu.py` dòng 4–8, Ctrl+S rồi bấm **3**. Để `None` khi muốn dùng quy tắc gốc trong `submission.liar()`. Từng dòng dưới đây thay **một điều kiện** từ đề gốc.

| Thay đổi | Số nghiệm | Kết luận |
| --- | ---: | --- |
| Giữ nguyên | 1 | Susan nói thật, Mark gây sự cố. |
| `SO_NGUOI_NOI_THAT = 2` | 2 | Mark và Susan nói thật thì John gây sự cố. Mark và Nicole nói thật thì Susan gây sự cố. |
| `SO_NGUOI_NOI_THAT = 3` | 1 | Mark, John và Susan nói thật. Nicole gây sự cố. |
| `SO_NGUOI_NOI_THAT = 0` hoặc `4` | 0 | Susan phủ định lời Nicole nên không thể cả hai cùng đúng hoặc cùng sai. |
| `SO_NGUOI_GAY_SU_CO = 2` | 2 | Hai cặp là Mark với John hoặc Mark với Susan. Mark xuất hiện trong mọi nghiệm. |
| `BO_LOI_KHAI = ["mark"]` | 3 | Người gây sự cố có thể là John, Mark hoặc Susan. Vẫn giữ Mark trong miền 4 người. |

**Tại sao 256?** Có 4 biến nói thật và 4 biến gây sự cố, tổng cộng 2⁸ phép gán. Nếu lọc trước đúng một người nói thật và một người gây sự cố thì chỉ còn 4 × 4 = 16 ứng viên trước khi xét bốn phát biểu. Trong `thu.py:32`, `models` duyệt các phép gán và kiểm tra công thức lấy từ mã gốc. Nếu thay số lượng, phải thay ràng buộc cũ, không giữ đồng thời “đúng một” và “đúng hai”.

**Giải bằng lời.** Susan và Nicole trái ngược nhau nên người nói thật duy nhất phải là một trong hai. Mark nói sai khi phủ nhận mình gây sự cố, do đó Mark là người gây sự cố. Vì chỉ một người gây sự cố, lời Nicole đổ cho Susan sai. Susan nói thật. Lời John cũng sai.

**Nếu đổi chính phát biểu**, mở `CS221_HW7_Logic/submission.py:146–184`. Ví dụ John đổi sang nói “Mark gây sự cố” thì thay đối số của `CrashedServer` ở dòng 163 từ `nicole` thành `mark`. Giữ `Equiv` để lời nói và biến nói thật có cùng giá trị. Với các điều kiện gốc, biến thể này vô nghiệm vì Mark buộc phải gây sự cố, làm John cũng nói thật. Dùng `None` cho hai biến số lượng khi kiểm tra công thức gốc.

## 2. Đổi toán tử, vị từ và lượng từ

| Yêu cầu | Chỗ sửa trong `CS221_HW7_Logic/submission.py` | Ví dụ phân biệt |
| --- | --- | --- |
| XOR thành OR | `formula1c` dòng 33–38, thay bằng `return Or(Day, Night)` | Chỉ dòng (1,1) đổi. Có thể thử bằng `DUNG_OR_THUONG = True` mà không sửa gốc. |
| “Khi và chỉ khi” thành “nếu” | `formula1b` dòng 28, thay `Equiv` bằng `Implies` đúng chiều | Với `Wet=False`, `Rain=True`, `Sprinklers=False`, công thức `Wet → (Rain ∨ Sprinklers)` đúng nhưng tương đương sai. `thu.py` chỉ in bảng 1c. Để xem 1b, dùng tab Demo và chọn 1b cho đề gốc. |
| Mỗi người có cha/mẹ → có một người là cha/mẹ của mọi người | `formula2a` dòng 57 | Công thức ban đầu ∀x∃y cho phép y khác nhau. Biến thể ∃y∀x yêu cầu một y chung. Xem đoạn bên dưới. |
| Cha thành mẹ | `formula2c` dòng 78–94 | Đổi cả định nghĩa và nơi gọi `Father → Mother`, `Male → Female`. `Parent(x,y)` nghĩa là y là cha/mẹ của x, nên kiểm tra giới tính của y. |
| Đổi từ cháu gái sang cháu trai | `formula2d` dòng 100–125 | Đổi vị từ đích và giới tính của y. Giữ `Child(x,z) ∧ Child(z,y)` với cùng một z. |
| Tìm số lẻ lớn hơn x | `ints` dòng 288, đổi `Even("$y")` thành `Odd("$y")` | x chẵn thì lấy số kế tiếp. x lẻ thì lấy hai bước, dùng tính bắc cầu của Larger. `thu.py` in truy vấn, phần chứng minh giải thích bằng lời. |

Ví dụ sửa `formula2a` trong trường hợp yêu cầu y cũng phải là người. Giữ hai hàm cục bộ `Person` và `Parent` rồi thay phần `return`.

```python
return Exists("$y", And(
    Person("$y"),
    Forall("$x", Implies(Person("$x"), Parent("$x", "$y")))
))
```

Phát biểu này bao gồm chính y trong “mọi người”. Nếu thầy nói “mọi người khác”, phải thêm điều kiện x ≠ y vào vế trái. Ví dụ phân biệt hai thứ tự lượng từ dễ hơn là hai người thích hai con mèo khác nhau và không có con mèo chung.

## 3. Nếu thay câu tiếng Anh hoặc thêm từ

- Đặt `CAU = "Every person likes some cat."`. Hàm `create_rule1` dòng 306 tạo ∀x∃y.
- Đặt `CAU = "There is some cat that every person likes."`. Hàm `create_rule2` dòng 329 tạo ∃y∀x.
- Đặt `CAU = "If a person likes a cat then the former feeds the latter."`. Hàm `create_rule3` dòng 353 giữ đúng former = x và latter = y.
- Muốn thêm danh từ `dog`, thêm vào danh sách `Noun` trong [nlparser.py](CS221_HW7_Logic/nlparser.py) dòng 220. Thử `Every person likes some dog.` bằng **3**. Nếu cần cập nhật trình duyệt, thêm cùng từ vào `nouns` ở `web/logic-engine.js:66` và sửa phần mô tả từ vựng ở `web/demo.js`. Không bỏ dấu chấm hoặc dấu hỏi.

**Đừng nhầm cách kiểm tra.** `thu.py` in công thức 2a và truy vấn số nguyên, không chứng minh mọi công thức. Web tính logic trên miền hữu hạn. Ví dụ người nói dối trên web dùng bốn phát biểu và hai bộ lọc số lượng ở `web/logic-engine.js:49`. Sửa Python không tự thay phần hiển thị trên web. Cần sửa cả nội dung lời khai hoặc nhãn công thức nếu đổi đề lâu dài.

## 4. Sau khi hoàn nguyên đề gốc

```powershell
python -X utf8 03-logic/CS221_HW7_Logic/run_checked_grader.py --json basic
```

Lệnh trên ghi lại `grader-basic.json` trong thư mục Python. Dùng phím 5 nếu chỉ muốn kiểm tra nhanh mà không ghi kết quả. Mốc đã lưu là 30/30 điểm chính và 6/6 điểm bổ sung, tổng 35 kiểm thử code, chưa chấm tự luận. Grader kiểm tra đề gốc. Nếu thay yêu cầu, hãy dùng ví dụ mới để xác nhận trước khi trở lại bản gốc.
