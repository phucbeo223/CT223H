"""Thử công thức, giả thiết và câu tiếng Anh với bộ suy luận gốc."""

# SỬA Ở ĐÂY. None dùng điều kiện trong submission.py, số 0..4 thay điều kiện đó.
SO_NGUOI_NOI_THAT = None
SO_NGUOI_GAY_SU_CO = None
BO_LOI_KHAI = []  # Ví dụ ["john"] hoặc ["mark", "susan"]
DUNG_OR_THUONG = False  # True thay công thức 1c bằng OR bao hàm
CAU = "Every person likes some cat."
JOHN_TO_CAO = None  # None giữ lời khai gốc. Thử "mark" thay cho Nicole.

import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "CS221_HW7_Logic"))
import logic
import nlparser
from CS221_HW7_Logic import submission

PEOPLE = ("mark", "john", "nicole", "susan")


def truth_table(use_or):
    day, night = logic.Atom("Day"), logic.Atom("Night")
    formula = logic.Or(day, night) if use_or else submission.formula1c()
    for d, n in product((0, 1), repeat=2):
        facts = {atom for atom, flag in [(day, d), (night, n)] if flag}
        yield d, n, int(logic.interpret_form(formula, facts))


def models(truth_count=None, culprit_count=None, ignored=(), john_accuses=None):
    rules, _ = submission.liar()
    if john_accuses is not None:
        if john_accuses not in PEOPLE or "john" in ignored:
            raise ValueError(f"Giữ lời John và chọn một tên trong {PEOPLE}.")
        rules[1] = logic.Equiv(logic.Atom("TellTruth", "john"),
                               logic.Atom("CrashedServer", john_accuses))
    if set(ignored) - set(PEOPLE):
        raise ValueError(f"Tên hợp lệ: {PEOPLE}")
    if any(n is not None and n not in range(5) for n in [truth_count, culprit_count]):
        raise ValueError("Số người phải là 0..4 hoặc None.")
    keep = [rule for name, rule in zip(PEOPLE, rules[:4]) if name not in ignored]
    if truth_count is None:
        keep.append(rules[4])
    if culprit_count is None:
        keep.append(rules[5])
    domain = [logic.Constant(p) for p in PEOPLE]
    grounded = [logic.universal_interpret(f) for f in logic.propositionalize(keep, domain)]
    for bits in product((False, True), repeat=8):
        if truth_count is not None and sum(bits[:4]) != truth_count:
            continue
        if culprit_count is not None and sum(bits[4:]) != culprit_count:
            continue
        truth = [p for p, b in zip(PEOPLE, bits[:4]) if b]
        guilty = [p for p, b in zip(PEOPLE, bits[4:]) if b]
        facts = {logic.Atom("TellTruth", p) for p in truth}
        facts.update(logic.Atom("CrashedServer", p) for p in guilty)
        if all(f if isinstance(f, bool) else logic.interpret_form(f, facts) for f in grounded):
            yield truth, guilty


def parse(sentence):
    rules = [submission.create_rule1(), submission.create_rule2(), submission.create_rule3()]
    grammar = nlparser.create_base_english_grammar() + rules
    utterance = nlparser.Utterance(sentence, nlparser.create_base_language_processor())
    return [d.form for d in nlparser.parse_utterance(utterance, grammar)]


if __name__ == "__main__":
    print("Day Night | 1c")
    for d, n, answer in truth_table(DUNG_OR_THUONG):
        print(f" {d}    {n}  | {answer}")
    print("2a:", submission.formula2a())
    try:
        if JOHN_TO_CAO is not None:
            print("John tố cáo:", JOHN_TO_CAO)
        results = list(models(SO_NGUOI_NOI_THAT, SO_NGUOI_GAY_SU_CO, BO_LOI_KHAI, JOHN_TO_CAO))
    except ValueError as error:
        raise SystemExit(str(error))
    print(f"Số nghiệm: {len(results)}/256. Hiển thị tối đa 8 nghiệm.")
    for honest, guilty in results[:8]:
        print(f"  Nói thật: {honest} | Gây sự cố: {guilty}")
    if not results:
        print("Các giả thiết mâu thuẫn.")
    else:
        forced = set.intersection(*(set(guilty) for _, guilty in results))
        print("Gây sự cố trong mọi nghiệm:", sorted(forced) or "Không xác định được ai")
    print("Truy vấn bài số nguyên:", submission.ints()[1])
    print(CAU)
    parsed = parse(CAU)
    if not parsed:
        print("Không khớp ngữ pháp. Kiểm tra từ vựng và dấu chấm hoặc dấu hỏi.")
    for mode, formula in parsed[:3]:
        print(mode, formula)
