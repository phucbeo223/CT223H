"""Kiểm tra các tình huống mẫu, không chạy huấn luyện hoặc ghi đè dữ liệu."""
from pathlib import Path
from runpy import run_path
from math import isclose
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
if not __debug__:
    raise SystemExit("Chạy Python không dùng -O để kiểm tra đầy đủ.")


def check_route():
    module = run_path(str(ROOT / "01-tim-duong/thu.py"))
    city = module["load_map"]()
    solve = module["solve"]
    stops = ["landmark=bookstore", "amenity=food"]
    end = "landmark=rains"
    cases = [
        ("gates", end, stops, False, 1, 2256.329),
        ("gates", end, stops, False, 0, 2256.329),
        ("gates", end, [], False, 1, 2005.439),
        ("gates", end, stops, True, 1, 2539.332),
        ("gates", end, stops[::-1], True, 1, 2256.329),
        ("oval", "amenity=food", [], False, 1, 625.183),
    ]
    for start, goal, via, ordered, factor, expected in cases:
        rows = solve(city, start, goal, via, ordered, factor)
        assert len(rows) == 3 and all(round(row[1], 3) == expected for row in rows), rows
        if factor == 0:
            assert len({row[2] for row in rows}) == 1
    print("Đạt bài 01: 6 tình huống × 3 phương pháp.")


def check_skin():
    module = run_path(str(ROOT / "02-phan-loai-da/thu.py"))
    data = module["load_data"]()
    for version, matrices in data["matrices"].items():
        for model in data["models"]:
            scores, target, correct, total, _ = module["metrics"](matrices[model["model"]], data["labels"], "mel")
            assert total == 990
            for key, field in [("Accuracy", "Accuracy"), ("Macro-F1", "Macro-F1"), ("Weighted-F1", "F1 (weighted)")]:
                assert isclose(scores[key] * 100, model[f"{field}_{version}_percent"], abs_tol=0.0001), model["model"]
            if model["model"] == "ViT-B/16":
                expected = (776, 84) if version == "before" else (794, 45)
                assert (correct, target["TP"]) == expected and target["support"] == 102
    print("Đạt bài 02: Accuracy, Macro-F1, Weighted-F1 trên 16 ma trận và recall mel của ViT.")


def check_logic():
    module = run_path(str(ROOT / "03-logic/thu.py"))
    solve = module["models"]
    assert list(solve()) == [(["susan"], ["mark"])]
    assert [len(list(solve(n))) for n in range(5)] == [0, 1, 2, 1, 0]
    assert len(list(solve(ignored=["mark"]))) == 3
    assert list(module["truth_table"](False))[-1] == (1, 1, 0)
    assert list(module["truth_table"](True))[-1] == (1, 1, 1)
    for sentence, prefix in [("Every person likes some cat.", "Forall"),
                             ("There is some cat that every person likes.", "Exists")]:
        assert str(module["parse"](sentence)[0][1]).startswith(prefix)
    print("Đạt bài 03: XOR, OR, số nghiệm, bỏ lời khai và thứ tự lượng từ.")


if __name__ == "__main__":
    check_route()
    check_skin()
    check_logic()
