import csv
import unittest
from pathlib import Path

from thu import load_data, metrics


class SavedResults(unittest.TestCase):
    def test_all_runs(self):
        data = load_data()
        labels = data["labels"]
        self.assertEqual(len(set(labels)), 7)
        path = Path(__file__).parent / "web/docs/skin-comparison.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 13)
        self.assertEqual(len({r["model"] for r in rows}), 13)
        for level in ("before", "after"):
            matrices = data["matrices"][level]
            self.assertEqual(set(matrices), {r["model"] for r in rows})
            for row in rows:
                with self.subTest(model=row["model"], level=level):
                    matrix = matrices[row["model"]]
                    self.assertCountEqual([r["true_class"] for r in matrix], labels)
                    scores, _, _, total, _ = metrics(matrix, labels, "mel")
                    self.assertEqual(total, 990)
                    self.assertEqual(total, int(row["n_test"]))
                    for key, column in (("Accuracy", "Accuracy"), ("Macro-F1", "Macro-F1"),
                                        ("Weighted-F1", "F1 (weighted)")):
                        expected = float(row[f"{column}_{level}_percent"])
                        self.assertAlmostEqual(scores[key] * 100, expected, places=8)


if __name__ == "__main__":
    unittest.main()
