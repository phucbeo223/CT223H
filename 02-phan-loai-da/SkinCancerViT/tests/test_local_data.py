import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from skincancer_vit.local_data import LocalSkinDataset, prepare_local_data


class LocalDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "images"
        self.data.mkdir()
        rows = []
        for label in ("a", "b"):
            for lesion in range(20):
                for view in range(2):
                    image_id = f"{label}_{lesion}_{view}"
                    Image.new("RGB", (8, 8)).save(self.data / f"{image_id}.jpg")
                    rows.append(
                        {
                            "image_id": image_id,
                            "lesion_id": f"{label}_{lesion}",
                            "dx": label,
                            "age": 50.0,
                            "localization": "back",
                        }
                    )
        pd.DataFrame(rows).to_csv(self.data / "HAM10000_metadata.csv", index=False)

    def test_split_preserves_all_images_without_lesion_overlap(self):
        splits, _ = prepare_local_data(self.data, self.root / "out", verify_images=True)
        self.assertEqual(sum(map(len, splits.values())), 80)
        groups = [set(split.lesion_id) for split in splits.values()]
        for i, left in enumerate(groups):
            for right in groups[i + 1 :]:
                self.assertTrue(left.isdisjoint(right))
        repeated, _ = prepare_local_data(self.data, self.root / "repeat")
        for name, split in splits.items():
            self.assertEqual(set(split.dx), {"a", "b"})
            self.assertEqual(split.image_id.tolist(), repeated[name].image_id.tolist())

    def test_missing_image_fails_before_training(self):
        (self.data / "a_0_0.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "Missing 1 images"):
            prepare_local_data(self.data, self.root / "out")

    def test_missing_age_and_constant_age_remain_finite(self):
        splits, config = prepare_local_data(self.data, self.root / "out")
        frame = splits["train"].iloc[:1].copy()
        frame.loc[frame.index[0], "age"] = float("nan")

        def processor(image, return_tensors):
            return {"pixel_values": torch.zeros(1, 3, 8, 8)}

        item = LocalSkinDataset(frame, processor, config)[0]
        self.assertTrue(torch.isfinite(item["tabular_features"]).all())
        self.assertEqual(item["tabular_features"][-1].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
