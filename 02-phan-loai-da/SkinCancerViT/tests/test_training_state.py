import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from skincancer_vit.training_state import restore_training_state, save_training_state


class TrainingStateTests(unittest.TestCase):
    def test_restored_epoch_matches_uninterrupted_next_update(self):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        def objects():
            model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(0.3), torch.nn.Linear(4, 2))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            generators = {"train": torch.Generator().manual_seed(81)}
            return model, optimizer, scheduler, scaler, generators

        def step(model, optimizer, scheduler, scaler, generators):
            images = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 10
            order = torch.randperm(6, generator=generators["train"])
            targets = torch.tensor([0, 1, 0, 1, 1, 0])[order]
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images[order]), targets)
            loss = loss * (1 + random.random() + float(np.random.rand()))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            return loss.detach()

        original = objects()
        step(*original)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "last.pt"
            save_training_state(path, *original, {"epoch": 1, "model": "test"})
            expected_loss = step(*original)
            expected = {key: value.clone() for key, value in original[0].state_dict().items()}
            resumed = objects()
            full = torch.load(path, map_location="cpu", weights_only=True)
            restore_training_state(full, *resumed)
            actual_loss = step(*resumed)
            torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
            for key, value in resumed[0].state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
            self.assertEqual(original[2].state_dict(), resumed[2].state_dict())
            self.assertEqual(full["epoch"], 1)

    def test_weights_only_checkpoint_is_not_accepted_as_exact_resume(self):
        with self.assertRaisesRegex(ValueError, "weights only"):
            restore_training_state({"state_dict": {}}, None, None, None, None, {})


if __name__ == "__main__":
    unittest.main()
