import gc
import unittest

import torch

from skincancer_vit.benchmark_models import build_model


class LegacyModelTests(unittest.TestCase):
    def test_keras_resnet_checkpoint_loads_into_fresh_cpu_instance(self):
        # A GPU machine must still honor --device cpu, including Keras operations.
        torch.set_num_threads(4)
        first = build_model("legacy_resnet50", 7, pretrained=False).cpu().eval()
        pixels = torch.zeros(1, 3, 224, 224)
        with torch.inference_mode():
            expected = first(pixels)
        self.assertEqual(expected.device.type, "cpu")
        self.assertEqual(tuple(expected.shape), (1, 7))
        state = {key: value.clone() for key, value in first.state_dict().items()}
        del first
        gc.collect()
        restored = build_model("legacy_resnet50", 7, pretrained=False).cpu().eval()
        restored.load_state_dict(state, strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(expected, restored(pixels))


if __name__ == "__main__":
    unittest.main()
