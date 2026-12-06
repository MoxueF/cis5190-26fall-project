import tempfile
import unittest
from pathlib import Path

import torch

from scripts.resnet50_krr import build, load_model
from scripts.train import fit_head


class ResNet50Tests(unittest.TestCase):
    def test_checkpoint_roundtrip_with_2048_dimensional_references(self):
        torch.set_num_threads(min(torch.get_num_threads(), 6))
        net = build(pretrained=False)
        pixels = torch.randint(256, (2, 3, 224, 224), dtype=torch.uint8)
        z = net.encode(pixels)
        self.assertEqual(z.shape, (2, 2048))
        torch.testing.assert_close(z.norm(dim=1), torch.ones(2))
        gps = torch.tensor([[39.95, -75.19], [39.951, -75.192]], dtype=torch.float64)
        state = net.state_dict()
        state.update(fit_head(z, gps, [1, 1]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resnet50.pth"
            torch.save(state, path)
            loaded = load_model(path)
            torch.testing.assert_close(loaded.encode(pixels), z)
            torch.testing.assert_close(loaded(pixels), loaded.predict_descriptors(z))
            del loaded
