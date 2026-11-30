import unittest
from pathlib import Path

import torch

from wam.config import read_config
from wam.model import WAMVAE
from wam.signal import MorseFeatures


class DynamicDuration(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.cfg = read_config(root / "configs/notion.yaml", root / "tests/fixture.yaml")
        torch.manual_seed(42)

    def test_odd_lengths_and_checkpoint(self):
        model = WAMVAE(self.cfg).eval()
        old_keys = set(model.state_dict())
        with torch.no_grad():
            for n in (1, 2031, 2048, 4096, 2048):
                audio = torch.randn(2, 1, n)
                valid = torch.tensor([n, max(1, n-23)])
                prediction = model(audio, valid, sample=False)
                cells = model.hop * model.factor
                self.assertEqual(prediction["z"].shape[1], (n+cells-1)//cells)
                self.assertEqual(prediction["audio"].shape, audio.shape)
                explicit = torch.nn.functional.pad(audio, (0, -n % cells))
                reference = model(explicit, valid, sample=False)
                torch.testing.assert_close(prediction["audio"], reference["audio"][..., :n])
            self.assertEqual(old_keys, set(model.state_dict()))
            WAMVAE(self.cfg).load_state_dict(model.state_dict(), strict=True)

    def test_cached_dynamic_grid_and_scale_chunk_invariance(self):
        w = MorseFeatures(self.cfg)
        for length in (2048, 4096):
            x = torch.randn(1, length)
            n = length + 2*w.w["boundary_pad_samples"]
            hz = torch.fft.rfftfreq(n, 1 / w.rate)
            filters, weights = w._grid(n, torch.float32)
            torch.testing.assert_close(filters, w.response(hz, w.centers.float(), n))
            torch.testing.assert_close(weights, w.band_weights(n, w.bands).float())
            cached, _ = w._grid(n, torch.float32)
            self.assertIs(cached, filters)
            lengths = torch.tensor([length-11])
            w.chunk = 4
            reference = w(x, lengths)
            for chunk in (8,16,24,48):
                w.chunk = chunk
                torch.testing.assert_close(w(x,lengths),reference,atol=5e-6,rtol=1e-5)
