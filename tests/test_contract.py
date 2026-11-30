import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from wam.config import read_config
from wam.data import Clips, prepare
from wam.loss import Objective
from wam.model import WAMVAE
from wam.signal import MorseFeatures, audio_grid, complex_power

BASE = Path(__file__).resolve().parents[1]
CONFIG = BASE / "configs/notion.yaml"
SMOKE = BASE / "tests/fixture.yaml"


class Contracts(unittest.TestCase):
    def setUp(self):
        self.c = read_config(CONFIG, SMOKE)
        torch.manual_seed(15)

    def test_unresolved(self):
        c = read_config(CONFIG)
        c["spectral"]["frequency_convs"] = None
        with self.assertRaisesRegex(ValueError, "spectral.frequency_convs"):
            WAMVAE(c)

    def test_fourier_inverse(self):
        x = torch.randn(2, 442368)
        for n in (512, 1024, 2048):
            spec = dict(self.c["spectral"], hop=256, center_offset=128)
            grid = audio_grid(spec, n)
            z = grid.analysis(x) / grid.window.sum()
            compressed = complex_power(z, 0.5)
            y = grid.synthesis(complex_power(compressed, 2) * grid.window.sum())
            self.assertEqual(z.shape[-1], 1728)
            torch.testing.assert_close(y, x, atol=5e-6, rtol=1e-5)

    def test_reference_cwt(self):
        from ssqueezepy import Wavelet, cwt
        w = MorseFeatures(self.c)
        x = torch.randn(1, self.c["data"]["samples"], dtype=torch.float64)
        values = torch.cat(list(w.coefficients(x)), 1)[0].numpy()
        gamma = w.w["gamma"]
        beta = w.w["time_bandwidth"] / gamma
        scales = (beta / gamma) ** (1 / gamma) * w.rate / (2 * np.pi * w.centers.numpy())
        ref = Wavelet(("gmw", {"gamma": gamma, "beta": beta, "norm": "bandpass", "dtype": "float64"}))
        pad = w.w["boundary_pad_samples"]
        signal = np.pad(x.numpy()[0], pad)
        coeff, _ = cwt(signal, wavelet=ref, scales=scales[::-1].copy(), padtype=None, l1_norm=True)
        ref_frames = coeff[::-1, pad:len(signal) - pad]
        np.testing.assert_allclose(values, ref_frames, atol=5e-11, rtol=5e-10)
        single = torch.cat(list(w.coefficients(x.float())),1)[0].numpy()
        np.testing.assert_allclose(single, ref_frames, atol=3e-6, rtol=1e-5)

    def test_masked_forward_loss_and_gradients(self):
        c = self.c
        c["wavelet"].update(variance=True, phase_increment=True)
        model, objective = WAMVAE(c), Objective(c)
        size = c["data"]["samples"]
        x = torch.randn(2, 1, size)
        x[0] = 0
        lengths = torch.tensor([1, size])
        result = model(x, lengths, sample=False)
        self.assertEqual(result["z"].shape, (2, 8, 8))
        weights = result["routing"].sum(3)
        torch.testing.assert_close(weights[1], torch.ones_like(weights[1]))
        self.assertEqual(weights[0, 1:].count_nonzero(), 0)
        torch.testing.assert_close(result["audio"], model.decode(result["z"]))
        clean = objective(result, x, lengths)
        dirty = x.clone()
        dirty[0, :, 1:] = torch.randn_like(dirty[0, :, 1:])
        other = model(dirty, lengths, sample=False)
        torch.testing.assert_close(other["audio"], result["audio"])
        other["audio"] = other["audio"].clone()
        other["audio"][0, :, 1:] += 91
        other["mu"] = other["mu"].clone()
        other["mu"][0, 1:] += 8
        for k, value in objective(other, dirty, lengths).items():
            torch.testing.assert_close(value, clean[k])
        clean["total"].mean().backward()
        self.assertGreater(model.attention.q.weight.grad.norm().item(), 0)
        self.assertGreater(model.routing.convs[0].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_source_split_and_resampling(self):
        cfg = self.c["data"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wave = np.random.default_rng(1).normal(0, 0.1, (50000, 2)).astype("f")
            sf.write(root / "piano.wav", wave, 48000, subtype="FLOAT")
            sf.write(root / "short.wav", wave[:17, 0], 44100, subtype="FLOAT")
            csv_path = root / "sources.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows([["dataset","path","split"], ["MAESTRO","piano.wav","train"],
                                  ["FoleySet","short.wav","val"]])
            cfg["maestro_placement"] = "uniform"
            prepare(cfg, root / "prepared", csv_path)
            train, val = (Clips(root / "prepared", k, cfg) for k in ("train", "val"))
            self.assertEqual((len(train), len(val)), (10, 1))
            x, valid = val[0]
            self.assertEqual(valid, 17)
            self.assertEqual(x[:, valid:].count_nonzero(), 0)
            starts = [row["offset"] for row in train.rows]
            self.assertGreaterEqual(min(np.diff(starts)), cfg["samples"])
            from scipy.signal import firwin, resample_poly
            taps = firwin(2 * cfg["fir_half_width"] * 160 + 1, 1/160,
                          window=("kaiser", cfg["kaiser_beta"])).astype("f")
            full = resample_poly(wave.mean(1), 147, 160, window=taps)
            for i, start in enumerate(starts):
                np.testing.assert_allclose(train[i][0][0], full[start:start+cfg["samples"]], atol=1e-6)
            with csv_path.open("a") as f:
                f.write("MAESTRO,piano.wav,val\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                prepare(cfg, root / "duplicated", csv_path)

    def test_shared_recording_across_corpora(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("173.wav", "00001.wav"):
                sf.write(root / name, np.zeros(16), 44100)
            meta = root / "foley.csv"
            meta.write_text("name,freesound-id\n00001.wav,173\n")
            self.c["data"]["foley_metadata"] = str(meta)
            rows = root / "rows.csv"
            rows.write_text("dataset,path,split\nFSD50K,173.wav,train\nFoleySet,00001.wav,val\n")
            prepare(self.c["data"], root / "out", rows)
            manifest = (root/"out/manifest.jsonl").read_text().splitlines()
            self.assertEqual(len(manifest), 1)
            self.assertEqual(json.loads(manifest[0])["split"], "val")
            self.assertEqual(json.loads((root/"out/split_changes.jsonl").read_text())["before"], "train")
            self.assertEqual(json.loads((root/"out/skipped.jsonl").read_text())["reason"], "duplicate_segment")


if __name__ == "__main__":
    unittest.main()
