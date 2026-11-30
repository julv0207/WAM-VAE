import csv
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from wam.config import read_config
from wam.data import offsets, prepare
from wam.model import WAMVAE
from wam.inventory import source_inventory
from wam.signal import MorseFeatures
from wam.loss import Objective
from release_fixture import seal_fixture

ROOT = Path(__file__).resolve().parents[1]


class Baseline(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config(ROOT / "configs/notion.yaml", ROOT / "tests/fixture.yaml")

    def test_baseline_frequency_geometry(self):
        c = read_config(ROOT / "configs/notion.yaml")
        m = WAMVAE(c)
        for branch, n, strides, expected in zip(m.branches, c["spectral"]["ffts"],
                    ([1,2,1],[1,2,1],[1,2,2]), (129,257,257), strict=True):
            self.assertEqual([st[0].stride for st in branch.stages], [(i,1) for i in strides])
            self.assertEqual(sum(branch.sizes), expected)
            hz = branch.bin_hz
            torch.testing.assert_close(hz, torch.arange(expected).double() * (44100*np.prod(strides)/n))
            self.assertEqual(hz[-1].item(), 22050.)
            self.assertGreater(min(branch.sizes), 0)
        self.assertIsNot(m.branches[0].stages[0][0].weight, m.branches[1].stages[0][0].weight)

    def test_transient_pooling_and_band_alignment(self):
        c = self.cfg
        w = MorseFeatures(c)
        length = c["data"]["samples"]
        hop = w.hop
        # Transient lies between frame centers. Compare with a scalar, sample-domain oracle.
        x = torch.zeros(1, length)
        x[0, 5*hop+2] = 1
        valid = 7*hop+3
        lengths = torch.tensor([valid])
        result = w(x, lengths)[0]
        z = torch.cat(list(w.coefficients(x)), 1)[0]
        mag = z.abs()
        width = hop * c["wavelet"]["local_window_frames"]
        eps = c["wavelet"]["epsilon"]
        for frame in (5,7):
            raw = []
            for t in range(frame*hop, min(valid,(frame+1)*hop)):
                local = mag[:, max(0,t-width//2):min(valid,t+width-width//2)]
                raw.append(torch.stack([(mag[:,t]+eps).log(),
                            (mag[:,t]-mag[:,max(0,t-1)]).abs()/(local.mean(-1)+eps),
                            ((mag[:,t].square()+eps)/(local.square().mean(-1)+eps)).log()]))
            samples = torch.stack(raw,-1)
            feats = torch.stack([samples[0].mean(-1),samples[1].amax(-1),samples[2].amax(-1)])
            torch.testing.assert_close(result[:,:,frame], feats @ w.overlap.T, atol=2e-5, rtol=2e-5)
            if frame == 5:
                center_response = samples[1,:,hop//2] @ w.overlap.T
                self.assertGreater((result[1,:,frame] - center_response).max().item(), 0.2)
        self.assertEqual(result[:,:,8:].count_nonzero(), 0)
        dirty = x.clone()
        dirty[:,valid:] = 200
        torch.testing.assert_close(w(dirty,lengths), result[None])
        torch.testing.assert_close(w.overlap.sum(1), torch.ones(w.overlap.shape[0]))

    def test_nyquist_and_discretization(self):
        c = read_config(ROOT / "configs/notion.yaml")
        w = MorseFeatures(c)
        n = c["data"]["samples"] + 2*w.w["boundary_pad_samples"]
        finer = w.band_weights(2*n,c["spectral"]["bands"])
        self.assertLess((w.overlap-finer).abs().max().item(), 5e-5)
        hz = torch.fft.rfftfreq(n, 1/w.rate, dtype=torch.float64)
        resp = w.response(hz, w.centers[-1:], n)[0]
        self.assertLess(abs(hz[resp.argmax()].item()-22000), w.rate/n)
        self.assertTrue(0.99 < resp[-1].item() < 1.)
        self.assertGreater(w.overlap[-1,-1].item(), 0)
        self.assertEqual(resp[0].item(),0.)

    def test_maestro_available_unknown_rate_and_intervals(self):
        c = self.cfg["data"]
        n = c["samples"]
        self.assertEqual(offsets("MAESTRO", n-1, c), [0])
        self.assertEqual(len(offsets("MAESTRO", 3*n+2, c)),3)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root/"sources.csv"
            with csv_path.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["dataset","path","source_id","split","source_start"])
                for i, (start,rate) in enumerate([(0,44100),(0,44100),(99,44100),(250,32000)]):
                    sf.write(root/f"{i}.wav", np.full(16, i/10), rate)
                    writer.writerow(["BSD35K-CS",f"{i}.wav","freesound:555","test" if i==1 else "train",start])
            prepare(c,root/"out",csv_path)
            rows = [json.loads(s) for s in (root/"out/manifest.jsonl").read_text().splitlines()]
            self.assertEqual([r["source_start"] for r in rows],[0,99])
            self.assertEqual({r["split"] for r in rows},{"test"})
            skips = [json.loads(s)["reason"] for s in (root/"out/skipped.jsonl").read_text().splitlines()]
            self.assertEqual(skips,["duplicate_segment","unlisted_rate"])

    def test_official_splits_and_fallback_ratios(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self.cfg["data"].copy()
            bsd = root/"BSD"
            bsd.mkdir()
            cfg.update(roots={"BSD35K-CS":str(bsd)}, bsd_expected=20)
            for i in range(20):
                (bsd/f"{i}.wav").touch()
            items = source_inventory(cfg)
            self.assertEqual([sum(s.split==name for s in items) for name in ("train","val","test")], [18,1,1])
            fsd = root/"FSD"
            ground = fsd/"FSD50K.ground_truth"
            ground.mkdir(parents=True)
            for part, content in [("dev","fname,split\n1,val\n"),("eval","fname\n2\n")]:
                (ground/(part+".csv")).write_text(content)
                audio = fsd/f"FSD50K.{part}_audio"
                audio.mkdir()
                (audio/("1.wav" if part=="dev" else "2.wav")).touch()
            cfg["roots"]["FSD50K"] = str(fsd)
            items = source_inventory(cfg)
            for s in items:
                if s.origin in ("freesound:1","freesound:2"):
                    self.assertEqual(s.split,"val" if s.origin.endswith(":1") else "test")
            self.assertEqual(items,source_inventory(cfg))

    def test_accumulated_updates_match_concatenated_examples(self):
        from wam.train import fit

        class Probe(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor([0.5, -0.75]))

            def forward(self, x, lengths, sample):
                return (self.w * x[:,0,:2]).sum(-1)

        class Error(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()

            def forward(self, y, x, lengths):
                value = (y - x[:,0,2]).square()
                return {k:value for k in ("total","reconstruction","waveform","mrstft","kl")}

        c = self.cfg
        c["train"].update(epochs=3, early_patience=1, min_delta=1e6, precision="fp32", clip_norm=10., warmup_steps=0)
        with tempfile.TemporaryDirectory() as td, patch("wam.train.WAMVAE",Probe), patch("wam.train.Objective",Error):
            root = Path(td)
            (root/"data.json").write_text(json.dumps(c["data"]))
            with (root/"manifest.jsonl").open("w") as f:
                for i in range(8):
                    np.save(root/f"{i}.npy",np.array([1-i/8,i/8,i%3],dtype="f"))
                    print(json.dumps(dict(path=f"{i}.npy",valid=3,split="train" if i<7 else "val")),file=f)
            seal_fixture(root, c["data"])
            checkpoints = []
            for batch,accum in ((2,2),(4,1)):
                c["train"].update(batch_per_rank=batch,accumulation=accum)
                run = root/str(batch)
                fit(c, root, run, False, torch.device("cpu"))
                checkpoints.append(torch.load(run/"last.pt",weights_only=True))
            a,b = checkpoints
            self.assertEqual((a["epoch"], a["bad"], a["steps"]), (3, 2, 6))
            torch.testing.assert_close(a["model"]["w"],b["model"]["w"])
            for key in ("exp_avg","exp_avg_sq","step"):
                torch.testing.assert_close(a["optimizer"]["state"][0][key],b["optimizer"]["state"][0][key])
            manifest = root/"manifest.jsonl"
            manifest.write_text("\n".join(reversed(manifest.read_text().splitlines()))+"\n")
            seal_fixture(root, c["data"])
            with self.assertRaisesRegex(ValueError,"verified prepared manifest"):
                fit(c,root,run,True,torch.device("cpu"))

    def test_silence_kl_and_loss_means(self):
        c = self.cfg
        obj = Objective(c)
        x = torch.zeros(2,1,c["data"]["samples"])
        lengths = torch.tensor([1, 538])
        pred = torch.ones_like(x, requires_grad=True)
        mu = torch.tensor([[[2.],[99.]],[[1.],[3.]]])
        result = dict(audio=pred,mu=mu,logvar=torch.zeros_like(mu),
                      latent_mask=torch.tensor([[True,False],[True,True]]))
        terms = obj(result,x,lengths)
        torch.testing.assert_close(terms["waveform"],torch.ones(2))
        torch.testing.assert_close(terms["kl"],torch.tensor([2.,2.5]))
        self.assertTrue(terms["mrstft"].isfinite().all())
        self.assertLess(terms["mrstft"].max().item(), 30)
        terms["total"].mean().backward()
        self.assertEqual(pred.grad[0,:,1:].count_nonzero(),0)
