import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from wam.config import read_config
from wam.data import Clips, loader_options
from wam.evaluate import test_checkpoint as evaluate_checkpoint
from wam.model import WAMVAE
from release_fixture import seal_fixture

ROOT = Path(__file__).resolve().parents[1]


class CropContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = read_config(ROOT / "configs/notion.yaml")
        size = self.cfg["data"]["samples"]
        np.save(self.root / "ramp.npy", np.arange(size, dtype="f"))
        np.save(self.root / "val.npy", np.arange(size, dtype="f")+0.25)
        np.save(self.root / "test.npy", np.arange(size, dtype="f")+0.5)
        np.save(self.root / "short.npy", np.arange(7, dtype="f"))
        rows = [dict(path=path, valid=size, split=split) for path,split in
                (("ramp.npy","train"), ("val.npy","val"), ("test.npy","test"))]
        rows.append(dict(path="short.npy", valid=7, split="train"))
        (self.root / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
        seal_fixture(self.root, self.cfg["data"])

    def test_epoch_crop_short_audio_and_legacy_geometry(self):
        cfg = self.cfg["data"]
        train = Clips(self.root, "train", cfg)
        self.assertEqual(len(train), 2)
        starts = []
        for epoch in range(5):
            train.set_epoch(epoch)
            x, n = train[0]
            self.assertEqual((x.shape, n), ((1, 65536), 65536))
            start = int(x[0, 0])
            starts.append(start)
            self.assertLessEqual(start + n, cfg["samples"])
            torch.testing.assert_close(x[0], torch.arange(start, start + n).float())
        self.assertGreater(len(set(starts)), 1)
        train.set_epoch(0)
        self.assertEqual(int(train[0][0][0, 0]), starts[0])
        for epoch, start in enumerate(starts):
            explicit, _ = train.get_at_epoch(0, epoch)
            self.assertEqual(int(explicit[0, 0]), start)
        x, n = train[1]
        self.assertEqual(n, 7)
        torch.testing.assert_close(x[0, :n], torch.arange(n).float())
        self.assertEqual(x[0, n:].count_nonzero().item(), 0)
        val = Clips(self.root, "val", cfg)
        for epoch in (0, 21):
            val.set_epoch(epoch)
            self.assertEqual(int(val[0][0][0, 0]), (442368 - 65536) // 2)
        test = Clips(self.root, "test", cfg)
        signal, n = test[0]
        self.assertEqual((n, signal.shape[-1]), (442368, 442368))
        torch.testing.assert_close(signal[0], torch.arange(n).float()+0.5)

    def test_persistent_workers_follow_epoch(self):
        self.cfg["runtime"].update(workers=2, persistent_workers=True, prefetch_factor=1)
        data = Clips(self.root, "train", self.cfg["data"])
        loader = DataLoader(data, batch_size=2, **loader_options(self.cfg, torch.device("cpu")))
        for epoch in (0, 2, 0):
            data.set_epoch(epoch)
            [(batch, lengths)] = list(loader)
            self.assertEqual(lengths.tolist(), [65536, 7])
            torch.testing.assert_close(batch[0], data[0][0])

    def test_peak_filter_after_crop_and_worker_replay(self):
        cfg = self.cfg["data"]
        data = Clips(self.root, "train", cfg, return_rejections=True)
        # The requested crop is silent in epoch 0 even though its file peaks at 1.
        original, n, _ = data.get_at_epoch(0, 0)
        start = int(original[0, 0])
        signal = np.ones(cfg["samples"], dtype="f")
        signal[start:start+n] = 0
        np.save(self.root / "ramp.npy", signal)
        seal_fixture(self.root, cfg)
        data = Clips(self.root, "train", cfg, return_rejections=True)
        rng_state = random.getstate()
        x, valid, rejected = data[0]
        self.assertEqual((valid, rejected), (7, 1))
        torch.testing.assert_close(x[0, :valid], torch.arange(valid).float())
        self.assertEqual(x[0, valid:].count_nonzero(), 0)
        self.assertEqual(random.getstate(), rng_state)
        loader = DataLoader(data, batch_size=2, num_workers=2, persistent_workers=True)
        for epoch in (0, 1, 0):
            data.set_epoch(epoch)
            [(x, lengths, rejected)] = list(loader)
            self.assertEqual(rejected.tolist(), [int(epoch == 0), 0])
            for i in range(2):
                ref, valid, count = data.get_at_epoch(i, epoch)
                torch.testing.assert_close(x[i], ref)
                self.assertEqual((lengths[i].item(), rejected[i].item()), (valid, count))

    def test_threshold_boundary_and_unfiltered_evaluation(self):
        cfg = dict(self.cfg["data"], silence_max_retries=0)
        at = np.float32(0.001)
        for amplitude in (at, np.nextafter(at, np.float32(1))):
            np.save(self.root / "short.npy", np.full(7, -amplitude, dtype="f"))
            seal_fixture(self.root, cfg)
            data = Clips(self.root, "train", cfg, return_rejections=True)
            self.assertEqual(data[1][1:], (7, 0))
        np.save(self.root / "short.npy", np.full(7, -np.nextafter(at, np.float32(0)), dtype="f"))
        seal_fixture(self.root, cfg)
        data = Clips(self.root, "train", cfg, return_rejections=True)
        with self.assertRaisesRegex(RuntimeError, r"rejected 1/1 crops"):
            data[1]
        np.save(self.root / "ramp.npy", np.zeros(cfg["samples"], dtype="f"))
        for split in ("val","test"):
            np.save(self.root / f"{split}.npy", np.zeros(cfg["samples"], dtype="f"))
        seal_fixture(self.root, cfg)
        for split in ("val", "test"):
            wave, valid = Clips(self.root, split, cfg)[0]
            self.assertEqual(valid, wave.size(-1))
            self.assertEqual(wave.count_nonzero(), 0)
        old = dict(cfg)
        del old["silence_threshold_dbfs"], old["silence_max_retries"]
        self.assertEqual(Clips(self.root, "train", old)[0][0].count_nonzero(), 0)

    def test_silent_retry_budget_and_distinct_candidates(self):
        paths = [f"silent-{i}.npy" for i in range(12)]
        for name in paths:
            np.save(self.root / name, np.zeros(7, dtype="f"))
        for size, attempts in ((12, 9), (3, 3), (1, 1)):
            rows = [dict(path=p, split="train", valid=7) for p in paths[:size]]
            (self.root / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
            seal_fixture(self.root, self.cfg["data"])
            data = Clips(self.root, "train", self.cfg["data"])
            with patch.object(data, "_read_crop", wraps=data._read_crop) as reads:
                with self.assertRaisesRegex(RuntimeError, f"rejected {attempts}/{attempts} crops"):
                    data[0]
            seen = [call.args[0]["path"] for call in reads.call_args_list]
            self.assertEqual(len(set(seen)), attempts)
            self.assertEqual(len(seen), attempts)

    def test_final_evaluation_entry(self):
        cfg = read_config(ROOT/"configs/notion.yaml", ROOT/"tests/fixture.yaml")
        cfg["train"]["precision"] = "fp32"
        cfg["data"]["samples"] = 442368
        cfg["data"]["evaluation_samples"] = 2048
        cfg["data"]["train_samples"] = 1024
        # Even a wholly silent test split must be scored with the validation policy enabled.
        np.save(self.root / "test.npy", np.zeros(cfg["data"]["samples"], dtype="f"))
        seal_fixture(self.root, cfg["data"])
        path = self.root / "model.pt"
        torch.save(dict(config=cfg, model=WAMVAE(cfg).state_dict()), path)
        a = evaluate_checkpoint(path, self.root, torch.device("cpu"))
        b = evaluate_checkpoint(path, self.root, torch.device("cpu"))
        self.assertEqual(a, b)
        self.assertFalse(a["training_catalogue_verified"])
        checkpoint = torch.load(path, weights_only=True)
        checkpoint["dataset_catalogue"] = "unrelated release"
        torch.save(checkpoint,path)
        with self.assertRaisesRegex(ValueError,"different verified split catalogue"):
            evaluate_checkpoint(path,self.root,torch.device("cpu"))
        self.assertEqual((a["examples"], a["split"], a["input_samples"], a["posterior"]),
                         (1, "test", 2048, "mean"))
        self.assertTrue(all(np.isfinite(x) for x in a["metrics"].values()))
