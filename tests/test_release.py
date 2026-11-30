import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from wam.config import read_config
from wam.data import Clips, prepare
from wam.integrity import read_reference


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fsd, self.bsd = self.root/"fsd", self.root/"bsd"
        self.bsd.mkdir()
        ground = self.fsd/"FSD50K.ground_truth"
        ground.mkdir(parents=True)
        (ground/"dev.csv").write_text("fname,split\n11,train\n22,val\n44,train\n55,val\n66,train\n")
        (ground/"eval.csv").write_text("fname\n33\n77\n")
        for part, entries in (("dev", [(11,1),(22,2),(44,3),(55,4),(66,0)]), ("eval",[(33,1),(77,0)])):
            directory = self.fsd/f"FSD50K.{part}_audio"
            directory.mkdir()
            for number, value in entries:
                sf.write(directory/f"{number}.wav", np.full(64,value/10),44100)
        sf.write(self.bsd/"11.wav",np.full(64,0.2),44100)
        self.cfg = read_config(Path(__file__).resolve().parents[1]/"configs/notion.yaml")["data"]
        self.cfg.update(roots={"FSD50K":str(self.fsd),"BSD35K-CS":str(self.bsd)}, bsd_expected=1)
        self.release = self.root/"prepared"
        prepare(self.cfg,self.release,workers=2)

    def test_transitive_groups_subset_and_alias_override(self):
        ref, identity = read_reference(self.release,self.cfg)
        connected = [r for r in ref.values() if r["source_id"] in {"freesound:11","freesound:22","freesound:33"}]
        self.assertEqual(len(connected),4)
        self.assertEqual({r["split"] for r in connected},{"test"})
        self.assertEqual(len({r["group_id"] for r in connected}),1)
        self.assertEqual({r["split"] for r in ref.values() if r["source_id"] in {"freesound:66","freesound:77"}},
                         {"train","test"})
        sources = self.root/"subset.csv"
        for i, r in enumerate(connected):
            with sources.open("w") as f:
                csv.writer(f).writerows([["dataset","path"],[r["dataset"],r["source"]]])
            dest = self.root/f"part-{i}"
            prepare(self.cfg,dest,sources,self.release)
            clips = Clips(dest,"test",self.cfg)
            self.assertEqual(clips.catalogue,identity)
            self.assertEqual(clips.rows[0]["group_id"],r["group_id"])
        f = self.fsd/"FSD50K.dev_audio/11.wav"
        sources.write_text(f"dataset,path,source_id\nFSD50K,{f},override\n")
        with self.assertRaisesRegex(ValueError,"source_id conflicts"):
            prepare(self.cfg,self.root/"bad",sources,self.release)
        sources.write_text(f"dataset,path\nFSD50K,{f}\n")
        sf.write(f,np.ones(64),44100)
        with self.assertRaisesRegex(ValueError,"Source content changed"):
            prepare(self.cfg,self.root/"stale",sources,self.release)

    def test_policy_identity_manifest_and_waveform_changes(self):
        for changes in (dict(mono="first"), dict(split_seed=312), dict(fir_half_width=12)):
            with self.assertRaisesRegex(ValueError,"preprocessing differs"):
                Clips(self.release,"train",dict(self.cfg,**changes))
        original = Clips(self.release,"train",self.cfg)
        self.assertEqual(original.fingerprint,Clips(self.release,"train",dict(self.cfg,train_samples=2048)).fingerprint)
        original[0]
        file = self.release/original.rows[0]["path"]
        np.save(file,np.zeros(64,dtype="f"))
        with self.assertRaisesRegex(ValueError,"PCM digest mismatch"):
            original[0]
        manifest = self.release/"manifest.jsonl"
        lines = manifest.read_text().splitlines()
        manifest.write_text("\n".join(reversed(lines))+"\n")
        with self.assertRaisesRegex(ValueError,"manifest digest mismatch"):
            Clips(self.release,"train",self.cfg)
