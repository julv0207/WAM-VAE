"""Certify synthetic test inputs after the test has finished constructing them."""
import hashlib
import json
import numpy as np

from wam.integrity import seal


def seal_fixture(root, cfg):
    path = root / "manifest.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for r in rows:
        pcm = np.load(root / r["path"], allow_pickle=False)
        r.update(source_id=r["path"], group_id=r["path"], nonzero=bool(pcm.any()),
                 sha256=hashlib.sha256(pcm).hexdigest())
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    (root / "sources.jsonl").write_text("")
    (root / "resampling.json").write_text("{}")
    seal(root, cfg, "fixture")
