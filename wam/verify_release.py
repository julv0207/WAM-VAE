"""Audit all published waveforms and their assignments against the original-source catalogue."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from wam.config import read_config
from wam.integrity import read_reference, read_rows


def audit(root, cfg, workers):
    sources, fingerprint = read_reference(root, cfg)
    manifest, observed, _ = read_rows(root, cfg, None)
    if observed != fingerprint:
        raise ValueError("Release changed during audit")
    split_by_group, split_by_pcm = {}, {}
    for source in sources.values():
        group, split = source["group_id"], source["split"]
        if split_by_group.setdefault(group, split) != split:
            raise ValueError(f"Conflicting original-source group {group}")

    retained = {row["path"]: row for row in manifest}
    accounted = {(row["source"], row["offset"]) for row in manifest}
    skipped_counts = Counter()
    with (root/"skipped.jsonl").open() as f:
        for record in map(json.loads, f):
            source = sources[record["source"]]
            reason = record["reason"]
            skipped_counts[reason] += 1
            if reason == "unlisted_rate":
                if source["clips"] or source["rate"] in cfg["allowed_rates"]:
                    raise ValueError(f"Incorrect sampling-rate exclusion: {record}")
            elif reason == "duplicate_segment":
                other = retained[record["retained"]]
                interval = (record["source"], record["offset"])
                if other["split"] != source["split"] or interval in accounted:
                    raise ValueError(f"Incorrect duplicate interval: {record}")
                accounted.add(interval)
            else:
                raise ValueError(f"Unknown exclusion: {record}")
    expected = {(s["source"], c["offset"]) for s in sources.values() for c in s["clips"]}
    if expected != accounted:
        raise ValueError("Source intervals are missing or counted outside the catalogue")

    def check(row):
        source = sources[row["source"]]
        if any(source[k] != row[k] for k in ("dataset", "source_id", "group_id", "split")):
            raise ValueError(f"Source assignment mismatch: {row['path']}")
        if not any(all(c[k] == row[k] for k in ("sha256","nonzero","offset","valid")) for c in source["clips"]):
            raise ValueError(f"Source interval mismatch: {row['path']}")
        pcm = np.load(root/row["path"], mmap_mode="r", allow_pickle=False)
        if pcm.dtype != np.dtype("<f4") or pcm.shape != (row["valid"],) or not np.isfinite(pcm).all():
            raise ValueError(f"Invalid stored waveform: {row['path']}")
        checksum = hashlib.sha256(pcm).hexdigest()
        audible = bool(pcm.any())
        if checksum != row["sha256"] or audible != row["nonzero"]:
            raise ValueError(f"Stored PCM differs from catalogue: {row['path']}")
        return checksum, audible, row["split"], pcm.nbytes

    counts, total = Counter(), 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(manifest), 512):
            for checksum, audible, split, size in pool.map(check, manifest[start:start+512]):
                if audible and split_by_pcm.setdefault(checksum, split) != split:
                    raise ValueError(f"Actual PCM crosses splits: {checksum}")
                counts[split] += 1
                total += size
    return dict(fingerprint=fingerprint, sources=len(sources), groups=len(split_by_group),
                clips=len(manifest), split_counts=dict(counts), excluded=dict(skipped_counts), pcm_bytes_verified=total,
                nonzero_pcm_cross_split=0, group_cross_split=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", default="configs/notion.yaml")
    parser.add_argument("--overlay", action="append")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(audit(args.data, read_config(args.config, args.overlay)["data"], args.workers)))
