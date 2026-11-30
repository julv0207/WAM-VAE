"""Identity of the prepared audio, its preprocessing policy and its split catalogue."""
import hashlib
import json
from pathlib import Path

VERSION = 2
LOADER_SETTINGS = {"crop_seed", "train_samples", "validation_samples", "evaluation_samples",
                   "validation_crop", "silence_threshold_dbfs", "silence_max_retries"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def policy(cfg):
    return {k: v for k, v in cfg.items() if k not in LOADER_SETTINGS}


def seal(root, cfg, scope, parent=None):
    (root / "data.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    info = dict(version=VERSION, scope=scope, parent=parent, preprocessing=digest(policy(cfg)),
                manifest=file_digest(root / "manifest.jsonl"), sources=file_digest(root / "sources.jsonl"),
                resampling=file_digest(root / "resampling.json"))
    (root / "release.json").write_text(json.dumps(info, indent=2))
    return digest(info)


def read_release(root, cfg):
    root = Path(root)
    saved = json.loads((root / "data.json").read_text())
    expected, actual = policy(cfg), policy(saved)
    mismatch = sorted(k for k in expected.keys() | actual.keys()
                      if k not in expected or k not in actual or expected[k] != actual[k])
    if mismatch:
        raise ValueError(f"Prepared preprocessing differs for {', '.join(mismatch)}")
    if not (root / "release.json").is_file():
        raise ValueError(f"Unverified legacy manifest in {root}. Prepare an audited release from the originals.")
    info = json.loads((root / "release.json").read_text())
    if info["version"] != VERSION or info["preprocessing"] != digest(actual):
        raise ValueError("Prepared version or preprocessing digest mismatch")
    if file_digest(root / "sources.jsonl") != info["sources"]:
        raise ValueError("Prepared source catalogue digest mismatch")
    if file_digest(root / "resampling.json") != info["resampling"]:
        raise ValueError("Prepared resampling record digest mismatch")
    return info


def read_rows(root, cfg, split):
    info = read_release(root, cfg)
    paths, origins, groups, pcm = set(), {}, {}, {}
    selected, checksum = [], hashlib.sha256()
    with (root / "manifest.jsonl").open("rb") as stream:
        for line in stream:
            checksum.update(line)
            row = json.loads(line)
            path, assigned = Path(row["path"]), row["split"]
            if (assigned not in ("train", "val", "test") or path.is_absolute() or ".." in path.parts
                    or path in paths or not 0 < row["valid"] <= cfg["samples"]):
                raise ValueError(f"Invalid or duplicate manifest row: {path}")
            paths.add(path)
            for key, mapping in ((row["source_id"], origins), (row["group_id"], groups)):
                if mapping.setdefault(key, assigned) != assigned:
                    raise ValueError(f"Source group crosses splits: {key}")
            if row["nonzero"] and pcm.setdefault(row["sha256"], assigned) != assigned:
                raise ValueError(f"Identical non-silent PCM crosses splits: {path}")
            if split is None or assigned == split:
                selected.append(row)
    if checksum.hexdigest() != info["manifest"]:
        raise ValueError("Prepared manifest digest mismatch")
    fingerprint = digest(info)
    return selected, fingerprint, info["parent"] or fingerprint


def read_reference(root, cfg):
    root = Path(root)
    if not (root / "release.json").is_file():
        raise ValueError(f"Registered subsets need a full split catalogue. Prepare the full release or pass --reference: {root}")
    info = read_release(root, cfg)
    if info["scope"] != "full" or file_digest(root / "manifest.jsonl") != info["manifest"]:
        raise ValueError("Expected a verified full reference release")
    with (root / "sources.jsonl").open() as f:
        entries = {r["source"]: r for r in map(json.loads, f)}
    return entries, digest(info)
