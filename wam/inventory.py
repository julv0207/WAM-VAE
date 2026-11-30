"""Read distribution-provided splits and resolve them at original-recording granularity."""
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .config import choice

SPLITS = ("train", "val", "test")


def split_name(value):
    return choice({"valid":"val", "validation":"val", "eval":"test"}.get(value, value), SPLITS, "split")


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def has_registered(cfg, supplied, source_csv):
    roots = {name: Path(root).resolve() for name, root in cfg["roots"].items()}
    managed = False
    for row in supplied:
        path = (Path(source_csv).parent / row["path"]).resolve()
        if path.is_relative_to(roots[row["dataset"]]):
            managed = True
        elif any(path.is_relative_to(root) for root in roots.values()):
            raise ValueError(f"CSV dataset conflicts with distribution root for {path}")
    return managed


def fallback_splits(origins, cfg):
    fractions = cfg["split_fractions"]
    if len(fractions) != 3 or min(fractions) < 0 or not math.isclose(sum(fractions), 1):
        raise ValueError("Expected three nonnegative split fractions adding to one")
    ordered = sorted(origins, key=lambda k: hashlib.sha256(f"{cfg['split_seed']}:{k}".encode()).digest())
    targets = [len(ordered)*f for f in fractions]
    counts = [math.floor(target) for target in targets]
    for i in sorted(range(3), key=lambda j: targets[j]-counts[j], reverse=True)[:len(ordered)-sum(counts)]:
        counts[i] += 1
    result, start = {}, 0
    for split, count in zip(SPLITS, counts):
        result.update(dict.fromkeys(ordered[start:start+count], split))
        start += count
    return result


def official(cfg, datasets, subset=False):
    assignments, ids = {}, {}
    for dataset in datasets:
        root = Path(cfg["roots"][dataset]).resolve()
        if subset and dataset != "FoleySet" and not root.exists():
            continue
        if dataset == "FSD50K":
            for part in ("dev", "eval"):
                for row in rows(root / "FSD50K.ground_truth" / f"{part}.csv"):
                    path = root / f"FSD50K.{part}_audio" / (row["fname"] + ".wav")
                    assignments[path] = split_name(row["split"]) if part == "dev" else "test"
        elif dataset == "MAESTRO":
            for row in rows(root / (root.name + ".csv")):
                assignments[root / row["audio_filename"]] = split_name(row["split"])
        elif dataset == "NC_AI_data":
            meta = root.parent / "prosoundeffect_split_info.json"
            for row in json.loads(meta.read_text()):
                filename = f"{int(row['era']):07d}_{Path(row['filename']).stem}.flac"
                assignments[root / row["category"] / filename] = split_name(row["split"])
        elif dataset == "FoleySet":
            if subset and not Path(cfg["foley_metadata"]).is_file():
                continue
            for row in rows(cfg["foley_metadata"]):
                path = root / row["name"]
                if row.get("split"):
                    assignments[path] = split_name(row["split"])
                if row["freesound-id"].isdigit():
                    ids[row["name"]] = f"freesound:{int(row['freesound-id'])}"
    return assignments, ids


@dataclass
class Source:
    dataset: str
    path: Path
    origin: str
    proposed: str
    official: bool
    start: int | None
    split: str = ""


def source_inventory(cfg, source_csv=None, missing=None, reference=None):
    """Collect declared labels for preprocessing. Content-equivalent IDs are resolved after decoding."""
    supplied = list(rows(source_csv)) if source_csv else None
    datasets = {r["dataset"] for r in supplied} if supplied is not None else cfg["roots"].keys()
    if supplied is not None:
        # Explicit sources outside a distribution can supply their own split and origin.
        datasets = {r["dataset"] for r in supplied if r["dataset"] == "FoleySet" or
                    (Path(source_csv).resolve().parent / r["path"]).resolve().is_relative_to(
                        Path(cfg["roots"][r["dataset"]]).resolve())}
    if supplied is not None and has_registered(cfg, supplied, source_csv) and reference is None:
        from .integrity import read_reference
        reference, _ = read_reference(Path(__file__).resolve().parents[1] / "prepared", cfg)
    splits, foley_ids = official(cfg, datasets, subset=supplied is not None)
    fractions = cfg["split_fractions"]
    def discover():
        for name, root in cfg["roots"].items():
            paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".wav",".flac",".ogg",".aif",".aiff"})
            if not paths or (name == "BSD35K-CS" and len(paths) != cfg["bsd_expected"]):
                raise ValueError(f"Unexpected inventory for {name}: {len(paths)} files")
            for path in paths:
                yield {"path":str(path.resolve()), "dataset":name}
    result, groups, seen = [], {}, set()
    for row in supplied if supplied is not None else discover():
        name = row["dataset"]
        root = Path(cfg["roots"][name]).resolve()
        path = Path(row["path"])
        path = ((Path(source_csv).resolve().parent / path) if source_csv else path).resolve(strict=True)
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in seen:
            raise ValueError(f"duplicate original recording: {path}")
        seen.add(identity)
        registered = reference.get(str(path)) if reference is not None else None
        if reference is not None and path.is_relative_to(root) and not registered:
            raise ValueError(f"Registered path missing from full reference: {path}")
        if registered and (registered["dataset"] != name or row.get("source_id") not in (None, "", registered["source_id"])):
            raise ValueError(f"CSV dataset/source_id conflicts with {registered['source_id']} for {path}")
        origin = registered["source_id"] if registered else row.get("source_id")
        if not origin:
            if name in {"FSD50K","BSD35K-CS"} and path.stem.isdigit():
                origin = f"freesound:{int(path.stem)}"
            elif name == "FoleySet" and path.stem.isdigit():
                origin = foley_ids[path.name]
            else:
                origin = f"{name}:{path.relative_to(root) if path.is_relative_to(root) else path}"
        assignment = registered["split"] if registered else splits.get(path)
        if not assignment and supplied is None and name != "BSD35K-CS":
            raise ValueError(f"File missing from official split metadata: {path}")
        is_official = assignment is not None or bool(row.get("split"))
        if not assignment and row.get("split"):
            assignment = split_name(row["split"])
        if not assignment:
            key = f"{cfg['split_seed']}:{origin}".encode()
            u = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
            assignment = "train" if u < fractions[0] else "val" if u < sum(fractions[:2]) else "test"
        source_start = row.get("source_start")
        item = Source(name, path, origin, assignment, is_official,
                      int(source_start) if source_start not in (None, "") else None)
        if item.start is not None and item.start < 0:
            raise ValueError("source_start must be a nonnegative target-rate sample offset")
        groups.setdefault(origin, []).append(item)
        result.append(item)
    if not result:
        raise ValueError("Empty source inventory")
    if supplied is None and missing is not None:
        observed = {s.path for s in result}
        missing.extend(str(path) for path in sorted(splits.keys() - observed))
    # Stratify only original IDs without any split authority. Largest-remainder
    # allocation gives the requested ratio up to the indivisibility of a recording.
    unassigned = [origin for origin, group in groups.items() if not any(s.official for s in group)]
    for origin, split in fallback_splits(unassigned, cfg).items():
        for item in groups[origin]:
            item.proposed = split
    for group in groups.values():
        authoritative = [s.proposed for s in group if s.official]
        final = max(authoritative, key=SPLITS.index) if authoritative else group[0].proposed
        for item in group:
            item.split = final
    return result


def inventory(cfg, source_csv=None, missing=None, reference=None):
    """Read final registered assignments from the same catalogue used by the training loader."""
    if source_csv is None and reference is None:
        from .integrity import read_reference
        reference, _ = read_reference(Path(__file__).resolve().parents[1]/"prepared", cfg)
    return source_inventory(cfg, source_csv, missing, reference)
