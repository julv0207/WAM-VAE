"""Build a prepared release from immutable, target-rate clip evidence."""
import hashlib
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf

from .data import AudioReader, offsets
from .integrity import read_reference, read_rows, seal
from .inventory import SPLITS, fallback_splits, has_registered, source_inventory, rows

# Verified NC AI release ERA identifiers. Similar titles or suffixes alone
# are not evidence of identity. Keep distinct segments within each family.
NC_ALIASES = (
    (1144052,1144056,1144060,1144068,1144071,1144073,1144074,1144076,1144080,1144082,1144085),
    (1145004,1145031,1145035,1145037,1145041,1145043,1145047,1145049,1145059,1145061,1145065),
    (381099,381100), (381105,381108), (595580,594945), (674446,655594),
)


def materialize(cfg, recordings, stage, workers=1):
    """Decode once. Decisions about split membership use all original groups."""
    if workers < 1:
        raise ValueError("Preparation workers must be positive")

    def read(index):
        item = recordings[index]
        try:
            with sf.SoundFile(item.path) as audio:
                rate = audio.samplerate
                if rate not in cfg["allowed_rates"] and cfg["other_rates"] == "log_skip":
                    return dict(rate=rate, skipped="unlisted_rate", clips=[])
                reader = AudioReader(audio, cfg)
                record = dict(rate=rate, clips=[])
                if reader.up != reader.down:
                    factor = max(reader.up, reader.down)
                    record["fir"] = dict(up=reader.up, down=reader.down, mode=reader.mode,
                        taps=2*cfg["fir_half_width"]*factor+1, window="kaiser", beta=cfg["kaiser_beta"],
                        normalized_cutoff=1/factor, scipy_version=scipy.__version__, padtype="constant")
                for j, start in enumerate(offsets(item.dataset, reader.length, cfg)):
                    pcm = np.ascontiguousarray(reader.read(start, cfg["samples"]), dtype="<f4")
                    name = f"{index // 1000}/{index}-{j}.npy"
                    dest = stage / "pending" / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    np.save(dest, pcm, allow_pickle=False)
                    record["clips"].append(dict(name=name, offset=start, valid=len(pcm),
                                                sha256=hashlib.sha256(pcm).hexdigest(), nonzero=bool(pcm.any())))
                return record
        except Exception as exc:
            raise ValueError(f"Preprocessing {item.path}: {exc}") from exc

    evidence = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(recordings), 256):
            indices = range(start, min(start + 256, len(recordings)))
            evidence.extend(pool.map(read, indices))
            if len(recordings) >= 10000 and start % 8192 == 0:
                print(f"Prepared {len(evidence)}/{len(recordings)} sources", flush=True)
    return evidence


class Groups:
    """Transitive recording equivalence, with an order-independent representative."""
    def __init__(self):
        self.parents = {}

    def root(self, key):
        parents = self.parents
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def connect(self, left, right):
        a, b = sorted((self.root(left), self.root(right)))
        self.parents[b] = a


def resolve(cfg, items, evidence, reference):
    links, pcm_owner, locked = Groups(), {}, {}
    # Reference groups are fixed. A subset may identify new evidence but may
    # never join two differently assigned groups in an already published release.
    for r in reference.values():
        group = r["group_id"]
        links.connect(r["source_id"], group)
        locked[group] = r["split"]
        for clip in r["clips"]:
            if clip["nonzero"]:
                pcm_owner[clip["sha256"]] = group

    nc_alias = {era: f"nc-recording:{family[0]}" for family in NC_ALIASES for era in family}
    nc_root = Path(cfg["roots"].get("NC_AI_data", "/nonexistent")).resolve()
    for item, record in zip(items, evidence, strict=True):
        known = reference.get(str(item.path))
        if known is not None:
            signature = [(c["offset"], c["valid"], c["sha256"]) for c in record["clips"]]
            original = [(c["offset"], c["valid"], c["sha256"]) for c in known["clips"]]
            if signature != original or record["rate"] != known["rate"]:
                raise ValueError(f"Source content changed since full reference: {item.path}")
        if item.dataset == "NC_AI_data" and item.path.is_relative_to(nc_root):
            era = item.path.name.partition("_")[0]
            if era.isdigit() and int(era) in nc_alias:
                links.connect(item.origin, nc_alias[int(era)])
        for clip in record["clips"]:
            if clip["nonzero"]:
                owner = pcm_owner.setdefault(clip["sha256"], item.origin)
                links.connect(item.origin, owner)
    anchor = {}
    for group, split in locked.items():
        key = links.root(group)
        if anchor.setdefault(key, split) != split:
            raise ValueError("Subset evidence connects different full-reference splits; rebuild the full release")
    families = defaultdict(list)
    for item in items:
        families[links.root(item.origin)].append(item)
    assigned = {}
    for key, family in families.items():
        official = [item.proposed for item in family if item.official]
        if key in anchor:
            assigned[key] = anchor[key]
        elif official:
            assigned[key] = max(official, key=SPLITS.index)
    assigned.update(fallback_splits(families.keys() - assigned.keys(), cfg))
    # Preserve the full release's public group IDs even for a one-row subset.
    public = {links.root(g): g for g in sorted(locked, reverse=True)}
    group_ids = {}
    for item in items:
        key = links.root(item.origin)
        item.split = assigned[key]
        group_ids[item.origin] = public.get(key, key)
    return group_ids


def publish(cfg, items, evidence, stage, *, scope, reference=None, parent=None):
    group_ids = resolve(cfg, items, evidence, reference or {})
    seen_intervals, seen_audio, candidates, fir = {}, {}, {}, {}
    with ExitStack() as files:
        outputs = {name: files.enter_context((stage / f"{name}.jsonl").open("w"))
                   for name in ("manifest","sources","skipped","split_changes","unresolved_intervals")}
        def write(name, **row):
            print(json.dumps(row, ensure_ascii=False), file=outputs[name])

        for item, record in zip(items, evidence, strict=True):
            source, origin, split = str(item.path), item.origin, item.split
            group = group_ids[origin]
            common = dict(source=source, dataset=item.dataset, source_id=origin, group_id=group, split=split)
            write("sources", **common, rate=record["rate"],
                  clips=[{k:v for k,v in clip.items() if k != "name"} for clip in record["clips"]])
            if item.proposed != split:
                write("split_changes", source=source, source_id=origin, group_id=group, before=item.proposed, after=split)
            if "skipped" in record:
                write("skipped", source=source, reason=record["skipped"], rate=record["rate"])
            if "fir" in record:
                fir[record["rate"]] = record["fir"]
            for clip in record["clips"]:
                start, n, checksum = clip["offset"], clip["valid"], clip["sha256"]
                absolute = None if item.start is None else item.start + start
                rel = str(Path(split) / clip["name"])
                pending = stage / "pending" / clip["name"]
                if origin.startswith("freesound:"):
                    interval = (origin, absolute, n)
                    previous = seen_intervals.get(interval) if absolute is not None else None
                    matches = seen_audio.setdefault((origin, checksum), {})
                    if previous is None and matches:
                        previous = next(iter(matches.values())) if absolute is None else matches.get(None)
                    if previous is not None:
                        write("skipped", source=source, source_id=origin, offset=start, source_start=absolute,
                              reason="duplicate_segment", retained=previous)
                        if absolute is not None:
                            seen_intervals[interval] = previous
                            if previous == matches.get(None):
                                matches[absolute] = matches.pop(None)
                        pending.unlink()
                        continue
                    if absolute is not None:
                        seen_intervals[interval] = rel
                    matches[absolute] = rel
                    peers = candidates.setdefault((origin,n), [])
                    for other_start, other_path in peers:
                        if absolute is None or other_start is None:
                            write("unresolved_intervals", source_id=origin, retained=[other_path,rel],
                                  reason="equal_length_different_pcm_unknown_origin_time")
                    peers.append((absolute,rel))
                destination = stage / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                pending.rename(destination)
                write("manifest", **common, path=rel, offset=start, source_start=absolute, valid=n,
                      sha256=checksum, nonzero=clip["nonzero"])
    if (stage / "pending").exists():
        _remove_empty_shards(stage / "pending")
    (stage / "resampling.json").write_text(json.dumps(fir, indent=2))
    return seal(stage, cfg, scope, parent)


def _remove_empty_shards(path):
    for child in path.iterdir():
        child.rmdir()
    path.rmdir()


def prepare(cfg, out, source_csv=None, reference_dir=None, workers=1):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reference, parent = None, None
    if source_csv:
        managed = has_registered(cfg, rows(source_csv), source_csv)
        if managed or reference_dir is not None:
            reference, parent = read_reference(reference_dir or Path(__file__).resolve().parents[1]/"prepared", cfg)
    missing = []
    items = source_inventory(cfg, source_csv, missing, reference=reference)
    if reference and any(str(item.path) not in reference for item in items):
        # External additions are only certified against this particular manifest.
        parent = None
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".wam-prep-") as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        (stage / "missing_official.json").write_text(json.dumps(missing, ensure_ascii=False, indent=2))
        evidence = materialize(cfg, items, stage, workers)
        publish(cfg, items, evidence, stage, scope="subset" if source_csv else "full", reference=reference, parent=parent)
        read_rows(stage, cfg, None)
        stage.rename(out)
