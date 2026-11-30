import argparse
import os
from pathlib import Path

import yaml


def read_config(path, overlay=None):
    cfg = yaml.safe_load(Path(path).read_text())
    overlays = [overlay] if isinstance(overlay, (str, Path)) else overlay or []
    for overlay in overlays:
        for group, fields in yaml.safe_load(Path(overlay).read_text()).items():
            if group not in cfg or not isinstance(fields, dict):
                raise ValueError(f"Unknown configuration group: {group}")
            unknown = fields.keys() - cfg[group].keys()
            if unknown:
                raise ValueError(f"Unknown keys in {group}: {sorted(unknown)}")
            cfg[group].update(fields)
    data = cfg["data"]
    base = Path(os.environ.get("WAM_DATA_ROOT", Path(__file__).resolve().parents[2]))
    data["roots"] = {name: str((base / root).resolve()) for name, root in data["roots"].items()}
    data["foley_metadata"] = str((base / data["foley_metadata"]).resolve())
    return cfg


def require(cfg, *groups):
    missing = [f"{group}.{k}" for group in groups for k, v in cfg[group].items() if v is None]
    if missing:
        raise ValueError("Unresolved configuration: " + ", ".join(missing))


def choice(value, allowed, name):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, received {value!r}")
    return value


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/notion.yaml"))
    p.add_argument("--overlay", action="append", help="YAML fields overriding the base configuration")
    return p
