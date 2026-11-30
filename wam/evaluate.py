"""Evaluate a trained checkpoint on full-length prepared test clips with the posterior mean."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import read_config
from .data import Clips, loader_options
from .loss import Objective
from .model import WAMVAE
from .train import evaluate


def test_checkpoint(path, dataset, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    # Earlier checkpoints carry the original 442,368-sample geometry and lack
    # loader tuning fields. Keep their model and signal settings.
    defaults = read_config(Path(__file__).resolve().parents[1] / "configs/notion.yaml")
    cfg["runtime"] = {**defaults["runtime"], **cfg["runtime"]}
    model = WAMVAE(cfg)
    model.load_state_dict(ck["model"])
    test = Clips(dataset, "test", cfg["data"])
    verified = "dataset_catalogue" in ck
    if (verified or "dataset_fingerprint" in ck) and ck.get("dataset_catalogue") != test.catalogue:
        raise ValueError("Test data belongs to a different verified split catalogue")
    del ck
    runtime = cfg["runtime"]
    loader = DataLoader(test, batch_size=runtime["evaluation_batch_size"], **loader_options(cfg, device))
    metrics = evaluate(model.to(device), Objective(cfg).to(device), loader, device, distributed=False,
                       sample=False, bf16=cfg["train"]["precision"] == "bf16",
                       non_blocking=runtime["non_blocking"] and device.type == "cuda")
    return dict(split="test", examples=len(test), input_samples=test.size, posterior="mean", metrics=metrics,
                dataset_fingerprint=test.fingerprint, training_catalogue_verified=verified)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = p.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(json.dumps(test_checkpoint(args.checkpoint, args.data, device)))


if __name__ == "__main__":
    main()
