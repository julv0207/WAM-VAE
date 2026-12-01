"""Single-device or torchrun DDP training, with epoch-boundary checkpoints."""
import json
import math
import os
import random
import time
from contextlib import ExitStack, nullcontext

import numpy as np
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .config import choice, parser, read_config, require
from .data import Clips, loader_options
from .loss import Objective
from .model import WAMVAE
from .numerics import all_ranks_finite, clip_gradients, record_failure
from .signal import valid_steps


def save(path, state):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    os.replace(pending, path)


LOSS_KEYS = ("waveform", "mrstft", "kl", "reconstruction", "total")


def rng_state(device):
    kind, keys, index, gauss, cached = np.random.get_state()
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                python=random.getstate(), numpy=(kind, keys.tolist(), index, gauss, cached))


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    random.setstate(state["python"])
    kind, keys, index, gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), index, gauss, cached))


def loss_terms(network, obj, x, lengths, bf16, sample, trace=None):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        result = network(x, lengths, sample=sample)
    if trace is not None and isinstance(result, dict):
        trace.update({k: result[k].detach() for k in ("mu", "logvar")})
    with torch.autocast(x.device.type, enabled=False):
        return obj(result, x, lengths)


@torch.no_grad()
def evaluate(model, objective, loader, device, distributed, sample, bf16, non_blocking=False,
             *, selection_threshold_dbfs=None):
    """Accumulate per-example means across ranks, with optional fixed-crop selection."""
    model.eval()
    keys = LOSS_KEYS
    select = selection_threshold_dbfs is not None
    sums = torch.zeros((2 if select else 1, len(keys) + 1), dtype=torch.float64, device=device)
    for x, lengths in loader:
        x, lengths = x.to(device, non_blocking=non_blocking), lengths.to(device, non_blocking=non_blocking)
        terms = loss_terms(model, objective, x, lengths, bf16, sample)
        values = torch.stack([terms[k] for k in keys], dim=1).double()
        sums[0, :-1] += values.sum(dim=0)
        sums[0, -1] += len(x)
        if select:
            valid = valid_steps(lengths, x.shape[-1], 1)[:, None, :]
            peak = x.abs().masked_fill(~valid, 0).amax(dim=(1, 2)).double()
            eligible = 20 * peak.log10() >= selection_threshold_dbfs
            sums[1, :-1] += values.masked_fill(~eligible[:, None], 0).sum(dim=0)
            sums[1, -1] += eligible.sum()
    if distributed:
        dist.all_reduce(sums)
    if not sums.isfinite().all() or sums[0, -1] == 0:
        raise ValueError("Non-finite evaluation losses or empty evaluation split")
    full = dict(zip(keys, (sums[0, :-1] / sums[0, -1]).tolist()))
    if not select:
        return full
    total, selected = map(int, sums[:, -1].tolist())
    if selected == 0:
        raise ValueError(f"No validation crop reached {selection_threshold_dbfs} dBFS among {total} examples")
    metrics = dict(zip(keys, (sums[1, :-1] / selected).tolist()))
    metrics.update({f"full_{k}": v for k, v in full.items()})
    metrics.update(examples_total=total, examples_selected=selected, examples_excluded=total - selected)
    return metrics


def fit(cfg, dataset, run_dir, resume, device):
    with ExitStack() as resources:
        _fit(cfg, dataset, run_dir, resume, device, resources)


def _fit(cfg, dataset, run_dir, resume, device, resources):
    require(cfg, "train", "loss", "spectral", "convnext", "wavelet", "attention", "temporal")
    t = cfg["train"]
    torch.use_deterministic_algorithms(cfg["runtime"]["deterministic"])
    choice(t["monitor"], LOSS_KEYS, "train.monitor")
    choice(t["validation_latent"], ("mean", "sample"), "train.validation_latent")
    population = choice(t.get("validation_population", "all"), ("all", "peak_eligible"), "train.validation_population")
    threshold = None
    if population == "peak_eligible":
        threshold = cfg["data"].get("silence_threshold_dbfs")
        if threshold is None or not math.isfinite(threshold):
            raise ValueError("Peak-eligible validation requires a finite data.silence_threshold_dbfs")
    if t["warmup_steps"] < 0 or t["min_delta"] < 0 or min(t["early_patience"], t["epochs"], t["batch_per_rank"]) < 1:
        raise ValueError("Invalid stopping, batch or warmup settings")
    distributed = dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    if world != t["world_size"]:
        raise ValueError(f"Configured world_size={t['world_size']}, launched {world} processes")
    bf16 = choice(t["precision"], ("bf16", "fp32"), "train.precision") == "bf16"
    if min(t["accumulation"], t["log_every_updates"], t["clip_norm"]) <= 0:
        raise ValueError("Invalid accumulation, clipping or logging configuration")
    train = Clips(dataset, "train", cfg["data"], return_rejections=True)
    val = Clips(dataset, "val", cfg["data"])
    if train.fingerprint != val.fingerprint:
        raise ValueError("Prepared release changed during loader initialization")
    if distributed:
        fingerprints = [None] * world
        dist.all_gather_object(fingerprints, train.fingerprint)
        if len(set(fingerprints)) != 1:
            raise ValueError("DDP ranks opened different prepared releases")
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=t["seed"], shuffle=True)
    args = dict(batch_size=t["batch_per_rank"], **loader_options(cfg, device))
    # Iterator construction must not consume posterior RNG when persistent workers restart.
    train_loader = DataLoader(train, sampler=sampler, generator=torch.Generator().manual_seed(t["seed"] + rank), **args)
    # No sampler padding in validation, including when a rank receives zero examples.
    val_loader = DataLoader(val, sampler=range(rank, len(val), world),
                            generator=torch.Generator().manual_seed(t["seed"] + world + rank), **args)
    transfer = cfg["runtime"]["non_blocking"] and device.type == "cuda"
    torch.manual_seed(t["seed"])
    model = WAMVAE(cfg).to(device)
    obj = Objective(cfg).to(device)
    network = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      broadcast_buffers=False) if distributed else model
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=t["betas"],
                            eps=t["adam_eps"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=t["lr_factor"], patience=t["lr_patience"], min_lr=t["min_lr"],
        threshold=t["min_delta"], threshold_mode="abs", cooldown=t["plateau_cooldown"], eps=t["plateau_eps"])
    limit = t["max_consecutive_skipped_updates"]
    if type(limit) is not int or limit < 1:
        raise ValueError("max_consecutive_skipped_updates must be a positive integer")
    skipped = consecutive = 0
    epoch, steps, bad, best = 0, 0, 0, float("inf")
    path = Path(run_dir)
    checkpoint = path / "last.pt"
    seed = t["seed"] + rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    run_id = None
    if resume:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # Older checkpoints predate the skip policy. All research settings still match exactly.
        ck["config"]["train"].setdefault("max_consecutive_skipped_updates", limit)
        skipped = ck.get("skipped_updates", 0)
        consecutive = ck.get("consecutive_skipped_updates", 0)
        if ck["config"] != cfg or ck["world"] != world or ck["dataset"] != str(Path(dataset).resolve()):
            raise ValueError("Resume requires matching configuration, dataset and world size")
        if ck.get("dataset_fingerprint") != train.fingerprint:
            raise ValueError("Resume requires the same verified prepared manifest and preprocessing fingerprint")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        epoch, steps, bad, best = (ck[k] for k in ("epoch", "steps", "bad", "best"))
        restore_rng(ck["random_states"][rank], device)
        run_id = ck.get("wandb_run_id")
        del ck
        if rank == 0:
            print(json.dumps(dict(resumed_epoch=epoch, completed_updates=steps, skipped_updates=skipped)), flush=True)
    elif rank == 0:
        path.mkdir(parents=True, exist_ok=False)
    run = None
    if rank == 0 and cfg["wandb"]["mode"] != "disabled":
        initial_rng = rng_state(device)
        import wandb

        tracking = cfg["wandb"]
        mode = choice(tracking["mode"], ("online", "offline"), "wandb.mode")
        run = resources.enter_context(wandb.init(
            project=tracking["project"], entity=tracking["entity"], name=tracking["name"],
            mode=mode, dir=str(path.resolve()), id=run_id, save_code=False,
            settings=wandb.Settings(disable_git=True, console="off", x_disable_meta=True,
                                    x_disable_stats=True, x_disable_machine_info=True),
            resume="must" if run_id and mode == "online" else None,
        ))
        run_id = run.id
        run.define_metric("train/*", step_metric="optimizer_update")
        run.define_metric("validation/*", step_metric="epoch")
        restore_rng(initial_rng, device)
    if distributed:
        dist.barrier()
    while epoch < t["epochs"] and (not t.get("early_stopping", True) or bad < t["early_patience"]):
        sampler.set_epoch(epoch)
        train.set_epoch(epoch)
        network.train()
        opt.zero_grad(set_to_none=True)
        traces = []
        discard_group = False
        examples = 0
        interval_examples = 0
        epoch_accepted = epoch_rejected = 0
        interval_start = time.perf_counter()
        totals = torch.zeros(len(LOSS_KEYS), device=device, dtype=torch.float64)
        for i, (x, lengths, rejections) in enumerate(train_loader, 1):
            # Count consumed batches only. Worker prefetch can run ahead of training.
            epoch_accepted += len(x)
            epoch_rejected += rejections.sum().item()
            update = i % t["accumulation"] == 0 or i == len(train_loader)
            if discard_group:
                discard_group = not update
                continue
            trace = dict(batch=i, x=x, lengths=lengths, rejections=rejections,
                         rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state())
            traces.append(trace)
            x, lengths = x.to(device, non_blocking=transfer), lengths.to(device, non_blocking=transfer)
            sync = nullcontext() if update or not distributed else network.no_sync()
            reason = None
            with sync:
                terms = loss_terms(network, obj, x, lengths, bf16, True, trace=trace)
                trace["losses"] = {k: v.detach() for k, v in terms.items()}
                if all_ranks_finite(terms, distributed):
                    terms["total"].sum().backward()
                else:
                    reason = "loss"
            if reason is None:
                examples += len(x)
                totals += torch.stack([terms[k].detach().double().sum() for k in LOSS_KEYS])
                if not update:
                    continue
                # DistributedSampler gives each rank the same actual group size.
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.div_(examples)
                norm = clip_gradients(model, t["clip_norm"])
                if not all_ranks_finite({"norm": norm}, distributed):
                    reason = "gradient"
            if reason:
                del terms  # Release the skipped forward graph before the next microbatch.
                directory = record_failure(path, rank, epoch, i, steps, reason, traces, model,
                                           train, sampler, t["batch_per_rank"])
                skipped += 1
                consecutive += 1
                if rank == 0:
                    print(json.dumps(dict(skipped_updates=skipped, reason=reason, evidence=directory,
                                          epoch=epoch+1, batch=i, completed_updates=steps)), flush=True)
                    if run is not None:
                        run.log({"optimizer_update":steps, "train/skipped_updates":skipped,
                                 "train/consecutive_skipped_updates":consecutive, "train/skip_reason":reason})
                opt.zero_grad(set_to_none=True)
                examples = 0
                totals.zero_()
                traces.clear()
                discard_group = not update
                if consecutive >= limit:
                    raise FloatingPointError(f"{consecutive} consecutive skipped updates; evidence in {directory}")
                continue
            consecutive = 0
            traces.clear()
            if steps < t["warmup_steps"]:
                for group in opt.param_groups:
                    group["lr"] = t["lr"] * (steps + 1) / t["warmup_steps"]
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
            interval_examples += world * examples
            if steps == 1 or steps % t["log_every_updates"] == 0 or i == len(train_loader):
                counts = torch.tensor([epoch_accepted, epoch_rejected], device=device, dtype=torch.int64)
                if distributed:
                    dist.all_reduce(totals)
                    dist.all_reduce(counts)
                if rank == 0:
                    accepted, rejected = counts.tolist()
                    attempts = accepted + rejected
                    crop_stats = dict(crop_attempts=attempts, silence_rejected=rejected,
                                      silence_rejection_rate=rejected / attempts)
                    raw = dict(zip(LOSS_KEYS, (totals / (world * examples)).tolist()))
                    weighted = {k:raw[k] * cfg["loss"][k] for k in ("waveform", "mrstft", "kl")}
                    clips_per_second = interval_examples / (time.perf_counter() - interval_start)
                    if run is not None:
                        run.log({"optimizer_update":steps, "train/lr":opt.param_groups[0]["lr"],
                                 "train/grad_norm_before_clip":norm.item(), "train/examples":world*examples,
                                 "train/clips_per_second":clips_per_second, "train/skipped_updates":skipped,
                                 "train/input_audio_seconds_per_second":clips_per_second * train.size / cfg["data"]["sample_rate"],
                                 **{f"train/{k}":v for k,v in crop_stats.items()},
                                 **{f"train/{k}":v for k,v in raw.items()},
                                 **{f"train/weighted_{k}":v for k,v in weighted.items()}})
                    print(json.dumps(dict(step=steps, examples=world*examples, lr=opt.param_groups[0]["lr"],
                                          clips_per_second=clips_per_second, grad_norm_before_clip=norm.item(),
                                          losses=raw, weighted=weighted, **crop_stats)), flush=True)
                interval_examples = 0
                interval_start = time.perf_counter()
            totals.zero_()
            examples = 0
        # The final accumulation group can be skipped before the regular training log.
        counts = torch.tensor([epoch_accepted, epoch_rejected], device=device, dtype=torch.int64)
        if distributed:
            dist.all_reduce(counts)
        accepted, rejected = counts.tolist()
        crop_stats = dict(crop_attempts=accepted + rejected, silence_rejected=rejected,
                          silence_rejection_rate=rejected / (accepted + rejected))
        metrics = evaluate(model, obj, val_loader, device, distributed, t["validation_latent"] == "sample",
                           bf16, transfer, selection_threshold_dbfs=threshold)
        score = metrics[t["monitor"]]
        improved = score < best - t["min_delta"]
        best, bad = (score, 0) if improved else (best, bad + 1)
        if steps >= t["warmup_steps"]:
            scheduler.step(score)
        epoch += 1
        local_state = rng_state(device)
        random_states = [local_state] if rank == 0 else None
        if distributed:
            random_states = [None] * world if rank == 0 else None
            dist.gather_object(local_state, random_states, dst=0)
        if rank == 0:
            state = dict(config=cfg, model=model.state_dict(), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), best=best, bad=bad, epoch=epoch, steps=steps,
                         skipped_updates=skipped, consecutive_skipped_updates=consecutive,
                         metrics=metrics, train_crop_stats=crop_stats, random_states=random_states, wandb_run_id=run_id,
                         world=world, dataset=str(Path(dataset).resolve()), dataset_fingerprint=train.fingerprint,
                         dataset_catalogue=train.catalogue)
            if improved:
                save(path / "best.pt", state)
            save(checkpoint, state)
            if run is not None:
                run.log({"epoch":epoch, "optimizer_update":steps, "validation/best":best,
                         **{f"validation/{k}":v for k,v in metrics.items()}})
            print(json.dumps(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], validation=metrics)), flush=True)


def main():
    p = parser(__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = p.parse_args()
    cfg = read_config(args.config, args.overlay)
    local = int(os.environ.get("LOCAL_RANK", 0))
    kind = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(kind, local) if kind == "cuda" else torch.device(kind)
    if kind == "cuda":
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if kind == "cuda" else "gloo")
    try:
        fit(cfg, args.data, args.output_dir, args.resume, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
