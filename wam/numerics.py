"""Distributed decisions and local evidence for non-finite training updates."""
from itertools import islice
import os

import torch
import torch.distributed as dist


def all_ranks_finite(terms, distributed):
    ok = torch.stack([t.detach().isfinite().all() for t in terms.values()]).all().to(torch.int32)
    if distributed:
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item())


@torch.no_grad()
def clip_gradients(model, max_norm):
    params = [p for p in model.parameters() if p.grad is not None]
    try:
        return torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
    # clip_grad_norm_ raises before modifying the gradients. Recompute the
    # reduction in double precision to distinguish overflow from bad elements.
    norm = torch.stack([p.grad.norm(dtype=torch.float64) for p in params]).norm()
    if norm.isfinite():
        scale = (max_norm / norm).clamp(max=1)
        for p in params:
            p.grad.mul_(scale)
    return norm


def record_failure(path, rank, epoch, batch, steps, reason, traces, model, train, sampler, batch_size):
    directory = path / "numerics" / f"epoch{epoch+1}-batch{batch}"
    directory.mkdir(parents=True, exist_ok=True)
    for trace in traces:
        offset = (trace["batch"] - 1) * batch_size
        indices = islice(iter(sampler), offset, offset + len(trace["x"]))
        clips = []
        for index, retries in zip(indices, trace["rejections"].tolist()):
            selected = next(islice(train._candidates(index, epoch), retries, None))
            row = train.rows[selected]
            clips.append(dict(path=row["path"], source=row.get("source"), start=train.crop_start(row, epoch)))
        trace["clips"] = clips
    evidence = dict(reason=reason, completed_updates=steps, batches=traces)
    if reason == "gradient":
        evidence["nonfinite_gradient_counts"] = {
            k: int((~p.grad.isfinite()).sum().item()) for k,p in model.named_parameters() if p.grad is not None}
    # Distinct filenames also preserve evidence if an epoch is replayed.
    suffix = f"{os.getpid()}.pt"
    torch.save(evidence, directory / f"rank{rank}-{suffix}")
    if rank == 0:
        torch.save(model.state_dict(), directory / f"model-{suffix}")
    return str(directory)
