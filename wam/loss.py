import torch
from torch import nn

from .config import choice, require
from .signal import FourierGrid, valid_steps


class Objective(nn.Module):
    """Return per-example terms, allowing exact distributed validation sums and counts."""
    def __init__(self, cfg):
        super().__init__()
        require(cfg, "loss")
        self.cfg = c = cfg["loss"]
        choice(c["reduction"], ("example_mean",), "loss.reduction")
        choice(c["kl_channels"], ("sum", "mean"), "loss.kl_channels")
        self.grids = nn.ModuleList(FourierGrid(fft, hop, win, offset, cfg["spectral"]["periodic"])
                                   for fft, hop, win, offset in c["resolutions"])
        weights = [c[k] for k in ("spectral_convergence", "linear_magnitude", "log_magnitude")]
        if not self.grids or min(weights) < 0 or max(weights) <= 0 or c["epsilon"] <= 0:
            raise ValueError("Specify MR-STFT resolutions, positive epsilon and nonnegative active weights")

    def spectral(self, pred, target, lengths):
        c = self.cfg
        terms = []
        for g in self.grids:
            pred_mag, target_mag = g.analysis(pred).abs(), g.analysis(target).abs()
            mask = valid_steps(lengths, pred_mag.shape[-1], g.hop)[:, None]
            diff = (pred_mag - target_mag) * mask
            bins = mask.sum((1, 2)) * diff.shape[1]
            error = pred.new_zeros(len(pred))
            if c["linear_magnitude"]:
                error = error + c["linear_magnitude"] * diff.abs().sum((1, 2)) / bins
            if c["log_magnitude"]:
                log_diff = (pred_mag + c["epsilon"]).log() - (target_mag + c["epsilon"]).log()
                error = error + c["log_magnitude"] * (log_diff.abs() * mask).sum((1, 2)) / bins
            if c["spectral_convergence"]:
                target_norm = torch.linalg.vector_norm(target_mag * mask, dim=(1, 2))
                floor = c["epsilon"] * bins.sqrt()
                relative = torch.linalg.vector_norm(diff, dim=(1, 2)) / torch.maximum(target_norm, floor)
                error = error + c["spectral_convergence"] * torch.where(target_norm > floor, relative, 0)
            terms.append(error)
        return torch.stack(terms).mean(0)

    def forward(self, result, target, lengths):
        mask = valid_steps(lengths, target.shape[-1], 1)
        pred = result["audio"][:, 0].float() * mask
        target = target[:, 0].float() * mask
        wave = (pred - target).abs().sum(-1) / lengths
        spectral = self.spectral(pred, target, lengths)
        mu, lv, valid = result["mu"].float(), result["logvar"].float(), result["latent_mask"]
        element = 0.5 * (mu.square() + torch.expm1(lv) - lv)
        channels = element.sum(-1) if self.cfg["kl_channels"] == "sum" else element.mean(-1)
        kl = (channels * valid).sum(-1) / valid.sum(-1)
        terms = dict(waveform=wave, mrstft=spectral, kl=kl)
        terms["total"] = sum(self.cfg[k] * term for k, term in terms.items())
        terms["reconstruction"] = wave + spectral
        return terms
