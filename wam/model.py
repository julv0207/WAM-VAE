"""From-scratch WAM-VAE. Public latent layout is [batch, latent time, channels]."""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import choice, require
from .signal import MorseFeatures, audio_grid, complex_power, valid_steps


class ConvNeXt(nn.Module):
    def __init__(self, dim, kernel, cfg):
        super().__init__()
        conv = nn.Conv1d if isinstance(kernel, int) else nn.Conv2d
        bias = cfg["affine_bias"]
        self.depthwise = conv(dim, dim, kernel, padding="same", groups=dim, bias=bias)
        expanded = dim * cfg["expansion"]
        self.channels = nn.Sequential(nn.LayerNorm(dim, eps=cfg["norm_eps"], elementwise_affine=cfg["norm_affine"]),
                                      nn.Linear(dim, expanded, bias=bias), nn.GELU(), nn.Linear(expanded, dim, bias=bias))
        self.scale = nn.Parameter(torch.full((dim,), cfg["layer_scale"]))
        if cfg["drop_path"] != 0:
            raise ValueError("V1 specifies drop_path=0")

    def forward(self, x):
        v = self.depthwise(x).movedim(1, -1)
        v = self.channels(v)
        return x + (v * self.scale.to(v.dtype)).movedim(-1, 1)


class SpectralBranch(nn.Module):
    def __init__(self, fft, cfg):
        super().__init__()
        s = cfg["spectral"]
        self.grid = audio_grid(s, fft)
        self.alpha = s["alpha"]
        self.recompute = cfg["runtime"]["checkpoint_spectral"]
        self.stages = nn.ModuleList()
        count, spacing, origin, channels = fft // 2 + 1, 1, 0., 2
        bias = cfg["convnext"]["affine_bias"]
        for dim, depth, (k, step, pad) in zip(s["channels"], s["depths"], s["frequency_convs"][s["ffts"].index(fft)], strict=True):
            enter = nn.Conv2d(channels, dim, (k, 1), stride=(step, 1), padding=(pad, 0), bias=bias)
            blocks = nn.ModuleList(ConvNeXt(dim, s["kernel"], cfg["convnext"]) for _ in range(depth))
            self.stages.append(nn.ModuleList([enter, blocks]))
            # Physical center of the receptive field in units of original FFT bins.
            origin += ((k - 1) / 2 - pad) * spacing
            spacing *= step
            count = (count + 2 * pad - k) // step + 1
            channels = dim
        locations = origin + torch.arange(count, dtype=torch.float64) * spacing
        self.register_buffer("bin_hz", locations * cfg["data"]["sample_rate"] / fft, persistent=False)
        bins = (locations * (2 * s["bands"] / fft)).floor().long().clamp(0, s["bands"] - 1)
        self.sizes = torch.bincount(bins, minlength=s["bands"]).tolist()
        if min(self.sizes) == 0:
            raise ValueError(f"Frequency downsampling of FFT {fft} leaves an empty physical band")
        self.projections = nn.ModuleList(nn.Linear(n * channels, s["band_dim"], bias=bias) for n in self.sizes)

    def forward(self, x, mask):
        with torch.autocast(x.device.type, enabled=False):
            spectrum = complex_power(self.grid.analysis(x.float()) / self.grid.window.sum(), self.alpha)
        v = torch.stack((spectrum.real, spectrum.imag), dim=1) * mask
        for enter, blocks in self.stages:
            v = enter(v) * mask
            for block in blocks:
                if self.recompute and self.training and torch.is_grad_enabled():
                    v = checkpoint(block, v, use_reentrant=False) * mask
                else:
                    v = block(v) * mask
        bands = v.permute(0, 3, 2, 1).split(self.sizes, dim=2)
        return torch.stack([proj(b.flatten(2)) for proj, b in zip(self.projections, bands)], dim=2)


class RoutingEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w = cfg["wavelet"]
        self.features = MorseFeatures(cfg)
        channels = 3 + int(w["variance"]) + int(w["phase_increment"])
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for dim in w["channels"]:
            self.convs.append(nn.Conv2d(channels, dim, w["kernel"], padding="same", bias=cfg["convnext"]["affine_bias"]))
            self.norms.append(nn.LayerNorm(dim, eps=cfg["convnext"]["norm_eps"],
                                           elementwise_affine=cfg["convnext"]["norm_affine"]))
            channels = dim

    def forward(self, x, mask, lengths):
        v = self.features(x, lengths)
        for conv, norm in zip(self.convs, self.norms):
            v = nn.functional.silu(norm(conv(v).movedim(1, -1))).movedim(-1, 1) * mask[:, None, None]
        return v.permute(0, 3, 2, 1)


class ResolutionAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        s, a = cfg["spectral"], cfg["attention"]
        d, model = s["band_dim"], a["dim"]
        if model % a["heads"]:
            raise ValueError("attention.dim must be divisible by heads")
        self.heads, self.width = a["heads"], model // a["heads"]
        qdim = cfg["wavelet"]["channels"][-1]
        bias = cfg["convnext"]["affine_bias"]
        def norm(n):
            return nn.RMSNorm(n, eps=a["norm_eps"], elementwise_affine=cfg["convnext"]["norm_affine"])
        self.pre_q, self.pre_h = norm(qdim), norm(d)
        self.q = nn.Linear(qdim, model, bias=bias)
        self.k, self.v = nn.Linear(d, model, bias=bias), nn.Linear(d, model, bias=bias)
        self.q_norm, self.k_norm = norm(self.width), norm(self.width)
        self.resolution = nn.Parameter(torch.zeros(len(s["ffts"]), d))
        if choice(a["embedding_init"], ("normal", "zeros"), "attention.embedding_init") == "normal":
            nn.init.normal_(self.resolution, std=a["embedding_std"])
        self.dropout = nn.Dropout(a["dropout"])
        self.output = nn.Linear(model, d, bias=bias)

    def forward(self, g, h, mask):
        shape = (self.heads, self.width)
        q = self.q_norm(self.q(self.pre_q(g)).unflatten(-1, shape))
        h = self.pre_h(h + self.resolution)
        k = self.k_norm(self.k(h).unflatten(-1, shape))
        v = self.v(h).unflatten(-1, shape)
        scores = (q.unsqueeze(3) * k).sum(-1) / math.sqrt(self.width)
        # [batch, time, band, resolution, head]; no temporal attention.
        weights = scores.float().softmax(3).to(v.dtype) * mask[:, :, None, None, None]
        fused = (self.dropout(weights).unsqueeze(-1) * v).sum(3).flatten(-2)
        return self.output(fused) * mask[:, :, None, None], weights


class WAMVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        require(cfg, "spectral", "convnext", "wavelet", "attention", "temporal")
        s, t = cfg["spectral"], cfg["temporal"]
        choice(cfg["convnext"]["parameter_init"], ("torch_native",), "convnext.parameter_init")
        bias = cfg["convnext"]["affine_bias"]
        choice(s["valid_cells"], ("any_sample",), "spectral.valid_cells")
        self.hop = s["hop"]
        self.step, self.shuffle = t["down_stride"], t["shuffle"]
        self.factor = self.step ** len(t["encoder_depths"])
        if (self.factor != self.shuffle ** len(t["decoder_depths"])
                or t["down_kernel"] - 2 * t["down_padding"] != self.step or s["alpha"] <= 0):
            raise ValueError("Incompatible frame, compression or synthesis geometry")
        self.branches = nn.ModuleList(SpectralBranch(fft, cfg) for fft in s["ffts"])
        self.routing = RoutingEncoder(cfg)
        self.attention = ResolutionAttention(cfg)
        dim = t["hidden"]
        self.freq_proj = nn.Linear(s["bands"] * s["band_dim"], dim, bias=bias)
        def stage(depth):
            return nn.ModuleList(ConvNeXt(dim, t["kernel"], cfg["convnext"]) for _ in range(depth))
        self.encoder = nn.ModuleList(nn.ModuleList([
            stage(depth), nn.Conv1d(dim, dim, t["down_kernel"], self.step, t["down_padding"], bias=bias)
        ]) for depth in t["encoder_depths"])
        self.mean, self.logvar = nn.Linear(dim, t["latent"]), nn.Linear(dim, t["latent"])
        self.from_z = nn.Linear(t["latent"], dim, bias=bias)
        self.decoder = nn.ModuleList(nn.ModuleList([nn.Linear(dim, self.shuffle * dim, bias=bias), stage(depth)])
                                     for depth in t["decoder_depths"])
        self.head = nn.Linear(dim, 2 * (s["decoder_fft"] // 2 + 1), bias=bias)
        self.output_grid = audio_grid(s, s["decoder_fft"])
        self.alpha = s["alpha"]

    def encode(self, audio, lengths, *, sample=True):
        if audio.ndim != 3 or audio.shape[1] != 1 or audio.shape[-1] == 0:
            raise ValueError("Expected nonempty mono audio [B,1,L]")
        if lengths.shape != (audio.shape[0],):
            raise ValueError("Expected one positive valid length per clip")
        size = audio.shape[-1]
        valid = ((lengths > 0) & (lengths <= size)).all()
        if audio.is_cuda:
            torch._assert_async(valid, "Invalid clip duration")
        elif not valid:
            raise ValueError("Invalid clip duration")
        x = audio[:, 0] * valid_steps(lengths, size, 1)
        tail = -size % (self.hop * self.factor)
        if tail:
            x = nn.functional.pad(x, (0, tail))
        nframes = x.shape[-1] // self.hop
        mask = valid_steps(lengths, nframes, self.hop)
        h = torch.stack([branch(x, mask[:, None, None]) for branch in self.branches], dim=3)
        fused, weights = self.attention(self.routing(x, mask, lengths), h, mask)
        v = self.freq_proj(fused.flatten(2)).transpose(1, 2) * mask[:, None]
        hop = self.hop
        for blocks, down in self.encoder:
            for block in blocks:
                v = block(v) * mask[:, None]
            v = down(v)
            hop *= self.step
            mask = valid_steps(lengths, v.shape[-1], hop)
            v = v * mask[:, None]
        v = v.transpose(1, 2)
        mu = self.mean(v).float() * mask[..., None]
        logvar = self.logvar(v).float() * mask[..., None]
        with torch.autocast(v.device.type, enabled=False):
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu) if sample else mu
        return dict(z=z * mask[..., None], mu=mu, logvar=logvar, latent_mask=mask, routing=weights)

    def decode(self, z):
        v = self.from_z(z)
        for expand, blocks in self.decoder:
            # [B,T,r*D] -> [B,T,r,D] -> [B,T*r,D].
            v = expand(v).reshape(v.shape[0], v.shape[1] * self.shuffle, -1).transpose(1, 2)
            for block in blocks:
                v = block(v)
            v = v.transpose(1, 2)
        real, imag = self.head(v).float().transpose(1, 2).chunk(2, dim=1)
        with torch.autocast(v.device.type, enabled=False):
            imag = nn.functional.pad(imag[:, 1:-1], (0, 0, 1, 1))
            spectrum = complex_power(torch.complex(real, imag), 1 / self.alpha) * self.output_grid.window.sum()
            return self.output_grid.synthesis(spectrum)[:, None]

    def forward(self, audio, lengths, sample=True):
        result = self.encode(audio, lengths, sample=sample)
        result["audio"] = self.decode(result["z"])[..., :audio.shape[-1]]
        return result
