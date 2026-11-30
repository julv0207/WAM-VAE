from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from .config import choice


def valid_steps(lengths, count, step):
    """A frame/latent is valid if its hop cell contains any original samples."""
    return torch.arange(count, device=lengths.device) * step < lengths[:, None]


def complex_power(z, exponent):
    # Define the value and subgradient at an exactly silent bin explicitly.
    magnitude = z.abs()
    safe = torch.where(magnitude > 0, magnitude, 1)
    return z * safe.pow(exponent - 1)


class FourierGrid(nn.Module):
    """Explicit frame centers. The same support, crop and window define analysis and synthesis."""

    def __init__(self, fft, hop, win, offset, periodic):
        super().__init__()
        if not (0 < hop < win <= fft and 0 <= offset < hop and fft % 2 == 0):
            raise ValueError("Invalid FFT, hop, window length or frame center")
        self.fft, self.hop = fft, hop
        self.left = fft // 2 - offset
        short = torch.hann_window(win, periodic=periodic)
        before = (fft - win) // 2
        self.register_buffer("window", F.pad(short, (before, fft - win - before)))
        # Check all cropped samples even for a one-frame signal.
        if self.left < 0 or self.left + hop > fft or (self.window[self.left:self.left + hop] == 0).any():
            raise ValueError("Window and offset leave uncovered output samples at a boundary")

    def analysis(self, x):
        length = x.shape[-1]
        frames = (length + self.hop - 1) // self.hop
        right = (frames - 1) * self.hop + self.fft - length - self.left
        padded = F.pad(x.float(), (self.left, right))
        return torch.stft(padded, self.fft, self.hop, window=self.window,
                          center=False, return_complex=True)

    def synthesis(self, spectrum):
        frames = spectrum.shape[-1]
        width = (frames - 1) * self.hop + self.fft
        def overlap(columns):
            return F.fold(columns, (1, width), (1, self.fft), stride=(1, self.hop))[:, 0, 0]
        frames_td = torch.fft.irfft(spectrum, n=self.fft, dim=1)
        summed = overlap(frames_td * self.window[:, None])
        weights = overlap(self.window.square()[None, :, None].expand(1, -1, frames))
        region = slice(self.left, self.left + frames * self.hop)
        return summed[:, region] / weights[:, region]


def audio_grid(spec, fft):
    choice(spec["boundary"], ("zero",), "spectral.boundary")
    choice(spec["window"], ("hann",), "spectral.window")
    choice(spec["gain"], ("window_sum",), "spectral.gain")
    return FourierGrid(fft, spec["hop"], fft, spec["center_offset"], spec["periodic"])


def morse_response(omega, gamma, beta):
    """Positive-frequency order-zero GMW, bandpass normalized (peak amplitude two)."""
    peak = (beta / gamma) ** (1 / gamma)
    positive = omega > 0
    w = torch.where(positive, omega, 1)
    log_response = beta * (w.log() - w.new_tensor(peak).log()) + beta / gamma - w.pow(gamma)
    return torch.where(positive, 2 * torch.exp(log_response), 0)


class MorseFeatures(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w, s = cfg["wavelet"], cfg["spectral"]
        self.w, self.hop, self.offset = w, s["hop"], s["center_offset"]
        self.rate = cfg["data"]["sample_rate"]
        self.chunk = cfg["runtime"]["cwt_chunk_scales"]
        choice(w["normalization"], ("bandpass",), "wavelet.normalization")
        choice(w["temporal_alignment"], ("sample_then_pool",), "wavelet.temporal_alignment")
        choice(w["band_alignment"], ("power_overlap",), "wavelet.band_alignment")
        if not (0 < w["low_hz"] < w["high_hz"] <= self.rate / 2 and w["scales"] >= 2
                and w["gamma"] > 0 and w["time_bandwidth"] > 0 and w["epsilon"] > 0
                and w["local_window_frames"] > 0 and w["local_window_frames"] % 2
                and w["boundary_pad_samples"] >= 0 and 0 <= w["nyquist_weight"] <= 1 and self.chunk > 0):
            raise ValueError("Invalid Morse wavelet range, normalization or neighborhood")
        centers = torch.linspace(torch.tensor(w["low_hz"]).double().log(),
                                 torch.tensor(w["high_hz"]).double().log(), w["scales"],
                                 dtype=torch.float64).exp()
        self.register_buffer("centers", centers)
        if self.offset != self.hop // 2:
            raise ValueError("Sample aggregation expects a half-hop center")
        if len(w["aggregation"]) != 3 or any(a not in {"mean", "max"} for a in w["aggregation"]):
            raise ValueError("Set one aggregation per mandatory routing feature")
        self.reference_n = cfg["data"]["samples"] + 2 * w["boundary_pad_samples"]
        self.bands = s["bands"]
        # Keep the historical checkpoint representation. Other input lengths use
        # overlap integrals on their own FFT frequency grid.
        self.register_buffer("overlap", self.band_weights(self.reference_n, self.bands).float())
        self._grids = OrderedDict()

    def _apply(self, fn, recurse=True):
        self._grids.clear()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._grids.clear()
        return super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def _grid(self, n, dtype):
        # Two entries retain the train and full-length evaluation grids while
        # bounding memory for arbitrary inference lengths. Never checkpoint FFT caches.
        key = (n, dtype)
        if key in self._grids:
            self._grids.move_to_end(key)
            return self._grids[key]
        hz = torch.fft.rfftfreq(n, 1 / self.rate, device=self.centers.device, dtype=dtype)
        filters = torch.cat([self.response(hz, c, n) for c in self.centers.to(dtype).split(self.chunk)])
        overlap = self.overlap if n == self.reference_n else self.band_weights(n, self.bands).float()
        if len(self._grids) == 2:
            self._grids.popitem(last=False)
        self._grids[key] = (filters, overlap)
        return filters, overlap

    def response(self, hz, centers, n):
        gamma = self.w["gamma"]
        beta = self.w["time_bandwidth"] / gamma
        omega = (beta / gamma) ** (1 / gamma) * hz / centers[:, None]
        response = morse_response(omega, gamma, beta)
        if n % 2 == 0:
            response[:, -1] *= self.w["nyquist_weight"]
        return response

    def band_weights(self, n, bands):
        """Integrate the discrete power response using fractional FFT-bin cell widths (Hz)."""
        device = self.centers.device
        hz = torch.fft.rfftfreq(n, 1 / self.rate, device=device, dtype=torch.float64)
        delta = self.rate / n
        lo = (hz - delta / 2).clamp_min(0)
        hi = (hz + delta / 2).clamp_max(self.rate / 2)
        edges = torch.linspace(0, self.rate / 2, bands + 1, device=device, dtype=hz.dtype)
        # One row per scale. Prefix integrals allow fractional intersections at band edges.
        idx = torch.searchsorted(hi, edges).clamp_max(len(hz) - 1)
        pieces = []
        for centers in self.centers.split(self.chunk):
            power = self.response(hz, centers, n).square()
            prefix = F.pad((power * (hi - lo)).cumsum(-1), (1, 0))
            integral = prefix[:, idx] + power[:, idx] * (edges - lo[idx])
            pieces.append(integral.diff().clamp_min(0))
        mass = torch.cat(pieces, 0).T
        if (mass.sum(1) == 0).any():
            raise ValueError("No represented wavelet power in a frequency band")
        return mass / mass.sum(1, keepdim=True)

    def coefficients(self, x):
        """Full sample-rate analytic coefficients, one bounded scale chunk at a time."""
        pad = self.w["boundary_pad_samples"]
        padded = F.pad(x, (pad, pad))
        n = padded.shape[-1]
        spectrum = torch.fft.rfft(padded)
        filters, _ = self._grid(n, x.dtype)
        for response in filters.split(self.chunk):
            yield torch.fft.ifft(spectrum[:, None] * response, n=n)[..., pad:pad + x.shape[-1]]

    @staticmethod
    def window_sum(x, width):
        # Sum each sliding window with two block-local scans. Avoid subtracting
        # long nearly equal running sums when a loud transient is followed by silence.
        n = x.shape[-1]
        left = width // 2
        right = width - 1 - left
        padded = F.pad(x, (left, right))
        padded = F.pad(padded, (0, (-padded.shape[-1]) % width + width))
        blocks = padded.unflatten(-1, (-1, width))
        suffix = blocks.flip([-1]).cumsum(-1).flip([-1])
        prefix = F.pad(blocks.cumsum(-1)[..., :-1], (1, 0))
        return (suffix[..., :-1, :] + prefix[..., 1:, :]).flatten(-2)[..., :n]

    def forward(self, x, lengths):
        with torch.autocast(x.device.type, enabled=False):
            return self.sample_features(x.float(), lengths)

    def sample_features(self, x, lengths):
        length = x.shape[-1]
        pos = torch.arange(length, device=x.device)
        valid = pos < lengths[:, None]
        width = self.hop * self.w["local_window_frames"]
        left = width // 2
        count = (torch.minimum(pos - left + width, lengths[:, None]) -
                 (pos - left).clamp_min(0)).clamp_min(1)[:, None]
        cells = valid.unflatten(-1, (-1, self.hop))[:, None]
        cell_counts = cells.sum(-1).clamp_min(1)
        active = cells.any(-1)
        _, overlap = self._grid(length + 2*self.w["boundary_pad_samples"], x.dtype)
        def aggregate(value, method):
            v = value.unflatten(-1, (-1, self.hop))
            if method == "mean":
                return (v * cells).sum(-1) / cell_counts
            maxima = v.masked_fill(~cells, -torch.inf).amax(-1)
            return torch.where(active, maxima, 0)
        output = None
        start = 0
        for z in self.coefficients(x * valid):
            mag = z.abs() * valid[:, None]
            power = mag.square()
            mean = self.window_sum(mag, width) / count
            energy = self.window_sum(power, width) / count
            eps = self.w["epsilon"]
            log_pool, diff_pool, contrast_pool = self.w["aggregation"]
            features = [aggregate((mag + eps).log(), log_pool),
                        aggregate(F.pad(mag.diff().abs(), (1, 0)) / (mean + eps), diff_pool),
                        aggregate(((power + eps) / (energy + eps)).log(), contrast_pool)]
            if self.w["variance"]:
                features.append(aggregate((energy - mean.square()).clamp_min(0), "mean"))
            if self.w["phase_increment"]:
                phase = torch.angle(z[..., 1:] * z[..., :-1].conj())
                features.append(aggregate(F.pad(phase, (1, 0)), "mean"))
            weights = overlap[:, start:start + z.shape[1]]
            contribution = torch.einsum("ks,bfst->bfkt", weights, torch.stack(features, 1))
            output = contribution if output is None else output + contribution
            start += z.shape[1]
        return output
