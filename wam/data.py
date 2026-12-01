"""Read target-rate source intervals and load verified training, validation and test crops."""
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import firwin, resample_poly
from torch.utils.data import Dataset

from .config import choice, parser, read_config

from .integrity import read_rows


def offsets(dataset, length, cfg):
    size, count = cfg["samples"], cfg["maestro_segments"]
    if size <= 0 or count <= 0 or length <= 0:
        raise ValueError("Empty audio or nonpositive segment configuration")
    if dataset != "MAESTRO":
        return [0]
    if length < size * count:
        choice(cfg["maestro_short"], ("available", "error", "skip"), "maestro_short")
        if cfg["maestro_short"] == "skip":
            return []
        if cfg["maestro_short"] == "error":
            raise ValueError("MAESTRO source too short for the required non-overlapping segments")
        count = max(1, length // size)
    placement = choice(cfg["maestro_placement"], ("first", "uniform"), "maestro_placement")
    if placement == "uniform" and count == 1:
        return [max(0, (length - size) // 2)]
    if placement == "first":
        return [i * size for i in range(count)]
    return [i * (length - size) // (count - 1) for i in range(count)]


class AudioReader:
    """Read a target-rate interval with the FIR context and rational phase of the original file."""

    def __init__(self, audio, cfg):
        self.audio, self.cfg = audio, cfg
        sr, target = audio.samplerate, cfg["sample_rate"]
        g = math.gcd(sr, target)
        self.up, self.down = target // g, sr // g
        self.length = (len(audio) * self.up + self.down - 1) // self.down
        self.margin = 0
        if sr not in cfg["allowed_rates"]:
            raise ValueError(f"Unsupported sample rate: {sr}")
        if sr != target:
            width, beta = cfg["fir_half_width"], cfg["kaiser_beta"]
            if not isinstance(width, int) or width < 1 or beta is None or beta < 0:
                raise ValueError("Configure fir_half_width and kaiser_beta for resampling")
            factor = max(self.up, self.down)
            half = width * factor
            self.mode = choice(cfg["fir_mode"], ("scipy_default", "explicit"), "fir_mode")
            if self.mode == "scipy_default" and (width != 10 or beta != 5):
                raise ValueError("Select explicit FIR mode to override SciPy defaults")
            self.taps = None if self.mode == "scipy_default" else firwin(2 * half + 1, 1 / factor, window=("kaiser", beta)).astype(np.float32)
            self.margin = math.ceil(half / self.up) + self.down

    def read(self, offset, size):
        count = min(size, self.length - offset)
        first = max(0, offset * self.down // self.up - self.margin)
        first -= first % self.down
        end = min(len(self.audio), math.ceil((offset + count) * self.down / self.up) + self.margin)
        self.audio.seek(first)
        frames = self.audio.read(end - first, dtype="float32", always_2d=True)
        if frames.shape[1] > 1:
            mono = choice(self.cfg["mono"], ("mean", "first"), "mono")
            x = frames.mean(axis=1) if mono == "mean" else frames[:, 0]
        else:
            x = frames[:, 0]
        if self.up != self.down:
            if self.taps is None:
                x = resample_poly(x, self.up, self.down)
            else:
                x = resample_poly(x, self.up, self.down, window=self.taps)
        start = offset - first * self.up // self.down
        clip = x[start:start + count]
        if len(clip) != count or not np.isfinite(clip).all():
            raise ValueError(f"Invalid audio at target sample {offset}")
        return clip


def prepare(cfg, out, source_csv=None, reference_dir=None, workers=1):
    from .preparation import prepare as build_release
    return build_release(cfg, out, source_csv, reference_dir, workers)


class Clips(Dataset):
    def __init__(self, root, split, cfg, *, return_rejections=False):
        self.root = Path(root)
        self.split = choice(split, ("train", "val", "test"), "split")
        self.prepared_size = cfg["samples"]
        sizes = {"train": "train_samples", "val": "validation_samples", "test": "evaluation_samples"}
        self.size = cfg.get(sizes[split], self.prepared_size)
        if not 0 < self.size <= self.prepared_size:
            raise ValueError(f"Invalid {split} crop length {self.size} for prepared length {self.prepared_size}")
        self.crop_seed = cfg.get("crop_seed", cfg.get("split_seed", 42))
        self.return_rejections = return_rejections
        # Archived configurations predate the training-only silence filter.
        self.threshold_dbfs = cfg.get("silence_threshold_dbfs") if split == "train" else None
        self.max_retries = cfg.get("silence_max_retries") if self.threshold_dbfs is not None else 0
        if self.threshold_dbfs is not None:
            if not math.isfinite(self.threshold_dbfs):
                raise ValueError("data.silence_threshold_dbfs must be finite")
            if type(self.max_retries) is not int or self.max_retries < 0:
                raise ValueError("data.silence_max_retries must be a nonnegative integer")
        self.validation_crop = choice(cfg.get("validation_crop", "center"), ("center", "first"), "validation_crop")
        # Persistent workers see epoch updates without recreating their dataset.
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.rows, self.fingerprint, self.catalogue = read_rows(self.root, cfg, split)
        self._verified = {}
        if not self.rows:
            raise ValueError(f"Empty {split} split")

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch.fill_(epoch)

    def __getitem__(self, i):
        return self.get_at_epoch(i, self.epoch.item())

    def _candidates(self, i, epoch):
        yield i
        # Only a rejected primary crop advances the generator. Use a private RNG
        # so retries never consume sampler, posterior or worker RNG state.
        seed = f"silence:{self.crop_seed}:{epoch}:{self.rows[i]['path']}"
        others = len(self.rows) - 1
        for j in random.Random(seed).sample(range(others), min(self.max_retries, others)):
            yield j if j < i else j + 1

    def _read_crop(self, row, epoch):
        # Map the clip and touch only the selected interval. Copy-on-write leaves the
        # prepared file intact while providing a writable array to torch.from_numpy.
        path = self.root / row["path"]
        stat = path.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        clip = np.load(path, mmap_mode="c", allow_pickle=False)
        n = clip.size
        if clip.dtype != np.dtype("<f4") or clip.ndim != 1 or not 0 < n <= self.prepared_size or n != row["valid"]:
            raise ValueError(f"Invalid clip: {row['path']}")
        if self._verified.get(row["path"]) != stamp:
            if hashlib.sha256(clip).hexdigest() != row["sha256"]:
                raise ValueError(f"Prepared PCM digest mismatch: {row['path']}")
            self._verified[row["path"]] = stamp
        start = self.crop_start(row, epoch)
        return torch.from_numpy(clip[start:start + self.size])

    def crop_start(self, row, epoch):
        last = max(0, row["valid"] - self.size)
        if last and self.split == "train":
            key = f"{self.crop_seed}:{epoch}:{row['path']}".encode()
            return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (last + 1)
        return last // 2 if self.split == "val" and self.validation_crop == "center" else 0

    def get_at_epoch(self, i, epoch):
        """Return an accepted crop, optionally with the number rejected for this slot."""
        # Normalize negative indices before drawing distinct replacement rows.
        if i < 0:
            i += len(self.rows)
            if i < 0:
                raise IndexError("clip index out of range")
        for rejected, index in enumerate(self._candidates(i, epoch)):
            row = self.rows[index]
            x = self._read_crop(row, epoch)
            if self.threshold_dbfs is not None:
                peak = x.abs().max().item()
                if not math.isfinite(peak):
                    raise ValueError(f"Non-finite crop peak in {row['path']}")
                dbfs = 20 * math.log10(peak) if peak else -math.inf
                if dbfs < self.threshold_dbfs:
                    continue
            valid = x.numel()
            if valid < self.size:
                x = torch.nn.functional.pad(x, (0, self.size - valid))
            if self.return_rejections:
                return x[None], valid, rejected
            return x[None], valid
        raise RuntimeError(
            f"Training silence filter exhausted for {self.rows[i]['path']} at epoch {epoch}: "
            f"rejected {rejected + 1}/{rejected + 1} crops (100%) below {self.threshold_dbfs} dBFS; "
            f"last crop {row['path']} peaked at {dbfs:.3f} dBFS"
        )


def loader_options(cfg, device):
    """DataLoader kwargs shared by training, evaluation and profiling."""
    runtime = cfg["runtime"]
    workers = runtime["workers"]
    if workers < 0:
        raise ValueError("runtime.workers must be nonnegative")
    options = dict(num_workers=workers, pin_memory=runtime["pin_memory"] and device.type == "cuda")
    if workers:
        if runtime["prefetch_factor"] < 1:
            raise ValueError("runtime.prefetch_factor must be positive")
        options.update(persistent_workers=runtime["persistent_workers"], prefetch_factor=runtime["prefetch_factor"])
    return options


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--sources", help="CSV with dataset,path,split assigned per original recording")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help="Verified full prepared directory for registered subsets")
    p.add_argument("--workers", type=int, default=1, help="Parallel source decoders")
    args = p.parse_args()
    prepare(read_config(args.config, args.overlay)["data"], args.out, args.sources, args.reference, args.workers)
