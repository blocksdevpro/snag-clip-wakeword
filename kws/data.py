"""Training-batch factory (runs in DataLoader workers, CPU).

Cuts clips into fixed windows, writes per-frame targets, and draws the noise, babble and
room responses that augment.py mixes in on the GPU.

Frame targets (one per 20 ms output frame):
   1  the wake phrase just ended: the model must fire somewhere in here (max-pooled)
   0  the model must stay quiet
  -1  don't care (mid-phrase, or after the phrase when the speaker keeps talking)
"""
from __future__ import annotations

from pathlib import Path
import queue
import threading

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset

from .audio import SR, Bank
from .model import OUT_HOP

RIR_LEN = SR  # 1 s of room response


def decision_frame(sample) -> int:
    """First output frame that has heard audio up to `sample` (frame i has heard samples < (i+1)*OUT_HOP)."""
    return int(np.ceil(sample / OUT_HOP)) - 1


def load_meta(dataset_dir) -> pd.DataFrame:
    """Dataset metadata plus `on_samp` / `off_samp` / `n_samp`: wake-phrase (or speech) boundaries in samples."""
    meta = pd.read_parquet(Path(dataset_dir) / "meta.parquet")
    lengths = Bank(dataset_dir).lengths

    def col(name):
        return meta[name].to_numpy(np.float64) if name in meta else np.full(len(meta), np.nan)

    on, off = col("phrase_onset_s"), col("phrase_offset_s")
    on = np.where(np.isnan(on), col("onset_s"), on)
    off = np.where(np.isnan(off), col("offset_s"), off)
    on = np.nan_to_num(on, nan=0.0) * SR
    off = np.where(np.isnan(off), lengths / SR, off) * SR
    meta["on_samp"] = np.clip(on, 0, lengths).astype(np.int64)
    meta["off_samp"] = np.clip(off, 0, lengths).astype(np.int64)
    meta["n_samp"] = lengths
    return meta


def place(x: np.ndarray, start: int, length: int) -> np.ndarray:
    """Zero window of `length` with x[0] landing at index `start` (may be negative or overrun)."""
    out = np.zeros(length, np.float32)
    a, b = max(0, start), min(length, start + len(x))
    if b > a:
        out[a:b] = x[a - start : b - start]
    return out


class TrainStream(IterableDataset):
    def __init__(self, cfg, data, noise=None, rir=None, background=(), mined=()):
        self.cfg = cfg
        self.L = int(round(cfg.window_sec * SR / OUT_HOP)) * OUT_HOP
        self.T = self.L // OUT_HOP
        self.clips = Bank(data)
        meta = load_meta(data)
        train = meta[meta["split"] == "train"]
        pos, neg = train[train["label"] == 1], train[train["label"] == 0]
        if len(pos) == 0:
            raise SystemExit("No label=1 (wake word) clips in the train split. Prepare the shards that contain positives.")
        if len(neg) == 0:
            raise SystemExit("No label=0 clips in the train split.")
        self.pos_idx = pos.index.to_numpy()
        self.pos_on, self.pos_off = pos["on_samp"].to_numpy(), pos["off_samp"].to_numpy()
        self.neg_idx = neg.index.to_numpy()
        w = np.ones(len(neg))
        if "adversarial_distance" in neg:
            d = neg["adversarial_distance"].to_numpy()
            for k, v in cfg.adv_weights.items():
                w[d == int(k)] = float(v)
        self.neg_cum = np.cumsum(w) / w.sum()

        self.noise = Bank(noise) if noise else None
        self.rir = Bank(rir) if rir else None
        self.background = [Bank(p) for p in background]
        self.mined = [Bank(p) for p in mined]
        self.bg_cum = np.cumsum([b.seconds for b in self.background]) if self.background else None

        share = {"pos": cfg.mix_pos, "neg": cfg.mix_neg, "background": cfg.mix_background, "mined": cfg.mix_mined}
        if not self.mined:
            share["background" if self.background else "neg"] += share.pop("mined")
        if not self.background:
            share["neg"] += share.pop("background")
        total = sum(share.values())
        self.counts = {k: int(round(cfg.batch_size * v / total)) for k, v in share.items()}
        self.counts["neg"] += cfg.batch_size - sum(self.counts.values())

        p = np.array([cfg.p_clean, cfg.p_noise_bank if self.noise else 0.0, cfg.p_babble, cfg.p_synthetic])
        self.noise_p = p / p.sum()

    # ---- sources -------------------------------------------------------------------------
    def _positive(self, rng, tgt):
        c = self.cfg
        j = int(rng.integers(len(self.pos_idx)))
        x = self.clips.get(int(self.pos_idx[j]))
        on, off = int(self.pos_on[j]), int(self.pos_off[j])
        # put the end of the phrase at a random spot, leaving room for the positive window after it
        hi = self.L - int(c.pos_after * SR) - OUT_HOP
        lo = min(hi, max(int(0.8 * SR), off - on + int(0.1 * SR)))
        shift = int(rng.integers(lo, hi + 1)) - off
        tgt[: max(0, decision_frame(on + shift + c.neg_until * SR))] = 0
        a = max(0, decision_frame(off + shift - c.pos_before * SR))
        b = min(self.T, decision_frame(off + shift + c.pos_after * SR) + 1)
        tgt[a:b] = 1
        return place(x, shift, self.L)

    def _negative(self, rng):
        i = int(self.neg_idx[min(int(np.searchsorted(self.neg_cum, rng.random())), len(self.neg_idx) - 1)])
        x = self.clips.get(i)
        if len(x) <= self.L:
            return place(x, int(rng.integers(0, self.L - len(x) + 1)), self.L)
        return place(x, -int(rng.integers(0, len(x) - self.L + 1)), self.L)

    def _background(self, rng):
        k = min(int(np.searchsorted(self.bg_cum, rng.random() * self.bg_cum[-1], side="right")), len(self.background) - 1)
        return self.background[k].random_crop(self.L, rng)

    def _mined(self, rng):
        bank = self.mined[int(rng.integers(len(self.mined)))]
        x = bank.get(int(rng.integers(len(bank))))[-self.L :]  # mined clips end 0.5 s after the false alarm
        return place(x, self.L - len(x), self.L)

    def _babble(self, rng):
        out = np.zeros(self.L, np.float32)
        for _ in range(int(rng.integers(1, 4))):
            x = self.clips.get(int(self.neg_idx[rng.integers(len(self.neg_idx))]))
            start = int(rng.integers(-len(x) // 2, self.L - len(x) // 2 + 1))
            out += place(x, start, self.L) * 10 ** (rng.uniform(-6, 0) / 20)
        return out

    def _noise(self, rng):
        """-> (kind, noise, snr). kind: 0 clean, 1 noise bank, 2 babble, 3 synthetic (made on GPU)."""
        kind = int(rng.choice(4, p=self.noise_p))
        noise = np.zeros(self.L, np.float32)
        if kind == 1:
            noise = self.noise.random_crop(self.L, rng)
            if np.sqrt(np.mean(noise**2)) < 1e-4:
                kind = 3
        elif kind == 2:
            noise = self._babble(rng)
        snr = rng.uniform(*(self.cfg.babble_snr if kind == 2 else self.cfg.snr))
        return kind, noise, snr

    def _rir(self, rng):
        h = np.zeros(RIR_LEN, np.float32)
        if rng.random() >= self.cfg.p_reverb:
            h[0] = 1.0
        elif self.rir is not None and rng.random() < 0.8:
            r = self.rir.get(int(rng.integers(len(self.rir))))
            r = r[int(np.argmax(np.abs(r))) :][:RIR_LEN]  # align the direct path to t=0
            h[: len(r)] = r / (np.abs(r[0]) + 1e-8)
        else:  # synthetic room: exponentially decaying noise tail behind a direct impulse
            rt60 = rng.uniform(0.15, 0.9)
            n = min(RIR_LEN, int(rt60 * SR))
            tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / SR / rt60)
            tail[0] = 0.0
            drr = rng.uniform(-2.0, 12.0)  # direct-to-reverberant ratio, dB
            h[:n] = tail * np.sqrt(10 ** (-drr / 10) / (np.sum(tail**2) + 1e-12))
            h[0] = 1.0
        return h

    # ---- batches -------------------------------------------------------------------------
    def make_batch(self, rng):
        B, L, T = sum(self.counts.values()), self.L, self.T
        speech = np.zeros((B, L), np.float32)
        noise = np.zeros((B, L), np.float32)
        rir = np.zeros((B, RIR_LEN), np.float32)
        target = np.full((B, T), -1, np.int8)
        kind = np.zeros(B, np.int64)
        snr = np.zeros(B, np.float32)
        negative_sources = {"neg": self._negative, "background": self._background, "mined": self._mined}
        k = 0
        for src, n in self.counts.items():
            for _ in range(n):
                if src == "pos":
                    speech[k] = self._positive(rng, target[k])
                else:
                    target[k] = 0
                    speech[k] = negative_sources[src](rng)
                kind[k], noise[k], snr[k] = self._noise(rng)
                rir[k] = self._rir(rng)
                k += 1
        return {
            "speech": torch.from_numpy(speech),
            "noise": torch.from_numpy(noise),
            "noise_kind": torch.from_numpy(kind),
            "snr": torch.from_numpy(snr),
            "rir": torch.from_numpy(rir),
            "target": torch.from_numpy(target),
        }

    def __iter__(self):
        rng = np.random.default_rng(torch.initial_seed() % 2**63)
        while True:
            yield self.make_batch(rng)


# ======================================================================================
# GPU-resident / hybrid batch stream (zero CPU bottleneck, automatic VRAM budget fallback)
# ======================================================================================

def _copy_memmap_to_gpu(mm: np.ndarray, device: torch.device) -> torch.Tensor:
    """Copy a 1-D int16 memmap into a GPU tensor (plus 1 trailing zero sentinel) in 64 MB chunks."""
    n = len(mm)
    buf = torch.empty(n + 1, dtype=torch.int16, device=device)
    chunk = 32 * 1024 * 1024  # 32M int16 = 64 MB
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        buf[s:e].copy_(torch.from_numpy(np.array(mm[s:e], copy=True)), non_blocking=False)
    buf[n] = 0
    return buf


class _AudioBank:
    """Wraps a Bank with optional int16 GPU residency and fast vectorized GPU or CPU-int16 gather."""

    def __init__(self, bank: Bank, device: torch.device, name: str = ""):
        self.bank = bank
        self.name = name
        self.device = device
        self.n_clips = len(bank)
        self.n_samples = len(bank.mm)
        self.nbytes = (self.n_samples + 1) * 2
        self.min_len = int(bank.lengths.min()) if self.n_clips > 0 else 0
        self.use_int32 = self.n_samples < (1 << 30)  # < 2.14 GB: off + rel never overflows int32
        self.on_gpu = False
        self.buf_gpu: torch.Tensor | None = None

        off_dtype = torch.int32 if self.use_int32 else torch.int64
        self.offsets_gpu = torch.as_tensor(bank.offsets, dtype=off_dtype, device=device)
        self.lengths_gpu = torch.as_tensor(bank.lengths, dtype=torch.int64, device=device)
        self.cum_gpu = torch.as_tensor(bank._cum, dtype=torch.float64, device=device)
        self.total_samples = float(bank._cum[-1]) if len(bank._cum) else 0.0

    def try_load_gpu(self, budget_bytes: int) -> int:
        if self.nbytes > budget_bytes or self.n_samples == 0:
            return 0
        try:
            self.buf_gpu = _copy_memmap_to_gpu(self.bank.mm, self.device)
            self.on_gpu = True
            return self.nbytes
        except torch.cuda.OutOfMemoryError:
            self.buf_gpu = None
            torch.cuda.empty_cache()
            return 0

    def gather_gpu(
        self, clip_idx: torch.Tensor, starts: torch.Tensor, L: int, t_grid32: torch.Tensor, contiguous_crop: bool = False
    ) -> torch.Tensor:
        M = clip_idx.numel()
        if M == 0:
            return torch.empty((0, L), dtype=torch.float32, device=self.device)
        off = self.offsets_gpu[clip_idx]
        if contiguous_crop and self.min_len >= L:
            # Every clip is >= L and starts <= 0 with -starts + L <= clen -> all samples valid
            if self.use_int32:
                idx = (off - starts.to(torch.int32))[:, None] + t_grid32
            else:
                idx = (off - starts.to(torch.int64))[:, None] + t_grid32.to(torch.int64)
            return torch.mul(self.buf_gpu[idx], 1.0 / 32768.0)
        if self.use_int32:
            clen = self.lengths_gpu[clip_idx].to(torch.int32)
            rel = t_grid32 - starts.to(torch.int32)[:, None]
            valid = (rel >= 0) & (rel < clen[:, None])
            idx = torch.where(valid, off[:, None] + rel, self.n_samples)
        else:
            clen = self.lengths_gpu[clip_idx]
            rel = t_grid32.to(torch.int64) - starts.to(torch.int64)[:, None]
            valid = (rel >= 0) & (rel < clen[:, None])
            idx = torch.where(valid, off[:, None] + rel, self.n_samples)
        return torch.mul(self.buf_gpu[idx], 1.0 / 32768.0)

    def gather_cpu_int16(self, clip_idx_np: np.ndarray, starts_np: np.ndarray, L: int, out_np: np.ndarray):
        mm = self.bank.mm
        offsets = self.bank.offsets
        lengths = self.bank.lengths
        for k in range(len(clip_idx_np)):
            ci = int(clip_idx_np[k])
            o = int(offsets[ci])
            ln = int(lengths[ci])
            s = int(starts_np[k])
            a = 0 if s < 0 else s
            b = L if s + ln > L else s + ln
            if a == 0 and b == L:
                out_np[k] = mm[o - s : o - s + L]
            else:
                out_np[k] = 0
                if b > a:
                    out_np[k, a:b] = mm[o + a - s : o + b - s]

    def sample_crop_params_gpu(self, M: int, L: int, gen: torch.Generator):
        """Sample clip indices (proportional to length) and placement starts matching Bank.random_crop."""
        u = torch.rand(M, generator=gen, device=self.device, dtype=torch.float64) * self.total_samples
        ci = torch.searchsorted(self.cum_gpu, u, right=True).clamp(max=self.n_clips - 1)
        clen = self.lengths_gpu[ci]
        span = (L - clen).abs() + 1
        r = torch.minimum(
            (torch.rand(M, generator=gen, device=self.device, dtype=torch.float64) * span).floor().long(),
            span - 1,
        )
        starts = torch.where(clen <= L, r, -r)
        return ci, starts

    def sample_crop_params_cpu(self, M: int, L: int, rng: np.random.Generator):
        u = rng.random(M) * self.total_samples
        ci = np.minimum(np.searchsorted(self.bank._cum, u, side="right"), self.n_clips - 1)
        clen = self.bank.lengths[ci]
        span = np.abs(L - clen) + 1
        r = (rng.random(M) * span).astype(np.int64)
        r = np.minimum(r, span - 1)
        starts = np.where(clen <= L, r, -r)
        return ci, starts


class _RirBank(_AudioBank):
    """RIR bank with precomputed direct-path alignment and normalization factors."""

    def __init__(self, bank: Bank, device: torch.device, name: str = "rir"):
        super().__init__(bank, device, name=name)
        mm = bank.mm
        n = len(bank)
        d_off = np.empty(n, np.int64)
        a_len = np.empty(n, np.int64)
        inv_d = np.empty(n, np.float32)
        for i in range(n):
            o, ln = int(bank.offsets[i]), int(bank.lengths[i])
            if ln == 0:
                d_off[i], a_len[i], inv_d[i] = o, 0, 0.0
                continue
            raw = mm[o : o + ln]
            peak = int(np.argmax(np.abs(raw.astype(np.int32))))
            d_off[i] = o + peak
            a_len[i] = min(RIR_LEN, ln - peak)
            r0 = abs(float(raw[peak]) / 32768.0)
            inv_d[i] = 1.0 / (r0 + 1e-8)
        self.direct_offsets = d_off
        self.aligned_lengths = a_len
        self.inv_direct = inv_d
        off_dtype = torch.int32 if self.use_int32 else torch.int64
        self.direct_offsets_gpu = torch.as_tensor(d_off, dtype=off_dtype, device=device)
        self.aligned_lengths_gpu = torch.as_tensor(a_len, dtype=torch.int64, device=device)
        self.inv_direct_gpu = torch.as_tensor(inv_d, dtype=torch.float32, device=device)

    def gather_rir_gpu(self, rir_idx: torch.Tensor, t_rir32: torch.Tensor) -> torch.Tensor:
        M = rir_idx.numel()
        if M == 0:
            return torch.empty((0, RIR_LEN), dtype=torch.float32, device=self.device)
        off = self.direct_offsets_gpu[rir_idx]
        if self.use_int32:
            clen = self.aligned_lengths_gpu[rir_idx].to(torch.int32)
            valid = t_rir32 < clen[:, None]
            idx = torch.where(valid, off[:, None] + t_rir32, self.n_samples)
        else:
            clen = self.aligned_lengths_gpu[rir_idx]
            t64 = t_rir32.to(torch.int64)
            valid = t64 < clen[:, None]
            idx = torch.where(valid, off[:, None] + t64, self.n_samples)
        h = torch.mul(self.buf_gpu[idx], 1.0 / 32768.0)
        return h.mul_(self.inv_direct_gpu[rir_idx][:, None])

    def gather_rir_cpu_int16(self, rir_idx_np: np.ndarray, out_np: np.ndarray) -> np.ndarray:
        mm = self.bank.mm
        for k in range(len(rir_idx_np)):
            ci = int(rir_idx_np[k])
            o = int(self.direct_offsets[ci])
            ln = int(self.aligned_lengths[ci])
            if ln == RIR_LEN:
                out_np[k] = mm[o : o + RIR_LEN]
            else:
                out_np[k] = 0
                if ln > 0:
                    out_np[k, :ln] = mm[o : o + ln]
        return self.inv_direct[rir_idx_np]


class GPUTrainStream:
    """Fast GPU batch factory with automatic per-bank VRAM budget and pinned-int16 CPU fallback.

    - Keeps as many int16 audio banks in GPU memory as safely fit (priority: dataset, rir, noise,
      mined, background), reserving headroom for model, activations, FFTs, and validation.
    - Generates synthetic RIRs, babble mixing, crops, and frame targets directly on GPU with
      exact statistical equivalence to TrainStream.
    - Any bank that does not fit in GPU memory stays memory-mapped on disk and is prefetched as
      raw int16 slices on a lightweight background thread into reusable pinned host buffers.
    """

    def __init__(
        self,
        cfg,
        data,
        noise=None,
        rir=None,
        background=(),
        mined=(),
        device: torch.device | str = "cuda",
        workers: int = 6,
        seed: int = 5678,
        gpu_bank_bytes: int | None = None,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.workers = workers
        self.L = int(round(cfg.window_sec * SR / OUT_HOP)) * OUT_HOP
        self.T = self.L // OUT_HOP

        self.clips = Bank(data)
        meta = load_meta(data)
        train = meta[meta["split"] == "train"]
        pos, neg = train[train["label"] == 1], train[train["label"] == 0]
        if len(pos) == 0:
            raise SystemExit("No label=1 (wake word) clips in the train split. Prepare the shards that contain positives.")
        if len(neg) == 0:
            raise SystemExit("No label=0 clips in the train split.")
        self.pos_idx = pos.index.to_numpy(np.int64, copy=True)
        self.pos_on = pos["on_samp"].to_numpy(np.int64, copy=True)
        self.pos_off = pos["off_samp"].to_numpy(np.int64, copy=True)
        self.neg_idx = neg.index.to_numpy(np.int64, copy=True)
        w = np.ones(len(neg), dtype=np.float64)
        if "adversarial_distance" in neg:
            d = neg["adversarial_distance"].to_numpy()
            for k, v in cfg.adv_weights.items():
                w[d == int(k)] = float(v)
        self.neg_cum = np.cumsum(w) / w.sum()

        self.noise = Bank(noise) if noise else None
        self.rir = Bank(rir) if rir else None
        self.background = [Bank(p) for p in background]
        self.mined = [Bank(p) for p in mined]
        self.bg_cum = np.cumsum([b.seconds for b in self.background], dtype=np.float64) if self.background else None

        share = {"pos": cfg.mix_pos, "neg": cfg.mix_neg, "background": cfg.mix_background, "mined": cfg.mix_mined}
        if not self.mined:
            share["background" if self.background else "neg"] += share.pop("mined")
        if not self.background:
            share["neg"] += share.pop("background")
        total = sum(share.values())
        self.counts = {k: int(round(cfg.batch_size * v / total)) for k, v in share.items()}
        self.counts["neg"] += cfg.batch_size - sum(self.counts.values())
        self.B = sum(self.counts.values())

        p = np.array([cfg.p_clean, cfg.p_noise_bank if self.noise else 0.0, cfg.p_babble, cfg.p_synthetic], np.float64)
        self.noise_p = p / p.sum()
        self.noise_cum = np.cumsum(self.noise_p)

        # GPU metadata tensors
        dev = self.device
        self.pos_idx_gpu = torch.as_tensor(self.pos_idx, dtype=torch.long, device=dev)
        self.pos_on_gpu = torch.as_tensor(self.pos_on, dtype=torch.int64, device=dev)
        self.pos_off_gpu = torch.as_tensor(self.pos_off, dtype=torch.int64, device=dev)
        self.neg_idx_gpu = torch.as_tensor(self.neg_idx, dtype=torch.long, device=dev)
        self.neg_cum_gpu = torch.as_tensor(self.neg_cum, dtype=torch.float64, device=dev)
        self.noise_cum_gpu = torch.as_tensor(self.noise_cum, dtype=torch.float64, device=dev)
        self.bg_cum_gpu = (
            torch.as_tensor(self.bg_cum, dtype=torch.float64, device=dev) if self.bg_cum is not None else None
        )

        # Cached index grids on GPU
        self._t_grid32 = torch.arange(self.L, dtype=torch.int32, device=dev)[None, :]
        self._t_rir32 = torch.arange(RIR_LEN, dtype=torch.int32, device=dev)[None, :]
        self._t_rir_f32 = torch.arange(RIR_LEN, dtype=torch.float32, device=dev)[None, :]
        self._f_grid = torch.arange(self.T, dtype=torch.int64, device=dev)[None, :]

        # Wrap banks and allocate VRAM budget in priority order
        self.clips_bank = _AudioBank(self.clips, dev, name="dataset")
        self.rir_bank = _RirBank(self.rir, dev, name="rir") if self.rir is not None else None
        self.noise_bank = _AudioBank(self.noise, dev, name="noise") if self.noise is not None else None
        self.mined_banks = [_AudioBank(b, dev, name=f"mined[{i}]") for i, b in enumerate(self.mined)]
        self.bg_banks = [_AudioBank(b, dev, name=f"background[{i}]") for i, b in enumerate(self.background)]

        if gpu_bank_bytes is None:
            free_b, total_b = torch.cuda.mem_get_info(dev)
            reserve = min(int(3.5 * 1024**3), max(int(2.2 * 1024**3), int(0.20 * total_b)))
            budget = max(0, free_b - reserve)
        else:
            budget = max(0, int(gpu_bank_bytes))

        priority: list[_AudioBank] = [self.clips_bank]
        if self.rir_bank is not None:
            priority.append(self.rir_bank)
        if self.noise_bank is not None:
            priority.append(self.noise_bank)
        priority.extend(sorted(self.mined_banks, key=lambda b: b.nbytes))
        priority.extend(sorted(self.bg_banks, key=lambda b: b.nbytes))

        self.gpu_bank_bytes_used = 0
        for b in priority:
            used = b.try_load_gpu(budget - self.gpu_bank_bytes_used)
            self.gpu_bank_bytes_used += used

        all_banks = (
            [self.clips_bank]
            + ([self.rir_bank] if self.rir_bank else [])
            + ([self.noise_bank] if self.noise_bank else [])
            + self.mined_banks
            + self.bg_banks
        )
        self.bank_locations = {
            b.name: f"{'GPU' if b.on_gpu else 'CPU memmap'} ({b.nbytes / 1e6:.0f} MB)" for b in all_banks
        }

        # Determine which sources need CPU prefetching
        self._cpu_clips = not self.clips_bank.on_gpu
        self._cpu_noise = self.noise_bank is not None and not self.noise_bank.on_gpu
        self._cpu_rir = self.rir_bank is not None and not self.rir_bank.on_gpu
        self._cpu_bg = any(not b.on_gpu for b in self.bg_banks)
        self._cpu_mined = any(not b.on_gpu for b in self.mined_banks)
        self._any_cpu = self._cpu_clips or self._cpu_noise or self._cpu_rir or self._cpu_bg or self._cpu_mined

        self._main_rng = np.random.default_rng(seed)
        self._prefetch_rng = np.random.default_rng(seed + 1)
        # Tiny ring of pinned int64 buffers to ship B-element routing indices in one async H2D copy (zero sync)
        self._idx_pins = [torch.empty(12 * self.B, dtype=torch.int64, pin_memory=True) for _ in range(8)]
        self._idx_events: list[torch.cuda.Event | None] = [None] * len(self._idx_pins)
        self._idx_pin_cursor = 0
        self._slots = []
        self._free_q: queue.Queue | None = None
        self._ready_q: queue.Queue | None = None
        self._stop_ev: threading.Event | None = None
        self._thread: threading.Thread | None = None

        if self._any_cpu:
            n_slots = 6 if workers > 0 else 1
            for _ in range(n_slots):
                self._slots.append(self._alloc_cpu_slot())
            if workers > 0:
                self._free_q = queue.Queue()
                self._ready_q = queue.Queue(maxsize=4)
                self._stop_ev = threading.Event()
                for i in range(n_slots):
                    self._free_q.put((i, None))
                self._thread = threading.Thread(target=self._prefetch_loop, daemon=True, name="kws-cpu-prefetch")
                self._thread.start()

    # ---- CPU fallback slot allocation & filling (only for banks that overflow VRAM) ------
    def _alloc_cpu_slot(self) -> dict:
        slot = {}
        n_pos = self.counts.get("pos", 0)
        n_neg = self.counts.get("neg", 0)
        n_bg = self.counts.get("background", 0)
        n_mined = self.counts.get("mined", 0)
        if self._cpu_clips:
            if n_pos > 0:
                slot["pos_i16"] = torch.empty((n_pos, self.L), dtype=torch.int16, pin_memory=True)
                slot["pos_tgt"] = torch.empty((n_pos, self.T), dtype=torch.int8, pin_memory=True)
            if n_neg > 0:
                slot["neg_i16"] = torch.empty((n_neg, self.L), dtype=torch.int16, pin_memory=True)
            slot["bab_f32"] = torch.empty((self.B, self.L), dtype=torch.float32, pin_memory=True)
        if self._cpu_bg and n_bg > 0:
            slot["bg_i16"] = torch.empty((n_bg, self.L), dtype=torch.int16, pin_memory=True)
        if self._cpu_mined and n_mined > 0:
            slot["mined_i16"] = torch.empty((n_mined, self.L), dtype=torch.int16, pin_memory=True)
        if self._cpu_noise:
            slot["nb_i16"] = torch.empty((self.B, self.L), dtype=torch.int16, pin_memory=True)
        if self._cpu_rir:
            slot["rir_i16"] = torch.empty((self.B, RIR_LEN), dtype=torch.int16, pin_memory=True)
            slot["rir_scale"] = torch.empty((self.B,), dtype=torch.float32, pin_memory=True)
        return slot

    def _fill_cpu_slot(self, slot: dict, rng: np.random.Generator) -> dict:
        meta = {}
        c = self.cfg
        n_pos = self.counts.get("pos", 0)
        n_neg = self.counts.get("neg", 0)
        n_bg = self.counts.get("background", 0)
        n_mined = self.counts.get("mined", 0)

        if self._cpu_clips:
            if n_pos > 0:
                j = rng.integers(0, len(self.pos_idx), size=n_pos)
                ci = self.pos_idx[j]
                on = self.pos_on[j]
                off = self.pos_off[j]
                hi = self.L - int(c.pos_after * SR) - OUT_HOP
                lo = np.minimum(hi, np.maximum(int(0.8 * SR), off - on + int(0.1 * SR)))
                span = hi - lo + 1
                end_pos = lo + np.minimum((rng.random(n_pos) * span).astype(np.int64), span - 1)
                shift = end_pos - off
                self.clips_bank.gather_cpu_int16(ci, shift, self.L, slot["pos_i16"].numpy())
                tgt = slot["pos_tgt"].numpy()
                tgt.fill(-1)
                neg_end = np.maximum(0, np.ceil((on + shift + c.neg_until * SR) / OUT_HOP).astype(np.int64) - 1)
                a = np.maximum(0, np.ceil((off + shift - c.pos_before * SR) / OUT_HOP).astype(np.int64) - 1)
                b = np.minimum(self.T, np.ceil((off + shift + c.pos_after * SR) / OUT_HOP).astype(np.int64))
                for k in range(n_pos):
                    tgt[k, : neg_end[k]] = 0
                    tgt[k, a[k] : b[k]] = 1
            if n_neg > 0:
                idx_in_neg = np.minimum(np.searchsorted(self.neg_cum, rng.random(n_neg)), len(self.neg_idx) - 1)
                ci = self.neg_idx[idx_in_neg]
                clen = self.clips.lengths[ci]
                span = np.abs(self.L - clen) + 1
                r = np.minimum((rng.random(n_neg) * span).astype(np.int64), span - 1)
                starts = np.where(clen <= self.L, r, -r)
                self.clips_bank.gather_cpu_int16(ci, starts, self.L, slot["neg_i16"].numpy())

        if self._cpu_bg and n_bg > 0:
            ks = np.minimum(
                np.searchsorted(self.bg_cum, rng.random(n_bg) * self.bg_cum[-1], side="right"),
                len(self.bg_banks) - 1,
            )
            cpu_rows = []
            gpu_rows_by_bank = {}
            out_np = slot["bg_i16"].numpy()
            offset = 0
            for bi, bank in enumerate(self.bg_banks):
                rows = np.nonzero(ks == bi)[0]
                if len(rows) == 0:
                    continue
                if bank.on_gpu:
                    gpu_rows_by_bank[bi] = rows
                else:
                    ci, starts = bank.sample_crop_params_cpu(len(rows), self.L, rng)
                    bank.gather_cpu_int16(ci, starts, self.L, out_np[offset : offset + len(rows)])
                    offset += len(rows)
                    cpu_rows.append(rows)
            meta["bg_cpu_rows"] = np.concatenate(cpu_rows) if cpu_rows else np.empty(0, np.int64)
            meta["bg_gpu_rows"] = gpu_rows_by_bank

        if self._cpu_mined and n_mined > 0:
            ks = rng.integers(0, len(self.mined_banks), size=n_mined)
            cpu_rows = []
            gpu_rows_by_bank = {}
            out_np = slot["mined_i16"].numpy()
            offset = 0
            for bi, bank in enumerate(self.mined_banks):
                rows = np.nonzero(ks == bi)[0]
                if len(rows) == 0:
                    continue
                if bank.on_gpu:
                    gpu_rows_by_bank[bi] = rows
                else:
                    ci = rng.integers(0, bank.n_clips, size=len(rows))
                    starts = self.L - bank.bank.lengths[ci]
                    bank.gather_cpu_int16(ci, starts, self.L, out_np[offset : offset + len(rows)])
                    offset += len(rows)
                    cpu_rows.append(rows)
            meta["mined_cpu_rows"] = np.concatenate(cpu_rows) if cpu_rows else np.empty(0, np.int64)
            meta["mined_gpu_rows"] = gpu_rows_by_bank

        if self._cpu_noise or self._cpu_clips:
            kind = np.minimum(np.searchsorted(self.noise_cum, rng.random(self.B)), 3).astype(np.int64)
            meta["kind"] = kind
            nb_rows = np.nonzero(kind == 1)[0]
            bab_rows = np.nonzero(kind == 2)[0]
            syn_rows = np.nonzero(kind == 3)[0]
            meta["nb_rows"] = nb_rows
            meta["bab_rows"] = bab_rows
            meta["syn_rows"] = syn_rows
            if self._cpu_noise and len(nb_rows) > 0:
                ci, starts = self.noise_bank.sample_crop_params_cpu(len(nb_rows), self.L, rng)
                self.noise_bank.gather_cpu_int16(ci, starts, self.L, slot["nb_i16"].numpy()[: len(nb_rows)])
            if self._cpu_clips and len(bab_rows) > 0:
                bab_np = slot["bab_f32"].numpy()[: len(bab_rows)]
                bab_np.fill(0.0)
                for m_i in range(len(bab_rows)):
                    for _ in range(int(rng.integers(1, 4))):
                        ci = int(self.neg_idx[int(rng.integers(len(self.neg_idx)))])
                        x = self.clips.get(ci)
                        st = int(rng.integers(-len(x) // 2, self.L - len(x) // 2 + 1))
                        a, b = max(0, st), min(self.L, st + len(x))
                        if b > a:
                            bab_np[m_i, a:b] += x[a - st : b - st] * float(10.0 ** (rng.uniform(-6.0, 0.0) / 20.0))
            elif not self._cpu_clips and len(bab_rows) > 0:
                n_talk = rng.integers(1, 4, size=len(bab_rows))
                meta["bab_r2"] = np.nonzero(n_talk >= 2)[0]
                meta["bab_r3"] = np.nonzero(n_talk >= 3)[0]

        if self._cpu_rir:
            apply_rev = rng.random(self.B) < c.p_reverb
            rev_rows = np.nonzero(apply_rev)[0]
            use_real = rng.random(len(rev_rows)) < 0.8
            real_rows = rev_rows[use_real]
            synth_rows = rev_rows[~use_real]
            meta["rir_real_rows"] = real_rows
            meta["rir_synth_rows"] = synth_rows
            if len(real_rows) > 0:
                ri = rng.integers(0, self.rir_bank.n_clips, size=len(real_rows))
                scales = self.rir_bank.gather_rir_cpu_int16(ri, slot["rir_i16"].numpy()[: len(real_rows)])
                slot["rir_scale"].numpy()[: len(real_rows)] = scales

        return meta

    def _prefetch_loop(self):
        while not self._stop_ev.is_set():
            try:
                item = self._free_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            slot_idx, ev = item
            if ev is not None:
                ev.synchronize()
            meta = self._fill_cpu_slot(self._slots[slot_idx], self._prefetch_rng)
            while not self._stop_ev.is_set():
                try:
                    self._ready_q.put((slot_idx, meta), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def close(self):
        if self._stop_ev is not None:
            self._stop_ev.set()
            if self._free_q is not None:
                try:
                    self._free_q.put_nowait(None)
                except queue.Full:
                    pass
            if self._ready_q is not None:
                while not self._ready_q.empty():
                    try:
                        self._ready_q.get_nowait()
                    except queue.Empty:
                        break
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _ship_indices(self, *arrays: np.ndarray) -> tuple[torch.Tensor, ...]:
        """Copy several tiny int64 numpy index arrays to GPU in one pinned non-blocking transfer."""
        idx = self._idx_pin_cursor
        self._idx_pin_cursor = (idx + 1) % len(self._idx_pins)
        prev_ev = self._idx_events[idx]
        if prev_ev is not None:
            prev_ev.synchronize()
        pin = self._idx_pins[idx]
        pin_np = pin.numpy()
        cuts = []
        pos = 0
        for a in arrays:
            n = len(a)
            if n > 0:
                pin_np[pos : pos + n] = a
            cuts.append((pos, pos + n))
            pos += n
        if pos == 0:
            empty = torch.empty(0, dtype=torch.long, device=self.device)
            return tuple(empty for _ in arrays)
        gpu = pin[:pos].to(self.device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self._idx_events[idx] = ev
        return tuple(gpu[s:e] for s, e in cuts)

    # ---- Pure-GPU samplers ---------------------------------------------------------------
    def _sample_positive_gpu(self, M: int, gen: torch.Generator):
        c, dev = self.cfg, self.device
        j = torch.randint(0, len(self.pos_idx_gpu), (M,), generator=gen, device=dev)
        ci = self.pos_idx_gpu[j]
        on = self.pos_on_gpu[j]
        off = self.pos_off_gpu[j]
        hi = self.L - int(c.pos_after * SR) - OUT_HOP
        lo = torch.clamp(off - on + int(0.1 * SR), min=int(0.8 * SR), max=hi)
        span = hi - lo + 1
        end_pos = lo + torch.minimum(
            (torch.rand(M, generator=gen, device=dev, dtype=torch.float64) * span).floor().long(),
            span - 1,
        )
        shift = end_pos - off
        neg_end = (torch.ceil(((on + shift).double() + c.neg_until * SR) / OUT_HOP).long() - 1).clamp(min=0)
        a = (torch.ceil(((off + shift).double() - c.pos_before * SR) / OUT_HOP).long() - 1).clamp(min=0)
        b = torch.ceil(((off + shift).double() + c.pos_after * SR) / OUT_HOP).long().clamp(max=self.T)
        tgt = torch.full((M, self.T), -1, dtype=torch.int8, device=dev)
        tgt = torch.where(self._f_grid < neg_end[:, None], 0, tgt)
        tgt = torch.where((self._f_grid >= a[:, None]) & (self._f_grid < b[:, None]), 1, tgt)
        wav = self.clips_bank.gather_gpu(ci, shift, self.L, self._t_grid32)
        return wav, tgt

    def _sample_negative_gpu(self, M: int, gen: torch.Generator):
        dev = self.device
        u = torch.rand(M, generator=gen, device=dev, dtype=torch.float64)
        idx_in_neg = torch.searchsorted(self.neg_cum_gpu, u).clamp(max=len(self.neg_idx_gpu) - 1)
        ci = self.neg_idx_gpu[idx_in_neg]
        clen = self.clips_bank.lengths_gpu[ci]
        span = (self.L - clen).abs() + 1
        r = torch.minimum(
            (torch.rand(M, generator=gen, device=dev, dtype=torch.float64) * span).floor().long(),
            span - 1,
        )
        starts = torch.where(clen <= self.L, r, -r)
        return self.clips_bank.gather_gpu(ci, starts, self.L, self._t_grid32)

    def _sample_background_gpu(self, M: int, gen: torch.Generator):
        dev = self.device
        if len(self.bg_banks) == 1:
            ci, starts = self.bg_banks[0].sample_crop_params_gpu(M, self.L, gen)
            return self.bg_banks[0].gather_gpu(ci, starts, self.L, self._t_grid32, contiguous_crop=True)
        u = torch.rand(M, generator=gen, device=dev, dtype=torch.float64) * self.bg_cum_gpu[-1]
        ks = torch.searchsorted(self.bg_cum_gpu, u, right=True).clamp(max=len(self.bg_banks) - 1)
        out = torch.empty((M, self.L), dtype=torch.float32, device=dev)
        for bi, bank in enumerate(self.bg_banks):
            rows = (ks == bi).nonzero(as_tuple=True)[0]
            if rows.numel() > 0:
                ci, starts = bank.sample_crop_params_gpu(rows.numel(), self.L, gen)
                out[rows] = bank.gather_gpu(ci, starts, self.L, self._t_grid32, contiguous_crop=True)
        return out

    def _sample_mined_gpu(self, M: int, gen: torch.Generator):
        dev = self.device
        if len(self.mined_banks) == 1:
            bank = self.mined_banks[0]
            ci = torch.randint(0, bank.n_clips, (M,), generator=gen, device=dev)
            starts = self.L - bank.lengths_gpu[ci]
            return bank.gather_gpu(ci, starts, self.L, self._t_grid32)
        ks = torch.randint(0, len(self.mined_banks), (M,), generator=gen, device=dev)
        out = torch.empty((M, self.L), dtype=torch.float32, device=dev)
        for bi, bank in enumerate(self.mined_banks):
            rows = (ks == bi).nonzero(as_tuple=True)[0]
            if rows.numel() > 0:
                ci = torch.randint(0, bank.n_clips, (rows.numel(),), generator=gen, device=dev)
                starts = self.L - bank.lengths_gpu[ci]
                out[rows] = bank.gather_gpu(ci, starts, self.L, self._t_grid32)
        return out

    def _sample_babble_gpu(self, M_bab: int, r2: torch.Tensor, r3: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        dev = self.device
        n_neg = len(self.neg_idx_gpu)

        def draw_talkers(count: int):
            ci = self.neg_idx_gpu[torch.randint(0, n_neg, (count,), generator=gen, device=dev)]
            clen = self.clips_bank.lengths_gpu[ci]
            lo = torch.div(-clen, 2, rounding_mode="floor")
            hi = self.L - torch.div(clen, 2, rounding_mode="floor")
            span = hi - lo + 1
            starts = lo + torch.minimum(
                (torch.rand(count, generator=gen, device=dev, dtype=torch.float64) * span).floor().long(),
                span - 1,
            )
            gains = 10.0 ** ((-6.0 * torch.rand(count, generator=gen, device=dev)) / 20.0)
            return self.clips_bank.gather_gpu(ci, starts, self.L, self._t_grid32).mul_(gains[:, None])

        # Non-atomic, zero-sync 3-tier accumulation (1..3 talkers per row)
        bab = draw_talkers(M_bab)
        if r2.numel() > 0:
            bab[r2] += draw_talkers(r2.numel())
        if r3.numel() > 0:
            bab[r3] += draw_talkers(r3.numel())
        return bab

    def _synth_rir_gpu(self, K: int, gen: torch.Generator) -> torch.Tensor:
        dev = self.device
        rt60 = 0.15 + 0.75 * torch.rand(K, generator=gen, device=dev)
        n_len = (rt60 * SR).long().clamp(max=RIR_LEN)
        mask = (self._t_rir32 > 0) & (self._t_rir32 < n_len[:, None])
        decay = torch.exp((-6.9 / SR) * self._t_rir_f32 / rt60[:, None])
        tail = torch.randn((K, RIR_LEN), generator=gen, device=dev) * decay * mask
        drr = -2.0 + 14.0 * torch.rand(K, generator=gen, device=dev)
        scale = torch.sqrt((10.0 ** (-drr / 10.0)) / (tail.pow(2).sum(1) + 1e-12))
        h = tail.mul_(scale[:, None])
        h[:, 0] = 1.0
        return h

    def next_batch(self, gen: torch.Generator) -> dict[str, torch.Tensor]:
        dev, B, L, T = self.device, self.B, self.L, self.T

        slot_idx, slot, meta = None, None, None
        if self._any_cpu:
            if self._ready_q is not None:
                slot_idx, meta = self._ready_q.get()
                slot = self._slots[slot_idx]
            else:
                slot_idx = 0
                slot = self._slots[0]
                meta = self._fill_cpu_slot(slot, self._prefetch_rng)

        speech = torch.empty((B, L), dtype=torch.float32, device=dev)
        target = torch.zeros((B, T), dtype=torch.int8, device=dev)

        k = 0
        for src, n in self.counts.items():
            if n == 0:
                continue
            if src == "pos":
                if self._cpu_clips:
                    speech[k : k + n] = slot["pos_i16"].to(dev, non_blocking=True).float().mul_(1.0 / 32768.0)
                    target[k : k + n] = slot["pos_tgt"].to(dev, non_blocking=True)
                else:
                    speech[k : k + n], target[k : k + n] = self._sample_positive_gpu(n, gen)
            elif src == "neg":
                if self._cpu_clips:
                    speech[k : k + n] = slot["neg_i16"].to(dev, non_blocking=True).float().mul_(1.0 / 32768.0)
                else:
                    speech[k : k + n] = self._sample_negative_gpu(n, gen)
            elif src == "background":
                if self._cpu_bg:
                    cpu_rows = meta["bg_cpu_rows"]
                    if len(cpu_rows) == n:
                        speech[k : k + n] = slot["bg_i16"].to(dev, non_blocking=True).float().mul_(1.0 / 32768.0)
                    else:
                        if len(cpu_rows) > 0:
                            r_t = torch.as_tensor(cpu_rows, dtype=torch.long, device=dev) + k
                            speech[r_t] = (
                                slot["bg_i16"][: len(cpu_rows)].to(dev, non_blocking=True).float().mul_(1.0 / 32768.0)
                            )
                        for bi, rows in meta["bg_gpu_rows"].items():
                            r_t = torch.as_tensor(rows, dtype=torch.long, device=dev) + k
                            ci, starts = self.bg_banks[bi].sample_crop_params_gpu(len(rows), L, gen)
                            speech[r_t] = self.bg_banks[bi].gather_gpu(ci, starts, L, self._t_grid32)
                else:
                    speech[k : k + n] = self._sample_background_gpu(n, gen)
            elif src == "mined":
                if self._cpu_mined:
                    cpu_rows = meta["mined_cpu_rows"]
                    if len(cpu_rows) == n:
                        speech[k : k + n] = slot["mined_i16"].to(dev, non_blocking=True).float().mul_(1.0 / 32768.0)
                    else:
                        if len(cpu_rows) > 0:
                            r_t = torch.as_tensor(cpu_rows, dtype=torch.long, device=dev) + k
                            speech[r_t] = (
                                slot["mined_i16"][: len(cpu_rows)].to(dev, non_blocking=True).float().mul_(1.0 / 32768.0)
                            )
                        for bi, rows in meta["mined_gpu_rows"].items():
                            r_t = torch.as_tensor(rows, dtype=torch.long, device=dev) + k
                            bank = self.mined_banks[bi]
                            ci = torch.randint(0, bank.n_clips, (len(rows),), generator=gen, device=dev)
                            speech[r_t] = bank.gather_gpu(ci, L - bank.lengths_gpu[ci], L, self._t_grid32)
                else:
                    speech[k : k + n] = self._sample_mined_gpu(n, gen)
            k += n

        # Noise (kind: 0 clean, 1 noise bank, 2 babble, 3 synthetic generated in augment.py)
        # Tiny B-element routing indices are rolled on CPU to eliminate GPU->CPU nonzero() syncs.
        rng = self._main_rng
        noise = torch.zeros((B, L), dtype=torch.float32, device=dev)
        if self._cpu_noise or self._cpu_clips:
            kind_np = meta["kind"]
            nb_rows_np = meta["nb_rows"]
            bab_rows_np = meta["bab_rows"]
            syn_rows_np = meta["syn_rows"]
            bab_r2_np = meta.get("bab_r2", np.empty(0, np.int64))
            bab_r3_np = meta.get("bab_r3", np.empty(0, np.int64))
        else:
            kind_np = np.minimum(np.searchsorted(self.noise_cum, rng.random(B)), 3).astype(np.int64)
            nb_rows_np = np.nonzero(kind_np == 1)[0]
            bab_rows_np = np.nonzero(kind_np == 2)[0]
            syn_rows_np = np.nonzero(kind_np == 3)[0]
            if len(bab_rows_np) > 0:
                n_talk = rng.integers(1, 4, size=len(bab_rows_np))
                bab_r2_np = np.nonzero(n_talk >= 2)[0]
                bab_r3_np = np.nonzero(n_talk >= 3)[0]
            else:
                bab_r2_np = bab_r3_np = np.empty(0, np.int64)

        # Plan RIR & bandlimit routing on CPU, then ship all tiny index arrays in ONE pinned async H2D copy.
        empty_i64 = np.empty(0, np.int64)
        if self._cpu_rir:
            real_np = meta["rir_real_rows"]
            synth_np = meta["rir_synth_rows"]
            rev_rows_np = np.concatenate([real_np, synth_np])
            real_pos_np = empty_i64
            synth_pos_np = empty_i64
        else:
            rev_rows_np = np.nonzero(rng.random(B) < self.cfg.p_reverb)[0]
            if self.rir_bank is not None and len(rev_rows_np) > 0:
                use_real = rng.random(len(rev_rows_np)) < 0.8
                real_pos_np = np.nonzero(use_real)[0]
                synth_pos_np = np.nonzero(~use_real)[0]
            else:
                real_pos_np = empty_i64
                synth_pos_np = empty_i64

        bl_rows_np = np.nonzero(rng.random(B) < self.cfg.p_bandlimit)[0] if self.cfg.p_bandlimit > 0 else empty_i64

        kind, nb_idx, bab_idx, syn_idx, bab_r2, bab_r3, rir_idx, real_pos, synth_pos, bandlimit_idx = self._ship_indices(
            kind_np, nb_rows_np, bab_rows_np, syn_rows_np, bab_r2_np, bab_r3_np, rev_rows_np, real_pos_np, synth_pos_np, bl_rows_np
        )

        if self.noise_bank is not None and len(nb_rows_np) > 0:
            if self._cpu_noise:
                nb = torch.mul(slot["nb_i16"][: len(nb_rows_np)].to(dev, non_blocking=True), 1.0 / 32768.0)
            else:
                ci, starts = self.noise_bank.sample_crop_params_gpu(len(nb_rows_np), L, gen)
                nb = self.noise_bank.gather_gpu(ci, starts, L, self._t_grid32, contiguous_crop=True)
            noise[nb_idx] = nb

        if len(bab_rows_np) > 0:
            if self._cpu_clips:
                noise[bab_idx] = slot["bab_f32"][: len(bab_rows_np)].to(dev, non_blocking=True)
            else:
                noise[bab_idx] = self._sample_babble_gpu(len(bab_rows_np), bab_r2, bab_r3, gen)

        lo_snr = torch.where(kind == 2, self.cfg.babble_snr[0], self.cfg.snr[0])
        hi_snr = torch.where(kind == 2, self.cfg.babble_snr[1], self.cfg.snr[1])
        snr = lo_snr + (hi_snr - lo_snr) * torch.rand(B, generator=gen, device=dev)

        # RIR (only generated/gathered for the ~p_reverb rows that actually apply reverb)
        if self._cpu_rir:
            n_real, n_synth = len(real_np), len(synth_np)
            rir = torch.empty((n_real + n_synth, RIR_LEN), dtype=torch.float32, device=dev)
            if n_real > 0:
                h_real = torch.mul(slot["rir_i16"][:n_real].to(dev, non_blocking=True), 1.0 / 32768.0)
                sc = slot["rir_scale"][:n_real].to(dev, non_blocking=True)
                rir[:n_real] = h_real.mul_(sc[:, None])
            if n_synth > 0:
                rir[n_real:] = self._synth_rir_gpu(n_synth, gen)
        else:
            K = len(rev_rows_np)
            if K == 0:
                rir = torch.empty((0, RIR_LEN), dtype=torch.float32, device=dev)
            elif self.rir_bank is None:
                rir = self._synth_rir_gpu(K, gen)
            else:
                rir = torch.empty((K, RIR_LEN), dtype=torch.float32, device=dev)
                if len(real_pos_np) > 0:
                    ri = torch.randint(0, self.rir_bank.n_clips, (len(real_pos_np),), generator=gen, device=dev)
                    rir[real_pos] = self.rir_bank.gather_rir_gpu(ri, self._t_rir32)
                if len(synth_pos_np) > 0:
                    rir[synth_pos] = self._synth_rir_gpu(len(synth_pos_np), gen)

        if self._free_q is not None:
            ev = torch.cuda.Event()
            ev.record()
            self._free_q.put((slot_idx, ev))

        return {
            "speech": speech,
            "noise": noise,
            "noise_kind": kind,
            "snr": snr,
            "rir": rir,
            "rir_idx": rir_idx,
            "syn_idx": syn_idx,
            "nb_idx": nb_idx,
            "bandlimit_idx": bandlimit_idx,
            "target": target,
        }
