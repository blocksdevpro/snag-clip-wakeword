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
