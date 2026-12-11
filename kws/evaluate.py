"""Measurement: clip-level recall / confusers on the dataset, and exact streaming scores over long audio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .audio import SR, Bank
from .data import decision_frame, load_meta
from .detector import triggers
from .model import OUT_HOP

EVAL_LEVEL_DB = -28.0  # typical active speech level from a desk / headset mic


def np_active_power(x, frame=320, floor_db=30.0):
    e = x[: len(x) // frame * frame].reshape(-1, frame)
    e = (e**2).mean(1)
    if e.size == 0:
        return 1e-8
    m = e > e.max() * 10 ** (-floor_db / 10)
    return max(float(e[m].mean()) if m.any() else 0.0, 1e-8)


def pink_noise(n, rng):
    W = np.fft.rfft(rng.standard_normal(n))
    W /= np.sqrt(np.maximum(np.arange(len(W)), 1))
    y = np.fft.irfft(W, n)
    return (y / (np.sqrt(np.mean(y**2)) + 1e-8)).astype(np.float32)


class ClipEval:
    """Every clip of a split, scored one by one: positives must fire inside their window,
    negatives must not fire anywhere. Noisy conditions use fixed per-clip noise, so runs are comparable."""

    TAIL = int(0.5 * SR)  # silence appended so late firings are caught

    def __init__(self, data, split="val", noise=None, max_pos=None, max_neg=None, seed=0):
        self.clips = Bank(data)
        meta = load_meta(data)
        m = meta[meta["split"] == split]
        pos, neg = m[m["label"] == 1], m[m["label"] == 0]
        if max_pos and len(pos) > max_pos:
            pos = pos.sample(max_pos, random_state=seed)
        if max_neg and len(neg) > max_neg:
            neg = neg.sample(max_neg, random_state=seed)
        self.items = pd.concat([pos, neg]).sort_values("n_samp")
        self.noise = Bank(noise) if noise else None
        self.seed = seed
        self.n_pos, self.n_neg = len(pos), len(neg)
        self.neg_hours = float(neg["n_samp"].sum()) / SR / 3600

    def __len__(self):
        return len(self.items)

    def _wave(self, row, snr):
        x = np.concatenate([self.clips.get(int(row.Index)), np.zeros(self.TAIL, np.float32)])
        rng = np.random.default_rng(self.seed * 1_000_003 + int(row.Index))
        p = np_active_power(x)
        if snr is not None:
            n = self.noise.random_crop(len(x), rng) if self.noise is not None else pink_noise(len(x), rng)
            n_p = float(np.mean(n**2))
            if n_p < 1e-10:
                n, n_p = pink_noise(len(x), rng), 1.0
            x = x + n * np.sqrt(p / n_p / 10 ** (snr / 10))
            p = np_active_power(x)
        x = x * np.sqrt(10 ** (EVAL_LEVEL_DB / 10) / p)
        x = x + rng.standard_normal(len(x)).astype(np.float32) * 10 ** (-80 / 20)
        return np.clip(x, -1, 1).astype(np.float32)

    @torch.no_grad()
    def score(self, model, device, snr=None, batch=64, desc=None):
        """Max probability per clip (inside the positive window for positives, anywhere for negatives)."""
        model.eval()
        rows = list(self.items.itertuples())
        out = np.zeros(len(rows), np.float32)
        for s in tqdm(range(0, len(rows), batch), desc=desc, unit="batch", disable=desc is None):
            chunk = rows[s : s + batch]
            waves = [self._wave(r, snr) for r in chunk]
            n = -(-max(len(w) for w in waves) // OUT_HOP) * OUT_HOP
            x = np.zeros((len(waves), n), np.float32)
            for k, w in enumerate(waves):
                x[k, : len(w)] = w
            logits, _ = model(model.featurize(torch.from_numpy(x).to(device)))
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            for k, r in enumerate(chunk):
                valid = min(probs.shape[1], len(waves[k]) // OUT_HOP)
                if r.label == 1:
                    a = max(0, decision_frame(r.on_samp))
                    b = min(valid, decision_frame(r.off_samp + 0.6 * SR) + 1)
                    out[s + k] = probs[k, a:b].max() if b > a else 0.0
                else:
                    out[s + k] = probs[k, :valid].max()
        return out

    def summarize(self, scores: dict, fa_per_hour=1.0):
        """Per condition: threshold allowing `fa_per_hour` false clips per hour of negatives, and recall there."""
        lab = self.items["label"].to_numpy()
        res = {}
        for cond, s in scores.items():
            ps, ns = s[lab == 1], s[lab == 0]
            srt = np.sort(ns)[::-1]
            k = int(np.floor(fa_per_hour * self.neg_hours))
            thr = float(srt[k]) if k < len(srt) else 0.0
            res[cond] = {
                "thr_at_target": thr,
                "recall_at_target": float((ps > thr).mean()) if len(ps) else float("nan"),
                "recall@0.5": float((ps >= 0.5).mean()) if len(ps) else float("nan"),
                "neg_fire@0.5": float((ns >= 0.5).mean()) if len(ns) else float("nan"),
            }
        res["score"] = float(np.nanmean([v["recall_at_target"] for v in res.values()]))
        return res

    def confusers(self, scores: np.ndarray, threshold: float, top=15):
        """Which negative phrases fire most at `threshold`."""
        neg = self.items[self.items["label"] == 0].copy()
        neg["score"] = scores[self.items["label"].to_numpy() == 0]
        phrase = neg["phrase"].fillna("").astype(str) if "phrase" in neg else pd.Series("", index=neg.index)
        category = neg["category"].astype(str) if "category" in neg else pd.Series("negative", index=neg.index)
        neg["key"] = phrase.where(phrase.str.len() > 0, "<" + category + ">")
        neg["fired"] = neg["score"] >= threshold
        agg = {"fired": ("fired", "sum"), "total": ("fired", "size"), "max_score": ("score", "max")}
        if "adversarial_distance" in neg:
            agg["distance"] = ("adversarial_distance", "first")
        g = neg.groupby("key").agg(**agg)
        g["rate"] = g["fired"] / g["total"]
        return g.sort_values(["fired", "max_score"], ascending=False).head(top)


@torch.no_grad()
def score_stream(model, audio_int16, device, rows=16, seg_sec=300, chunk_sec=30, desc=None):
    """Exact streaming probabilities (one per 20 ms) for long int16 audio, e.g. a whole bank's memmap.
    The audio is cut into `seg_sec` segments that run as parallel streams; each segment starts from
    silence state, which only matters for the first ~1.5 s of each 5 minutes."""
    model.eval()
    chunk = int(chunk_sec * SR) // OUT_HOP * OUT_HOP
    seg = max(1, int(seg_sec * SR) // chunk) * chunk
    N = len(audio_int16) // OUT_HOP * OUT_HOP
    probs = np.zeros(N // OUT_HOP, np.float32)
    bar = tqdm(total=N, desc=desc, disable=desc is None, bar_format="{l_bar}{bar}| [{elapsed}<{remaining}]")
    for g in range(0, N, rows * seg):
        spans = [(s, min(s + seg, N)) for s in range(g, min(g + rows * seg, N), seg)]
        width = -(-max(e - s for s, e in spans) // chunk) * chunk
        x = np.zeros((len(spans), width), np.float32)
        for r, (s, e) in enumerate(spans):
            x[r, : e - s] = audio_int16[s:e].astype(np.float32) / 32768.0
        xt = torch.from_numpy(x).to(device)
        ac, caches = model.init_state(len(spans), device)
        outs = []
        for c in range(0, width, chunk):
            p, ac, caches = model.stream_step(xt[:, c : c + chunk], ac, caches)
            outs.append(p)
            bar.update(sum(max(0, min(chunk, e - s - c)) for s, e in spans))
        P = torch.cat(outs, 1).cpu().numpy()
        for r, (s, e) in enumerate(spans):
            probs[s // OUT_HOP : s // OUT_HOP + (e - s) // OUT_HOP] = P[r, : (e - s) // OUT_HOP]
    bar.close()
    return probs


def fa_per_hour(probs, thresholds, refractory_sec=1.0):
    hours = len(probs) * OUT_HOP / SR / 3600
    ref = int(round(refractory_sec * SR / OUT_HOP))
    return np.array([len(triggers(probs, t, ref)) for t in thresholds]) / max(hours, 1e-9)
