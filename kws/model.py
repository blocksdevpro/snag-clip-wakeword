"""Streaming wake-word network: log-mel frontend + causal dilated TCN.

Every layer only looks at the past, so the network runs on a live stream one chunk at a
time while carrying a few small cache tensors, and it produces the same scores (to float
precision) as running it over the whole recording at once. One score every 20 ms.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
WIN = 400              # 25 ms analysis window
HOP = 160              # 10 ms feature hop
NFFT = 512
AUDIO_CTX = WIN - HOP  # samples carried between chunks
OUT_HOP = 2 * HOP      # the stem halves the frame rate -> one score per 320 samples (20 ms)
FRAME_SEC = OUT_HOP / SR
CHUNK = 1280           # default streaming chunk: 80 ms -> 4 scores. Any multiple of 320 works.


def mel_filterbank(n_mels, n_fft=NFFT, sr=SR, fmin=20.0, fmax=7600.0):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    hz = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
    return fb


class LogMel(nn.Module):
    """Log-mel spectrogram as a strided conv with a fixed windowed-DFT kernel (exports cleanly to ONNX)."""

    def __init__(self, n_mels=40):
        super().__init__()
        n = np.arange(WIN)
        window = 0.5 - 0.5 * np.cos(2 * np.pi * n / WIN)
        ang = 2 * np.pi * np.arange(NFFT // 2 + 1)[:, None] * n[None, :] / NFFT
        basis = np.concatenate([np.cos(ang) * window, -np.sin(ang) * window])[:, None, :]
        fb = mel_filterbank(n_mels)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32), persistent=False)
        self.register_buffer("fb", torch.tensor(fb), persistent=False)
        self.register_buffer("window", torch.tensor(window, dtype=torch.float32), persistent=False)
        self.register_buffer("fb_t", torch.tensor(fb.T.copy()), persistent=False)
        self.nbins = NFFT // 2 + 1

    def forward(self, wav):  # (B, S) -> (B, n_mels, (S - WIN) // HOP + 1)
        spec = F.conv1d(wav.unsqueeze(1), self.basis, stride=HOP)
        power = spec[:, : self.nbins] ** 2 + spec[:, self.nbins :] ** 2
        return torch.log(torch.matmul(self.fb, power) + 1e-6)

    def forward_fast(self, wav):
        """rfft path equivalent to forward(), faster on CUDA for offline batches."""
        frames = wav.unfold(1, WIN, HOP) * self.window
        spec = torch.fft.rfft(frames, n=NFFT)
        power = spec.real.square() + spec.imag.square()
        return torch.matmul(power, self.fb_t).add_(1e-6).log_().transpose(1, 2)


class CausalConv(nn.Module):
    """Conv1d over the past only. Offline it left-pads with zeros; streaming it prepends the cache."""

    def __init__(self, cin, cout, k, stride=1, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, dilation=dilation, groups=groups, bias=bias)
        self.ctx = (k - 1) * dilation - (stride - 1)
        self.cin = cin

    def forward(self, x, cache=None):
        x = F.pad(x, (self.ctx, 0)) if cache is None else torch.cat([cache, x], dim=2)
        return self.conv(x), x[:, :, x.shape[2] - self.ctx :]


class Block(nn.Module):
    """Depthwise causal dilated conv -> pointwise expand -> pointwise project, with a residual."""

    def __init__(self, ch, k, dilation, expand, dropout):
        super().__init__()
        self.dw = CausalConv(ch, ch, k, dilation=dilation, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm1d(ch)
        self.pw1 = nn.Conv1d(ch, ch * expand, 1)
        self.pw2 = nn.Conv1d(ch * expand, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        offline = cache is None
        y, cache = self.dw(x, cache)
        y = F.silu(self.bn1(y))
        if offline and x.is_cuda and not torch.onnx.is_in_onnx_export():
            yt = y.transpose(1, 2)
            yt = self.drop(F.silu(F.linear(yt, self.pw1.weight.squeeze(-1), self.pw1.bias)))
            y = F.linear(yt, self.pw2.weight.squeeze(-1)).transpose(1, 2)
        else:
            y = self.pw2(self.drop(F.silu(self.pw1(y))))
        return x + self.bn2(y), cache


class WakeNet(nn.Module):
    def __init__(self, n_mels=40, width=160, expand=2, kernel=3, dilations=(1, 2, 4, 8, 16, 1, 2, 4), dropout=0.1):
        super().__init__()
        self.frontend = LogMel(n_mels)
        self.norm = nn.BatchNorm1d(n_mels)  # becomes a fixed per-band affine at inference
        self.stem = CausalConv(n_mels, width, 4, stride=2)
        self.stem_bn = nn.BatchNorm1d(width)
        self.blocks = nn.ModuleList(Block(width, kernel, d, expand, dropout) for d in dilations)
        self.head = nn.Conv1d(width, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)  # wake word is rare: start out quiet

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.n_mels, cfg.width, cfg.expand, cfg.kernel, tuple(cfg.dilations), cfg.dropout)

    def featurize(self, wav):
        """Offline features for a whole clip, padded exactly like a stream that started in silence."""
        with torch.autocast(device_type=wav.device.type, enabled=False):
            padded = F.pad(wav.float(), (AUDIO_CTX, 0))
            if wav.is_cuda and not torch.onnx.is_in_onnx_export():
                return self.frontend.forward_fast(padded)
            return self.frontend(padded)

    def forward(self, feats, caches=None):
        """(B, n_mels, T) log-mel -> (B, T // 2) logits, plus updated caches."""
        caches = caches if caches is not None else [None] * (len(self.blocks) + 1)
        x, c = self.stem(self.norm(feats), caches[0])
        new = [c]
        x = F.silu(self.stem_bn(x))
        for blk, cache in zip(self.blocks, caches[1:]):
            x, c = blk(x, cache)
            new.append(c)
        return self.head(x).squeeze(1), new

    def init_state(self, batch=1, device="cpu"):
        audio = torch.zeros(batch, AUDIO_CTX, device=device)
        caches = [torch.zeros(batch, self.stem.cin, self.stem.ctx, device=device)]
        caches += [torch.zeros(batch, b.dw.cin, b.dw.ctx, device=device) for b in self.blocks]
        return audio, caches

    def stream_step(self, audio, audio_cache, caches):
        """audio: (B, k*320) new samples. Returns probabilities (B, k) and the next state."""
        wav = torch.cat([audio_cache, audio], dim=1)
        logits, caches = self.forward(self.frontend(wav), caches)
        return torch.sigmoid(logits), wav[:, wav.shape[1] - AUDIO_CTX :], caches


class OnnxStream(nn.Module):
    """Flat-argument wrapper so the streaming step exports to ONNX."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio, audio_cache, *caches):
        prob, audio_cache, caches = self.model.stream_step(audio, audio_cache, list(caches))
        return (prob, audio_cache, *caches)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path, device="cpu", raw=False):
    from .config import Config

    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["cfg"])
    model = WakeNet.from_config(cfg)
    model.load_state_dict(ck["raw" if raw else "model"])
    return model.to(device).eval(), cfg, ck
