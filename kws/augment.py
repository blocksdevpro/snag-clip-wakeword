"""GPU-side augmentation: reverb, noise at a target SNR, band-limiting, level, dither, SpecAugment."""
from __future__ import annotations

import torch

from .audio import SR


def fft_conv(x, h):
    n = x.shape[-1] + h.shape[-1] - 1
    nfft = 1 << (n - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x, nfft) * torch.fft.rfft(h, nfft), nfft)
    return y[..., : x.shape[-1]]


def active_power(x, frame=320, floor_db=30.0):
    """Mean power over 20 ms frames within `floor_db` of the loudest one (≈ active speech level)."""
    B, L = x.shape
    e = x[:, : L // frame * frame].reshape(B, -1, frame).pow(2).mean(-1)
    mask = e > e.amax(1, keepdim=True) * 10 ** (-floor_db / 10)
    return ((e * mask).sum(1) / mask.sum(1).clamp(min=1)).clamp(min=1e-8)


def uniform(lo, hi, n, gen, device):
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)


def colored_noise(B, L, gen, device):
    """White, pink or brown noise, unit RMS."""
    W = torch.fft.rfft(torch.randn(B, L, generator=gen, device=device))
    f = torch.arange(W.shape[1], device=device).clamp(min=1).float()
    beta = torch.randint(0, 3, (B, 1), generator=gen, device=device).float()
    n = torch.fft.irfft(W / f.pow(beta / 2), n=L)
    return n / n.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-8)


@torch.no_grad()
def augment(b, cfg, gen):
    x, noise, kind = b["speech"], b["noise"], b["noise_kind"]
    B, L = x.shape
    dev = x.device

    x = fft_conv(x, b["rir"])

    noise = torch.where((kind == 3)[:, None], colored_noise(B, L, gen, dev), noise)
    gain = torch.sqrt(active_power(x) / (noise.pow(2).mean(1) + 1e-10) / 10 ** (b["snr"] / 10))
    x = x + (gain * (kind > 0))[:, None] * noise

    if cfg.p_bandlimit > 0:  # cheap mics, Bluetooth, VoIP codecs
        m = torch.rand(B, generator=gen, device=dev) < cfg.p_bandlimit
        if m.any():
            X = torch.fft.rfft(x[m])
            f = torch.fft.rfftfreq(L, 1 / SR, device=dev)
            cut = uniform(3000.0, 7000.0, int(m.sum()), gen, dev)
            x[m] = torch.fft.irfft(X * (f[None] < cut[:, None]), L)

    level = uniform(cfg.level_db[0], cfg.level_db[1], B, gen, dev)
    x = x * (10 ** (level / 20) / active_power(x).sqrt())[:, None]
    dither = 10 ** (uniform(-90.0, -65.0, B, gen, dev) / 20)
    x = x + torch.randn(B, L, generator=gen, device=dev) * dither[:, None]
    return x.clamp(-1.0, 1.0)


@torch.no_grad()
def spec_augment(f, cfg, gen):
    B, M, T = f.shape
    dev = f.device
    mask = torch.zeros(B, M, T, dtype=torch.bool, device=dev)
    for size, n, axis in ((cfg.specaug_freq, M, 1), (cfg.specaug_time, T, 2)):
        r = torch.arange(n, device=dev)[None]
        for _ in range(2):
            w = torch.randint(0, size + 1, (B,), generator=gen, device=dev)
            s = (torch.rand(B, generator=gen, device=dev) * (n - w)).long()
            band = (r >= s[:, None]) & (r < (s + w)[:, None])
            mask |= band[:, :, None] if axis == 1 else band[:, None, :]
    apply = torch.rand(B, 1, 1, generator=gen, device=dev) < cfg.p_specaug
    return torch.where(mask & apply, f.mean(dim=(1, 2), keepdim=True), f)
