"""GPU-side augmentation: reverb, noise at a target SNR, band-limiting, level, dither, SpecAugment."""
from __future__ import annotations

import torch

from .audio import SR

_FREQ_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _rfftfreq(L: int, device: torch.device) -> torch.Tensor:
    key = (L, device)
    f = _FREQ_CACHE.get(key)
    if f is None:
        f = torch.fft.rfftfreq(L, 1.0 / SR, device=device)
        _FREQ_CACHE[key] = f
    return f


def fft_conv(x, h, bucket: int = 16):
    K = x.shape[0]
    n = x.shape[-1] + h.shape[-1] - 1
    nfft = 1 << (n - 1).bit_length()
    if bucket > 1 and x.is_cuda and K > 0:
        Kb = ((K + bucket - 1) // bucket) * bucket
        if Kb > K:
            xp = torch.zeros((Kb, x.shape[-1]), dtype=x.dtype, device=x.device)
            hp = torch.zeros((Kb, h.shape[-1]), dtype=h.dtype, device=h.device)
            xp[:K] = x
            hp[:K] = h
            y = torch.fft.irfft(torch.fft.rfft(xp, nfft) * torch.fft.rfft(hp, nfft), nfft)
            return y[:K, : x.shape[-1]]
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
    """White, pink or brown noise, unit RMS.

    Draws the Hermitian-symmetric Gaussian spectrum directly in frequency space
    (exact same distribution as rfft(randn(B, L)), avoiding the forward FFT).
    """
    nf = L // 2 + 1
    re = torch.randn((B, nf), generator=gen, device=device)
    im = torch.randn((B, nf), generator=gen, device=device)
    im[:, 0] = 0.0
    re[:, 0].mul_(2.0**0.5)
    if L % 2 == 0:
        im[:, -1] = 0.0
        re[:, -1].mul_(2.0**0.5)
    f = torch.arange(nf, device=device, dtype=torch.float32).clamp_(min=1.0)
    beta = torch.randint(0, 3, (B, 1), generator=gen, device=device).float()
    inv = f.pow(-beta * 0.5)
    W = torch.complex(re * inv, im * inv)
    n = torch.fft.irfft(W, n=L)
    return n / n.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-8)


@torch.no_grad()
def augment(b, cfg, gen, inplace=False):
    x, noise, kind = b["speech"], b["noise"], b["noise_kind"]
    if not inplace:
        x = x.clone()
        noise = noise.clone()
    B, L = x.shape
    dev = x.device

    if "rir_idx" in b:
        rir_idx = b["rir_idx"]
        if rir_idx.numel() > 0:
            x[rir_idx] = fft_conv(x[rir_idx], b["rir"])
    else:
        rir = b["rir"]
        rev_idx = (rir[:, 1:] != 0).any(1).nonzero(as_tuple=True)[0]
        if rev_idx.numel() > 0:
            x[rev_idx] = fft_conv(x[rev_idx], rir[rev_idx])

    if "syn_idx" in b:
        syn_idx = b["syn_idx"]
        nb_idx = b.get("nb_idx")
        n_syn = syn_idx.numel()
        has_nb = nb_idx is not None and nb_idx.numel() > 0
        if n_syn > 0 or has_nb:
            # Bucket to multiple of 16 for cuFFT plan reuse; always keep >=1 extra row for silent noise-bank fallback
            n_pool = ((n_syn + (16 if has_nb else 15)) // 16) * 16 if dev.type == "cuda" else n_syn + (16 if has_nb else 0)
            pool = colored_noise(n_pool, L, gen, dev)
            if n_syn > 0:
                noise[syn_idx] = pool[:n_syn]
            if has_nb:
                nb = noise[nb_idx]
                silent = nb.pow(2).mean(1).sqrt() < 1e-4
                extra = pool[n_syn:]
                repl = extra[torch.arange(nb_idx.numel(), device=dev) % extra.shape[0]]
                noise[nb_idx] = torch.where(silent[:, None], repl, nb)
                if inplace:
                    kind[nb_idx] = torch.where(silent, 3, kind[nb_idx])
    else:
        syn_idx = (kind == 3).nonzero(as_tuple=True)[0]
        if syn_idx.numel() > 0:
            n_syn = syn_idx.numel()
            n_pool = ((n_syn + 15) // 16) * 16 if dev.type == "cuda" else n_syn
            noise[syn_idx] = colored_noise(n_pool, L, gen, dev)[:n_syn]

    gain = torch.sqrt(active_power(x) / (noise.pow(2).mean(1) + 1e-10) / (10.0 ** (b["snr"] / 10.0)))
    x.addcmul_(noise, (gain * (kind > 0))[:, None])

    if cfg.p_bandlimit > 0:  # cheap mics, Bluetooth, VoIP codecs
        if "bandlimit_idx" in b:
            m_idx = b["bandlimit_idx"]
        else:
            m_idx = (torch.rand(B, generator=gen, device=dev) < cfg.p_bandlimit).nonzero(as_tuple=True)[0]
        K = m_idx.numel()
        if K > 0:
            f = _rfftfreq(L, dev)
            if dev.type == "cuda":
                Kb = ((K + 15) // 16) * 16
                if Kb > K:
                    xp = torch.zeros((Kb, L), dtype=x.dtype, device=dev)
                    xp[:K] = x[m_idx]
                    X = torch.fft.rfft(xp)
                    cut = uniform(3000.0, 7000.0, Kb, gen, dev)
                    x[m_idx] = torch.fft.irfft(X * (f[None] < cut[:, None]), L)[:K]
                else:
                    X = torch.fft.rfft(x[m_idx])
                    cut = uniform(3000.0, 7000.0, K, gen, dev)
                    x[m_idx] = torch.fft.irfft(X * (f[None] < cut[:, None]), L)
            else:
                X = torch.fft.rfft(x[m_idx])
                cut = uniform(3000.0, 7000.0, K, gen, dev)
                x[m_idx] = torch.fft.irfft(X * (f[None] < cut[:, None]), L)

    level = uniform(cfg.level_db[0], cfg.level_db[1], B, gen, dev)
    x.mul_((10.0 ** (level / 20.0) / active_power(x).sqrt())[:, None])
    dither = 10.0 ** (uniform(-90.0, -65.0, B, gen, dev) / 20.0)
    x.add_(torch.randn(B, L, generator=gen, device=dev).mul_(dither[:, None]))
    return x.clamp_(-1.0, 1.0)


@torch.no_grad()
def spec_augment(f, cfg, gen):
    B, M, T = f.shape
    dev = f.device
    rm = torch.arange(M, device=dev)[None, :]
    rt = torch.arange(T, device=dev)[None, :]
    wf = torch.randint(0, cfg.specaug_freq + 1, (2, B), generator=gen, device=dev)
    sf = (torch.rand((2, B), generator=gen, device=dev) * (M - wf)).long()
    mf = ((rm >= sf[0, :, None]) & (rm < (sf[0] + wf[0])[:, None])) | (
        (rm >= sf[1, :, None]) & (rm < (sf[1] + wf[1])[:, None])
    )
    wt = torch.randint(0, cfg.specaug_time + 1, (2, B), generator=gen, device=dev)
    st = (torch.rand((2, B), generator=gen, device=dev) * (T - wt)).long()
    mt = ((rt >= st[0, :, None]) & (rt < (st[0] + wt[0])[:, None])) | (
        (rt >= st[1, :, None]) & (rt < (st[1] + wt[1])[:, None])
    )
    apply = torch.rand(B, 1, 1, generator=gen, device=dev) < cfg.p_specaug
    mask = (mf[:, :, None] | mt[:, None, :]) & apply
    return torch.where(mask, f.mean(dim=(1, 2), keepdim=True), f)
