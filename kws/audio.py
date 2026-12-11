"""Audio decoding and the on-disk "bank" format used for every kind of audio in this project.

A bank is a folder holding:
  audio.int16  - every clip concatenated as raw 16 kHz mono int16 PCM
  index.npz    - offsets / lengths / names of the clips
It is memory-mapped, so training can pull random crops from hundreds of hours without loading them.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma", ".webm"}


def load_audio(src, sr: int = SR) -> np.ndarray:
    """Decode a path or raw bytes to mono float32 at `sr`."""
    data = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
    try:
        x, file_sr = sf.read(data, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        if not isinstance(src, (str, os.PathLike)):
            raise
        import librosa  # handles m4a/aac/wma via ffmpeg when libsndfile can't

        x, file_sr = librosa.load(src, sr=None, mono=True)
    if file_sr != sr:
        g = np.gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def to_int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


class Bank:
    def __init__(self, path):
        self.path = Path(path)
        idx = np.load(self.path / "index.npz")
        self.offsets = idx["offsets"].astype(np.int64)
        self.lengths = idx["lengths"].astype(np.int64)
        self.names = idx["names"] if "names" in idx.files else None
        self._cum = np.cumsum(self.lengths)
        self._mm = None

    def __getstate__(self):  # memmaps are reopened lazily inside each DataLoader worker
        d = self.__dict__.copy()
        d["_mm"] = None
        return d

    @property
    def mm(self) -> np.ndarray:
        if self._mm is None:
            self._mm = np.memmap(self.path / "audio.int16", dtype=np.int16, mode="r")
        return self._mm

    def __len__(self):
        return len(self.lengths)

    @property
    def seconds(self) -> float:
        return float(self.lengths.sum()) / SR

    def get(self, i: int, start: int = 0, n: int | None = None) -> np.ndarray:
        o, length = int(self.offsets[i]), int(self.lengths[i])
        n = length - start if n is None else min(n, length - start)
        return self.mm[o + start : o + start + n].astype(np.float32) / 32768.0

    def random_crop(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n random samples (clips chosen proportional to length); short clips are zero-padded at a random spot."""
        i = min(int(np.searchsorted(self._cum, rng.random() * self._cum[-1], side="right")), len(self) - 1)
        length = int(self.lengths[i])
        out = np.zeros(n, np.float32)
        if length >= n:
            out[:] = self.get(i, int(rng.integers(0, length - n + 1)), n)
        else:
            s = int(rng.integers(0, n - length + 1))
            out[s : s + length] = self.get(i)
        return out


class BankWriter:
    def __init__(self, path, append: bool = False):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.offsets, self.lengths, self.names = [], [], []
        if append and (self.path / "index.npz").exists():
            old = Bank(self.path)
            self.offsets, self.lengths = old.offsets.tolist(), old.lengths.tolist()
            self.names = old.names.tolist() if old.names is not None else [""] * len(old)
        self.f = open(self.path / "audio.int16", "ab" if append else "wb")
        self.pos = self.f.tell() // 2

    def add(self, x: np.ndarray, name: str = ""):
        a = x if x.dtype == np.int16 else to_int16(x)
        self.f.write(a.tobytes())
        self.offsets.append(self.pos)
        self.lengths.append(len(a))
        self.names.append(name)
        self.pos += len(a)

    def close(self):
        self.f.close()
        np.savez(
            self.path / "index.npz",
            offsets=np.asarray(self.offsets, np.int64),
            lengths=np.asarray(self.lengths, np.int64),
            names=np.asarray(self.names, dtype=str),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
