"""All training knobs in one place. Override any of them from the CLI: --set width=192 steps=60000"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, fields


@dataclass
class Config:
    # ---- model: ~0.86 M params at width 160 -> ~3.5 MB fp32 / ~1 MB int8 ----
    n_mels: int = 40
    width: int = 160
    expand: int = 2
    kernel: int = 3
    dilations: tuple = (1, 2, 4, 8, 16, 1, 2, 4)  # receptive field ~1.6 s
    dropout: float = 0.1

    # ---- what goes into each batch ----
    window_sec: float = 3.0
    batch_size: int = 128
    mix_pos: float = 0.30         # wake word
    mix_neg: float = 0.30         # dataset negatives (adversarial confusables + other speech)
    mix_background: float = 0.25  # random crops of real-world audio (--background)
    mix_mined: float = 0.15       # hard negatives found by mine.py (--mined)
    # oversample close confusables, keyed by adversarial_distance (0 = shares a word, 1 = one phoneme off, ...)
    adv_weights: dict = field(default_factory=lambda: {"0": 2.0, "1": 2.0, "2": 1.5})

    # ---- frame labels, relative to the wake phrase ----
    pos_before: float = 0.06  # positive window opens this long before the phrase ends...
    pos_after: float = 0.40   # ...and closes this long after it
    neg_until: float = 0.10   # frames up to phrase onset + this are explicit negatives

    # ---- augmentation (mixing happens on the GPU, see augment.py) ----
    p_clean: float = 0.15       # no added noise
    p_noise_bank: float = 0.45  # noise from --noise (falls back to synthetic if not given)
    p_babble: float = 0.20      # 1-3 other talkers from the dataset
    p_synthetic: float = 0.20   # white / pink / brown noise
    snr: tuple = (-3.0, 25.0)
    babble_snr: tuple = (3.0, 20.0)
    p_reverb: float = 0.5
    p_bandlimit: float = 0.15
    level_db: tuple = (-45.0, -15.0)  # active speech level after mixing, dBFS
    p_specaug: float = 0.5
    specaug_freq: int = 6
    specaug_time: int = 8

    # ---- optimisation ----
    steps: int = 30000
    lr: float = 3e-3
    weight_decay: float = 0.01
    warmup: int = 1000
    ema: float = 0.999
    grad_clip: float = 5.0
    w_pos: float = 1.0     # max-pooled positive loss
    w_negmax: float = 1.0  # loudest frame of every negative (directly attacks false alarms)
    w_frame: float = 1.0   # every negative frame
    eval_every: int = 1000

    def override(self, items):
        names = {f.name for f in fields(self)}
        for item in items:
            key, _, value = item.partition("=")
            if key not in names:
                raise SystemExit(f"unknown config field {key!r}; valid: {sorted(names)}")
            try:
                setattr(self, key, ast.literal_eval(value))
            except (ValueError, SyntaxError):
                setattr(self, key, value)
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
