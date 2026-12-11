"""Turning per-frame probabilities into wake events. numpy only, so deployment doesn't need torch.

Rule: fire on a rising edge above `threshold`, then ignore everything for `refractory` seconds.
`triggers` (offline, for evaluation) and `Detector` (online, for live audio) implement the same rule,
so the FA/hour you measure is the FA/hour you get.
"""
import numpy as np

FRAME_SEC = 0.02


def triggers(probs: np.ndarray, threshold: float, refractory_frames: int) -> np.ndarray:
    idx = np.flatnonzero(probs >= threshold)
    if idx.size == 0:
        return idx
    edges = idx[np.concatenate([[True], np.diff(idx) > 1])]
    out, last = [], -(10**12)
    for i in edges:
        if i - last >= refractory_frames:
            out.append(i)
            last = i
    return np.asarray(out, dtype=np.int64)


class Detector:
    def __init__(self, threshold: float, refractory_sec: float = 1.0, frame_sec: float = FRAME_SEC):
        self.threshold = threshold
        self.refractory = int(round(refractory_sec / frame_sec))
        self.frame_sec = frame_sec
        self.frame = 0
        self.last = -(10**12)
        self.prev = False

    def update(self, probs):
        """Feed new frame probabilities; returns [(time_sec, prob), ...] for each detection."""
        hits = []
        for p in np.asarray(probs).ravel():
            above = p >= self.threshold
            if above and not self.prev and self.frame - self.last >= self.refractory:
                hits.append(((self.frame + 1) * self.frame_sec, float(p)))
                self.last = self.frame
            self.prev = above
            self.frame += 1
        return hits
