"""Hard-negative mining: run the model over audio that never contains the wake word, cut out every
spot where it (nearly) fired, and save those as a bank for the next training round.

  python mine.py --ckpt runs/v1/best.pt --src prepared/background --out prepared/mined --threshold 0.3

Use a threshold BELOW your deployment threshold: near-misses are as valuable as hits.
Never mine from your eval background, or your FA/hour numbers become meaningless.
"""
import argparse

import numpy as np
import torch
from tqdm import tqdm

from kws.audio import SR, Bank, BankWriter
from kws.detector import triggers
from kws.evaluate import score_stream
from kws.model import OUT_HOP, load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--src", nargs="+", required=True, help="banks of negative-only audio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--max-per-bank", type=int, default=20000, help="keep the highest-scoring ones")
    ap.add_argument("--append", action="store_true", help="add to an existing mined bank")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(args.ckpt, device)
    L = int(round(cfg.window_sec * SR / OUT_HOP)) * OUT_HOP
    tail = int(0.5 * SR)
    refractory = int(round(1.0 * SR / OUT_HOP))
    total = 0
    with BankWriter(args.out, append=args.append) as w:
        for path in args.src:
            bank = Bank(path)
            probs = score_stream(model, bank.mm, device, desc="scanning")
            hits = triggers(probs, args.threshold, refractory)
            peak = np.array([probs[h : h + refractory].max() for h in hits]) if len(hits) else np.zeros(0)
            hours = bank.seconds / 3600
            print(f"{path}: {len(hits)} hits >= {args.threshold} in {hours:.2f} h ({len(hits) / max(hours, 1e-9):.1f}/h)")
            order = np.argsort(-peak)[: args.max_per_bank]
            for h, p in tqdm(zip(hits[order], peak[order]), total=len(order), desc="saving hits"):
                end = min(len(bank.mm), int(h + 1) * OUT_HOP + tail)
                start = max(0, end - L)
                w.add(np.asarray(bank.mm[start:end]), f"{path}@{start / SR:.2f}s p={p:.3f}")
            total += len(order)
    print(f"wrote {total} hard negatives to {args.out}. Next: train.py ... --mined {args.out} --init {args.ckpt}")


if __name__ == "__main__":
    main()
