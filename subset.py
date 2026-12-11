"""Make a small copy of a prepared dataset for quick test runs.

  python subset.py --data prepared/dataset --out prepared/dataset_small --n 500

The split is "smart" in three ways: it keeps the full set's mix of positives, negatives and
confusable types, spreads the picks over as many voices as possible, and keeps val voices
separate from train voices (80% train / 20% val).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from kws.audio import Bank, BankWriter


def pick(meta, n, seed):
    """n rows of `meta`, proportional per (label, category, distance), cycling through voices."""
    n = min(n, len(meta))
    cols = [c for c in ("label", "category", "adversarial_distance") if c in meta]
    key = meta[cols].astype(str).agg("|".join, axis=1)
    sizes = key.value_counts()
    exact = sizes.to_numpy() * n / len(meta)
    quota = np.floor(exact).astype(int)
    quota[np.argsort(quota - exact)[: n - quota.sum()]] += 1  # hand out the rounding leftovers

    chosen = []
    for name, q in zip(sizes.index, quota):
        g = meta[key == name].sample(frac=1, random_state=seed)
        if "voice_id" in g:
            turn = g.groupby("voice_id", dropna=False).cumcount().to_numpy()
            g = g.iloc[np.argsort(turn, kind="stable")]
        chosen.extend(g.index[:q])
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="prepared dataset folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if Path(args.out).resolve() == Path(args.data).resolve():
        raise SystemExit("--out must be a different folder from --data")

    bank = Bank(args.data)
    meta = pd.read_parquet(Path(args.data) / "meta.parquet")
    n_val = int(round(args.n * args.val_fraction))
    idx = sorted(pick(meta[meta["split"] == "train"], args.n - n_val, args.seed)
                 + pick(meta[meta["split"] == "val"], n_val, args.seed))

    with BankWriter(args.out) as w:
        for i in tqdm(idx, desc="copying", unit="clip"):
            o, length = bank.offsets[i], bank.lengths[i]
            w.add(np.asarray(bank.mm[o : o + length]), str(bank.names[i]))
    small = meta.iloc[idx].reset_index(drop=True)
    small.to_parquet(Path(args.out) / "meta.parquet")

    print(pd.crosstab(small["split"], small["label"], margins=True).to_string())
    print(f"\nwrote {len(small)} clips to {args.out}")


if __name__ == "__main__":
    main()
