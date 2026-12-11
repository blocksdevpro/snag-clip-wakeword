"""Convert raw data into memory-mapped banks (fast random access during training).

  # your parquet shards (all of them: positives live in other shards than train-00008)
  python prepare.py dataset "D:/snagclip/data/*.parquet" --out prepared/dataset

  # any folder(s) of audio files: noise, music, room impulse responses, background speech...
  python prepare.py bank D:/musan/noise D:/musan/music --out prepared/noise
  python prepare.py bank D:/RIRS_NOISES/real_rirs_isotropic_noises --out prepared/rir --max-seconds 2
  python prepare.py bank D:/librispeech D:/podcasts --out prepared/background
  python prepare.py bank D:/held_out_audio --out prepared/eval_background   # never train on this one
"""
import argparse
import glob
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from kws.audio import AUDIO_EXTS, SR, BankWriter, load_audio


def expand(patterns, exts):
    out = []
    for p in patterns:
        path = Path(p)
        if path.is_dir():
            out += sorted(f for f in path.rglob("*") if f.suffix.lower() in exts)
        else:
            out += sorted(Path(f) for f in glob.glob(p))
    return list(dict.fromkeys(out))


def decode_cell(a):
    if a.get("bytes"):
        return load_audio(a["bytes"])
    if a.get("path"):
        return load_audio(a["path"])
    raise ValueError("audio cell has neither bytes nor path")


def prepare_dataset(args):
    files = expand(args.src, {".parquet"})
    if not files:
        sys.exit(f"no parquet files matched {args.src}")
    out = Path(args.out)
    metas = []
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    with BankWriter(out) as w, ThreadPoolExecutor(args.threads) as pool, tqdm(total=total, desc="preparing", unit="clip") as bar:
        for f in files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg)
                audio = t.column(args.audio_column).to_pylist()
                meta = t.drop([args.audio_column]).to_pandas()
                for k, x in enumerate(pool.map(decode_cell, audio)):
                    w.add(x, str(meta["id"].iloc[k]) if "id" in meta else f"{f.name}:{rg}:{k}")
                    bar.update()
                meta["source_file"] = f.name
                metas.append(meta)
            bar.write(f"  {f.name}: {pf.metadata.num_rows} rows")
    meta = pd.concat(metas, ignore_index=True)

    if "label" not in meta:
        sys.exit("dataset has no 'label' column (1 = wake word, 0 = not)")
    split = meta["split"].astype(str).str.lower() if "split" in meta else pd.Series("train", index=meta.index)
    split = split.replace({"validation": "val", "valid": "val", "dev": "val"})
    if not (split == "val").any() and args.val_fraction > 0:
        # no validation split shipped: hold out whole voices so val measures generalisation to new speakers
        key = meta["voice_id"].astype(str) if "voice_id" in meta else meta.index.astype(str)
        h = key.map(lambda v: int(hashlib.md5(v.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
        split = split.where(~((split == "train") & (h < args.val_fraction)), "val")
        print(f"no 'val' split found: held out {args.val_fraction:.0%} of voices as val")
    meta["split"] = split
    meta.to_parquet(out / "meta.parquet")

    hours = (meta.get("duration_s", pd.Series(0.0, index=meta.index))).groupby([meta["split"], meta["label"]]).sum() / 3600
    print("\nclips per split x label:")
    print(pd.crosstab(meta["split"], meta["label"], margins=True).to_string())
    print("\nhours per split x label:")
    print(hours.round(2).to_string())
    if "category" in meta:
        print("\nclips per category x label:")
        print(pd.crosstab(meta["category"], meta["label"]).to_string())
    if not (meta["label"] == 1).any():
        print("\nWARNING: there are NO positive (label=1) clips. Add the shards that contain the wake word.")
    print(f"\nwrote {out}")


def prepare_bank(args):
    files = expand(args.src, AUDIO_EXTS)
    if not files:
        sys.exit(f"no audio files found in {args.src}")
    total = skipped = 0
    with BankWriter(args.out, append=args.append) as w:
        for f in tqdm(files, desc="decoding"):
            try:
                x = load_audio(str(f))
            except Exception as e:  # corrupt / unsupported file: skip, keep going
                tqdm.write(f"skip {f}: {e}")
                skipped += 1
                continue
            if args.max_seconds:
                x = x[: int(args.max_seconds * SR)]
            if len(x) < args.min_seconds * SR:
                continue
            w.add(x, str(f))
            total += len(x)
    print(f"wrote {args.out}: {len(files) - skipped} files, {total / SR / 3600:.2f} h ({skipped} skipped)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dataset", help="parquet shards -> dataset bank + meta.parquet")
    d.add_argument("src", nargs="+", help="parquet files, globs or folders")
    d.add_argument("--out", required=True)
    d.add_argument("--audio-column", default="audio")
    d.add_argument("--val-fraction", type=float, default=0.1, help="share of voices held out if no val split exists")
    d.add_argument("--threads", type=int, default=8)
    b = sub.add_parser("bank", help="folders of audio files -> bank")
    b.add_argument("src", nargs="+", help="audio files, globs or folders (searched recursively)")
    b.add_argument("--out", required=True)
    b.add_argument("--append", action="store_true", help="add to an existing bank")
    b.add_argument("--max-seconds", type=float, default=0, help="truncate each file (use ~2 for RIRs)")
    b.add_argument("--min-seconds", type=float, default=0.05)
    args = ap.parse_args()
    prepare_dataset(args) if args.mode == "dataset" else prepare_bank(args)


if __name__ == "__main__":
    main()
