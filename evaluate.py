"""Full evaluation: recall vs false alarms per hour, top confusers, recommended threshold.

  python evaluate.py --ckpt runs/v1/best.pt --data prepared/dataset --noise prepared/noise \
                     --background prepared/eval_background --target-fa 0.1

`--background` must be audio the model never trained or mined on (hours of podcasts, TV,
game streams, meetings...). Its FA/hour is the number that predicts real life.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from kws.audio import Bank
from kws.evaluate import ClipEval, fa_per_hour, score_stream
from kws.model import load_checkpoint

THRESHOLDS = np.round(np.concatenate([np.arange(0.05, 0.951, 0.05), [0.97, 0.98, 0.99, 0.995, 0.998, 0.999]]), 4)
CONDITIONS = {"clean": None, "snr10": 10.0, "snr5": 5.0, "snr0": 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--noise", help="noise bank for the noisy conditions (pink noise if omitted)")
    ap.add_argument("--background", nargs="*", default=[], help="held-out long negative audio banks")
    ap.add_argument("--target-fa", type=float, default=0.1, help="false alarms per hour you can live with")
    ap.add_argument("--refractory", type=float, default=1.0)
    ap.add_argument("--max-clips", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck = load_checkpoint(args.ckpt, device)
    print(f"{args.ckpt} (step {ck.get('step')})")

    ce = ClipEval(args.data, args.split, args.noise, max_pos=args.max_clips, max_neg=args.max_clips)
    print(f"{args.split}: {ce.n_pos} positives, {ce.n_neg} negatives ({ce.neg_hours:.2f} h)")
    scores = {c: ce.score(model, device, snr, desc=f"clips {c}") for c, snr in CONDITIONS.items()}
    lab = ce.items["label"].to_numpy()

    bg_probs = []
    for path in args.background:
        bank = Bank(path)
        print(f"streaming {path} ({bank.seconds / 3600:.2f} h)...")
        bg_probs.append(score_stream(model, bank.mm, device, desc="background"))
    bg_hours = sum(len(p) for p in bg_probs) * 0.02 / 3600
    bg_fa = sum(fa_per_hour(p, THRESHOLDS, args.refractory) * (len(p) * 0.02 / 3600) for p in bg_probs) / bg_hours \
        if bg_probs else None

    # dataset negatives as a (pessimistic: dense with confusables) stand-in when there is no background audio
    neg_clean = scores["clean"][lab == 0]
    clip_fa = np.array([(neg_clean >= t).sum() for t in THRESHOLDS]) / max(ce.neg_hours, 1e-9)

    rows = []
    for i, t in enumerate(THRESHOLDS):
        r = {"threshold": float(t), "val_neg_fa_per_h": float(clip_fa[i])}
        if bg_fa is not None:
            r["bg_fa_per_h"] = float(bg_fa[i])
        for c in CONDITIONS:
            ps = scores[c][lab == 1]
            r[f"recall_{c}"] = float((ps >= t).mean()) if len(ps) else float("nan")
        rows.append(r)

    hdr = f"{'thr':>6} {'bgFA/h':>8} {'valnegFA/h':>10} " + " ".join(f"{'rec_' + c:>10}" for c in CONDITIONS)
    print("\n" + hdr)
    for r in rows:
        bg = f"{r['bg_fa_per_h']:8.3f}" if "bg_fa_per_h" in r else f"{'-':>8}"
        print(f"{r['threshold']:6.3f} {bg} {r['val_neg_fa_per_h']:10.2f} " + " ".join(f"{r['recall_' + c]:10.3f}" for c in CONDITIONS))

    fa_key = "bg_fa_per_h" if bg_fa is not None else "val_neg_fa_per_h"
    ok = [r for r in rows if r[fa_key] <= args.target_fa]
    rec = min(ok, key=lambda r: r["threshold"]) if ok else rows[-1]
    print(f"\nrecommended threshold for <= {args.target_fa} FA/h ({fa_key}): {rec['threshold']}"
          + ("" if ok else "  (target NOT reached even at the highest threshold)"))
    print("  recall there: " + ", ".join(f"{c} {rec['recall_' + c]:.3f}" for c in CONDITIONS))
    if bg_fa is None:
        print("  (no --background given: FA/h is estimated from dataset negatives only; real-world FA/h is unknown)")

    conf = ce.confusers(scores["clean"], rec["threshold"])
    print(f"\ntop confusers at threshold {rec['threshold']} (clean):")
    print(conf.to_string())

    out = Path(args.ckpt).with_name(Path(args.ckpt).stem + "_eval.json")
    out.write_text(json.dumps({"ckpt": args.ckpt, "split": args.split, "background_hours": bg_hours,
                               "recommended": rec, "target_fa": args.target_fa, "table": rows,
                               "clip_metrics": ce.summarize(scores)}, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fa = np.maximum([r[fa_key] for r in rows], 1e-3)
        fig, ax = plt.subplots(figsize=(6, 4))
        for c in CONDITIONS:
            ax.plot(fa, [1 - r["recall_" + c] for r in rows], marker=".", label=c)
        ax.set_xscale("log")
        ax.set_xlabel("false alarms per hour (" + fa_key + ")")
        ax.set_ylabel("miss rate")
        ax.axvline(args.target_fa, color="gray", ls="--", lw=1)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out.with_suffix(".png"), dpi=120)
        print(f"\nwrote {out} and {out.with_suffix('.png')}")
    except Exception as e:  # plotting is optional
        print(f"\nwrote {out} (no plot: {e})")


if __name__ == "__main__":
    main()
