"""Train the streaming wake-word model.

  python train.py --data prepared/dataset --noise prepared/noise --rir prepared/rir \
                  --background prepared/background --out runs/v1

  # after mining hard negatives, fine-tune from the previous best:
  python train.py ... --mined prepared/mined --init runs/v1/best.pt --out runs/v2 --set steps=10000 lr=1e-3
"""
import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from kws.augment import augment, spec_augment
from kws.config import Config
from kws.data import TrainStream
from kws.evaluate import ClipEval
from kws.loss import kws_loss
from kws.model import WakeNet, count_params


def lr_at(step, cfg):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


@torch.no_grad()
def ema_update(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


def run_eval(ema, val, device):
    scores = {"clean": val.score(ema, device), "snr5": val.score(ema, device, snr=5.0)}
    return val.summarize(scores, fa_per_hour=1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="prepared dataset folder")
    ap.add_argument("--noise", help="noise bank (MUSAN noise/music, ESC-50, DEMAND, game audio...)")
    ap.add_argument("--rir", help="room impulse response bank")
    ap.add_argument("--background", nargs="*", default=[], help="real-world negative audio banks (lots of hours!)")
    ap.add_argument("--mined", nargs="*", default=[], help="hard-negative banks from mine.py")
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--init", help="start from these weights (fresh optimizer), e.g. for fine-tuning after mining")
    ap.add_argument("--resume", help="continue an interrupted run from its last.pt")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-max", type=int, default=3000, help="cap on val positives and on val negatives")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override Config fields")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume:
        cfg = Config.from_dict(resume["cfg"])
    cfg.override(args.set)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    ds = TrainStream(cfg, args.data, args.noise, args.rir, args.background, args.mined)
    print(f"batch mix: {ds.counts}   positives: {len(ds.pos_idx)}  negatives: {len(ds.neg_idx)}")
    print(f"noise bank: {ds.noise.seconds / 3600:.1f} h" if ds.noise else "noise bank: none (synthetic noise only)")
    print(f"rir bank: {len(ds.rir)} RIRs" if ds.rir else "rir bank: none (synthetic rooms only)")
    for p, b in zip(args.background, ds.background):
        print(f"background {p}: {b.seconds / 3600:.1f} h")
    for p, b in zip(args.mined, ds.mined):
        print(f"mined {p}: {len(b)} clips")
    if not ds.background:
        print("NOTE: no --background audio. Expect many false alarms on real-world audio until you add some.")

    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True,
                    persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None)

    model = WakeNet.from_config(cfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"initialised from {args.init}")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params = [p for n, p in model.named_parameters() if p.ndim > 1]
    other_params = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay_params, "weight_decay": cfg.weight_decay},
                             {"params": other_params, "weight_decay": 0.0}], lr=cfg.lr)
    step, best = 0, -1.0
    if resume:
        model.load_state_dict(resume["raw"])
        ema.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        step, best = resume["step"], resume.get("best", -1.0)
        print(f"resumed at step {step}")
    print(f"model: {count_params(model) / 1e6:.2f} M params ({count_params(model) * 4 / 1e6:.1f} MB fp32)")

    val = ClipEval(args.data, "val", args.noise, max_pos=args.val_max, max_neg=args.val_max)
    has_val = val.n_pos > 0 and val.n_neg > 0
    print(f"val: {val.n_pos} positives, {val.n_neg} negatives ({val.neg_hours:.2f} h)" if has_val
          else "val: empty or one-sided - no model selection, saving last.pt only")

    gen = torch.Generator(device=device)
    gen.manual_seed(step + 1234)
    log = open(out / "log.jsonl", "a")

    def save(name, metrics=None):
        torch.save({"model": ema.state_dict(), "raw": model.state_dict(), "opt": opt.state_dict(),
                    "cfg": cfg.to_dict(), "step": step, "best": best, "metrics": metrics}, out / name)

    acc = {}
    model.train()
    bar = tqdm(total=cfg.steps, initial=step, desc="train", unit="step", dynamic_ncols=True, smoothing=0.05)
    for batch in dl:
        if step >= cfg.steps:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.no_grad():
            feats = spec_augment(model.featurize(augment(batch, cfg, gen)), cfg, gen)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(feats)
        loss, parts = kws_loss(logits.float(), batch["target"], cfg)

        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        ema_update(ema, model, cfg.ema if step > cfg.warmup else 0.9)
        step += 1
        bar.update()
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v

        if step % 100 == 0:
            msg = {k: round(float(v) / 100, 4) for k, v in acc.items()}
            bar.set_postfix(pos=f"{msg['pos']:.3f}", negmax=f"{msg['negmax']:.3f}", frame=f"{msg['frame']:.4f}")
            log.write(json.dumps({"step": step, **msg}) + "\n")
            log.flush()
            acc = {}

        if step % cfg.eval_every == 0 or step == cfg.steps:
            metrics = None
            if has_val:
                bar.set_description("evaluating")
                metrics = run_eval(ema, val, device)
                bar.write(f"step {step}  val " + "  ".join(
                    f"{c}: recall {m['recall_at_target']:.3f} @thr {m['thr_at_target']:.3f} (recall@0.5 {m['recall@0.5']:.3f},"
                    f" neg fire@0.5 {m['neg_fire@0.5']:.4f})" for c, m in metrics.items() if c != "score"))
                log.write(json.dumps({"step": step, "val": metrics}) + "\n")
                if metrics["score"] >= best:
                    best = metrics["score"]
                    save("best.pt", metrics)
                    bar.write(f"  new best {best:.4f} -> {out / 'best.pt'}")
                model.train()
                bar.set_description("train")
            save("last.pt", metrics)
    bar.close()
    if not has_val:
        save("best.pt")
    print(f"done. best val score {best:.4f}. checkpoints in {out}")


if __name__ == "__main__":
    main()
