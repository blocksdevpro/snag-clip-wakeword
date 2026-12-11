"""Export the streaming model to ONNX (raw 16 kHz audio in, probabilities out), check it against
PyTorch, and write an int8 copy.

  python export.py --ckpt runs/v2/best.pt --threshold 0.9
  -> runs/v2/wakeword.onnx, runs/v2/wakeword.int8.onnx

Graph inputs:  audio [1, N] float32 (N = any multiple of 320; 1280 = 80 ms is a good default),
               audio_cache, cache0..cacheK (zeros at start; feed the *_out tensors back each call)
Graph outputs: prob [1, N/320] (one score per 20 ms), audio_cache_out, cache0_out..cacheK_out
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from kws.model import CHUNK, FRAME_SEC, SR, OnnxStream, load_checkpoint


def run_onnx(path, audio, chunk=CHUNK):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    state = {i.name: np.zeros(i.shape, np.float32) for i in sess.get_inputs() if i.name != "audio"}
    out = []
    for s in range(0, len(audio), chunk):
        res = sess.run(None, {"audio": audio[None, s : s + chunk], **state})
        out.append(res[0][0])
        state = {k: v for k, v in zip(state, res[1:])}
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", help="default: wakeword.onnx next to the checkpoint")
    ap.add_argument("--threshold", type=float, help="default: the one evaluate.py recommended, else 0.5")
    ap.add_argument("--refractory", type=float, default=1.0)
    ap.add_argument("--wake-word", default="snag clip")
    args = ap.parse_args()

    model, cfg, ck = load_checkpoint(args.ckpt, "cpu")
    out = Path(args.out) if args.out else Path(args.ckpt).with_name("wakeword.onnx")
    thr = args.threshold
    ev = Path(args.ckpt).with_name(Path(args.ckpt).stem + "_eval.json")
    if thr is None and ev.exists():
        thr = json.loads(ev.read_text())["recommended"]["threshold"]
        print(f"using threshold {thr} from {ev}")
    thr = 0.5 if thr is None else thr

    audio_cache, caches = model.init_state(1)
    names_in = ["audio", "audio_cache"] + [f"cache{i}" for i in range(len(caches))]
    names_out = ["prob", "audio_cache_out"] + [f"cache{i}_out" for i in range(len(caches))]
    # the wrapper must be in eval mode too: export restores the wrapper's mode afterwards, recursively
    torch.onnx.export(
        OnnxStream(model).eval(), (torch.zeros(1, CHUNK), audio_cache, *caches), str(out),
        input_names=names_in, output_names=names_out, opset_version=17, dynamo=False,
        dynamic_axes={"audio": {1: "samples"}, "prob": {1: "frames"}},
    )
    model.eval()
    m = onnx.load(str(out))
    meta = {"wake_word": args.wake_word, "sample_rate": str(SR), "chunk_samples": str(CHUNK),
            "frame_sec": str(FRAME_SEC), "threshold": str(thr), "refractory_sec": str(args.refractory)}
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(out))

    # equivalence check: ONNX streaming in 80 ms chunks vs PyTorch offline over the whole clip
    rng = np.random.default_rng(0)
    test = (rng.standard_normal(SR * 6) * 0.05).astype(np.float32)
    with torch.no_grad():
        ref = torch.sigmoid(model(model.featurize(torch.from_numpy(test)[None]))[0])[0].numpy()
    got = run_onnx(out, test)
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB, max |onnx - torch| = {np.abs(got - ref).max():.2e}")

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = out.with_suffix(".int8.onnx")
        frontend = [n.name for n in m.graph.node if "frontend" in n.name]  # keep the spectrogram in fp32
        quantize_dynamic(str(out), str(q), weight_type=QuantType.QInt8, nodes_to_exclude=frontend)
        qm = onnx.load(str(q))
        for k, v in meta.items():
            qm.metadata_props.add(key=k, value=v)
        onnx.save(qm, str(q))
        gq = run_onnx(q, test)
        print(f"{q}: {q.stat().st_size / 1e6:.2f} MB, max |int8 - fp32| = {np.abs(gq - got).max():.2e}"
              "  (re-run evaluate-style checks before trusting int8 at your threshold)")
    except Exception as e:
        print(f"int8 quantization skipped: {e}")


if __name__ == "__main__":
    main()
