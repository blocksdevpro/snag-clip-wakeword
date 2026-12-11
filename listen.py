"""Run the exported model live on your microphone (or over a recording). Needs only numpy,
onnxruntime, sounddevice and soundfile - no torch.

  python listen.py --model runs/v2/wakeword.onnx
  python listen.py --model runs/v2/wakeword.onnx --save-hits hits/    # keep 3 s of audio per detection
  python listen.py --model runs/v2/wakeword.onnx --wav some_recording.wav
  python listen.py --list-devices

Leave it running for a day with --save-hits: every false alarm it saves is a free hard negative
(python prepare.py bank hits/false --out prepared/mined_live, then train with --mined).
"""
import argparse
import queue
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from kws.detector import Detector


class WakeWord:
    def __init__(self, path, threshold=None, refractory=None):
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.sr = int(meta.get("sample_rate", 16000))
        self.chunk = int(meta.get("chunk_samples", 1280))
        self.name = meta.get("wake_word", "wake word")
        thr = threshold if threshold is not None else float(meta.get("threshold", 0.5))
        ref = refractory if refractory is not None else float(meta.get("refractory_sec", 1.0))
        self.detector = Detector(thr, ref, float(meta.get("frame_sec", 0.02)))
        self.reset()

    def reset(self):
        self.state = {i.name: np.zeros(i.shape, np.float32) for i in self.sess.get_inputs() if i.name != "audio"}

    def process(self, audio):
        """audio: float32 mono, length a multiple of 320. Returns (probs, detections)."""
        res = self.sess.run(None, {"audio": audio[None].astype(np.float32), **self.state})
        self.state = dict(zip(self.state, res[1:]))
        return res[0][0], self.detector.update(res[0][0])


def run_file(ww, path):
    from kws.audio import load_audio

    x = load_audio(path, ww.sr)
    x = np.concatenate([x, np.zeros((-len(x)) % ww.chunk, np.float32)])
    best = 0.0
    for s in range(0, len(x), ww.chunk):
        probs, hits = ww.process(x[s : s + ww.chunk])
        best = max(best, float(probs.max()))
        for t, p in hits:
            print(f"{t:8.2f}s  {ww.name!r} detected (p={p:.3f})")
    print(f"done. max prob {best:.3f}, threshold {ww.detector.threshold}")


def run_mic(ww, device, save_dir):
    import sounddevice as sd
    import soundfile as sf

    q = queue.Queue()
    ring = deque(maxlen=int(3 * ww.sr / ww.chunk))
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    print(f"listening for {ww.name!r} (threshold {ww.detector.threshold}). Ctrl+C to stop.")
    with sd.InputStream(samplerate=ww.sr, channels=1, dtype="float32", blocksize=ww.chunk, device=device, callback=cb):
        last_print = 0.0
        while True:
            block = q.get()
            ring.append(block)
            probs, hits = ww.process(block)
            now = time.time()
            if now - last_print > 0.1:
                level = 20 * np.log10(np.sqrt(np.mean(block**2)) + 1e-9)
                bar = "#" * int(40 * float(probs.max()))
                print(f"\r{level:6.1f} dBFS  p={probs.max():.3f} |{bar:<40}|", end="", flush=True)
                last_print = now
            for _, p in hits:
                print(f"\n>>> {ww.name!r} detected  p={p:.3f}  {time.strftime('%H:%M:%S')}")
                if save_dir:
                    f = Path(save_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_p{p:.3f}.wav"
                    sf.write(f, np.concatenate(list(ring)), ww.sr)
                    print(f"    saved {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="exported .onnx")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--refractory", type=float)
    ap.add_argument("--wav", help="run over a file instead of the microphone")
    ap.add_argument("--device", help="input device index or name substring")
    ap.add_argument("--save-hits", help="folder to save 3 s of audio around every detection")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    if not args.model:
        ap.error("--model is required")
    ww = WakeWord(args.model, args.threshold, args.refractory)
    if args.wav:
        run_file(ww, args.wav)
    else:
        device = int(args.device) if args.device and args.device.isdigit() else args.device
        try:
            run_mic(ww, device, args.save_hits)
        except KeyboardInterrupt:
            print("\nbye")


if __name__ == "__main__":
    main()
