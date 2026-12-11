# "Snag clip": a streaming wake word, from scratch

A complete pipeline for one custom wake word: data prep, training, false-alarm measurement,
hard-negative mining, ONNX export, and a live mic demo. Everything is tested end to end on this machine
(RTX 3060 Ti): ~21 training steps/s, so a 30k-step run takes about 25 minutes.

```
prepare.py   parquet shards / audio folders  ->  memory-mapped banks
train.py     train (or fine-tune) the streaming model
evaluate.py  recall vs false alarms per hour, top confusers, recommended threshold
mine.py      find near-false-alarms in negative audio -> hard-negative bank
export.py    -> wakeword.onnx (raw audio in, scores out, with streaming state) + int8 copy
listen.py    live microphone / WAV file detection, saves hits for review
kws/         model, data, augmentation, loss, detector, evaluation code
```

---

## 1. What your data looks like (from `train-00008.parquet`)

| | |
|---|---|
| Wake word | `snag clip` |
| Audio | 16 kHz mono FLAC, peak-normalized to −6 dBFS, ElevenLabs TTS (3 models), 150 voices |
| This shard | **650 clips, all label 0 (negatives):** 500 adversarial and 150 general speech |
| Adversarial set | distance 0: "snag it", "clip that", "nice clip", "snag"; distance 1: "snag click", "snack clip", "snap clip", "snug clip"...; distance 2: "flag clip", "snag kick", "scan clip"... |
| Text forms | isolated, filler ("Um, snag quip!"), carrier prefix/suffix ("Let me try again. snug clip") |
| Augmentation | **none**: clean, no reverb, no codec. The noise/reverb columns exist but are empty |
| Timestamps | `phrase_onset_s` / `phrase_offset_s` agree with the audio to ~30 ms (checked), so the labels can rely on them |

**This shard has no positives.** Point `prepare.py` at *all* your shards. It prints a split × label
table; make sure label 1 is in there, ideally 5k–20k+ clips across many voices. The adversarial
set is excellent. It's the part most hobby wake-word projects skip, and it's what teaches the
model that "snag click" and "snag it" are not "snag clip".

If your data has no `val` split, `prepare.py` holds out 10% of **voices** (not clips), so validation
measures how well the model handles voices it has never heard.

---

## 2. The model

```
raw 16 kHz audio ─► log-mel 40 (25 ms / 10 ms), computed inside the model
                 ─► causal conv stem, stride 2           (one frame per 20 ms)
                 ─► 8 residual blocks: depthwise causal dilated conv (d = 1,2,4,8,16,1,2,4)
                                       + pointwise expand/project, BatchNorm, SiLU
                 ─► 1 score per 20 ms
```

* **0.86 M parameters. ONNX: 4.3 MB fp32 / 1.8 MB int8.** 0.4 ms CPU per 80 ms chunk (~0.5% of one core).
* **Truly streaming.** Every layer is causal, and the streaming state is 10 small tensors (~50 KB).
  Feeding audio in 80 ms chunks gives the same scores as processing the whole file at once
  (verified: ONNX chunked vs PyTorch offline differ by 1e-7).
* Receptive field ≈ 1.6 s, enough for the full phrase plus some context.
* **About your 10 MB budget:** the detector doesn't need it. False alarms are a *data* problem
  much more than a capacity problem. If you have spare budget, spend it on `--set width=224`
  (~1.6 M params, ~6.5 MB) only if the model underfits, or on a second-stage verifier (section 6.9).

---

## 3. Data to collect (ranked by impact on false alarms)

| # | What | How much | Where | Flag |
|---|---|---|---|---|
| 1 | Your remaining shards (positives) | all of them | yours | `prepare.py dataset` |
| 2 | **Real-world negative audio** (the biggest lever) | 100 h minimum, 1000 h+ is better | LibriSpeech, Common Voice, podcasts, TV/YouTube audio, music (FMA, MUSAN music), **and whatever your deployment hears** (game audio, Discord, stream VODs) | `--background` |
| 3 | Noise | 10–100 h | MUSAN noise + music, DEMAND, FSD50K, ESC-50 (non-commercial), plus your own: fans, mechanical keyboard, game SFX | `--noise` |
| 4 | Room impulse responses | a few hundred | OpenSLR 28 `RIRS_NOISES` (real + simulated) | `--rir` |
| 5 | **Held-out eval audio** | 10–24 h, never trained or mined on | different sources from #2 | `evaluate.py --background` |
| 6 | **Real people saying "snag clip"** | 20–50 people × ~10 takes, different mics/rooms | friends, Discord, etc. | test set (add as label-1 rows) |

Without #2 the model has only heard TTS and will false-alarm on real audio. Without #5 you're
guessing at your FA rate. Without #6 you don't know how much recall you lose going from TTS to
real voices (it can be 5–20 points). Background audio must **never contain the wake word**.
(If you ship commercially, check each dataset's license.)

---

## 4. Step by step

Run everything from this folder. Use single-line commands; PowerShell continues lines with `` ` ``, not `\`.

```powershell
# 0. once
pip install -r requirements.txt

# 1. prepare (put prepared/ on an SSD)
python prepare.py dataset "D:/snagclip/data/*.parquet" --out prepared/dataset
python prepare.py bank D:/musan/noise D:/musan/music --out prepared/noise
python prepare.py bank D:/RIRS_NOISES/real_rirs_isotropic_noises D:/RIRS_NOISES/simulated_rirs --out prepared/rir --max-seconds 2
python prepare.py bank D:/librispeech D:/podcasts D:/game_audio --out prepared/background
python prepare.py bank D:/eval_audio --out prepared/eval_background

# 2. train (~25 min for the default 30k steps)
python train.py --data prepared/dataset --noise prepared/noise --rir prepared/rir --background prepared/background --out runs/v1

# 3. measure
python evaluate.py --ckpt runs/v1/best.pt --data prepared/dataset --noise prepared/noise --background prepared/eval_background --target-fa 0.1

# 4. mine hard negatives (threshold BELOW the one you'll deploy) and fine-tune
python mine.py --ckpt runs/v1/best.pt --src prepared/background --out prepared/mined --threshold 0.3
python train.py --data prepared/dataset --noise prepared/noise --rir prepared/rir --background prepared/background --mined prepared/mined --init runs/v1/best.pt --out runs/v2 --set steps=15000 lr=1e-3
python evaluate.py --ckpt runs/v2/best.pt --data prepared/dataset --noise prepared/noise --background prepared/eval_background --target-fa 0.1
#    repeat step 4 (v3, v4...) while FA/h keeps dropping and recall holds

# 5. export + try it live
python export.py --ckpt runs/v2/best.pt          # picks up the recommended threshold from evaluate.py
python listen.py --model runs/v2/wakeword.onnx --save-hits hits/
```

Interrupted? `python train.py ... --resume runs/v1/last.pt`.

### What training does

* **Batch mix:** 30% wake word, 30% dataset negatives (distance 0–1 confusables oversampled 2×),
  25% random crops of background audio, 15% mined hard negatives. Shares are redistributed when a source is missing.
* **Labels per 20 ms frame:** the model must fire somewhere in a window from 60 ms before to
  400 ms after the end of "snag clip". Frames before the phrase must stay quiet, and the middle of the phrase is "don't care".
* **Loss:** max-pooling KWS loss. For positives, only the best frame in the window has to fire. For negatives,
  every frame is pushed down, plus an extra penalty on **the loudest frame of each negative clip**,
  which is exactly the frame that would have become a false alarm.
* **Augmentation (on GPU):** real or synthetic reverb; noise / 1–3-talker babble / colored noise at
  −3…25 dB SNR; band-limiting (cheap mics, Bluetooth); random level −45…−15 dBFS; dither; SpecAugment.
* EMA weights; `best.pt` = best val recall at 1 false clip per hour of val negatives.

---

## 5. Reading `evaluate.py`

```
(illustrative numbers)
   thr   bgFA/h valnegFA/h  rec_clean  rec_snr10   rec_snr5   rec_snr0
 0.900    0.050       1.20      0.962      0.941      0.902      0.810
```

* **bgFA/h**: detector events (rising edge above threshold, then 1 s refractory) per hour of streaming
  over your held-out eval audio. **This is the number that predicts real life.**
* **valnegFA/h**: the same idea over dataset negatives. These are packed with confusables, so the number
  is pessimistic; it's used for the threshold only when you pass no `--background`.
* **rec_\***: share of wake-word clips detected, clean and at 10 / 5 / 0 dB SNR.
* It prints the **recommended threshold** (the lowest one that meets `--target-fa`) and the **top confusers**,
  i.e. which negative phrases fire. It saves `best_eval.json` and a miss-rate vs FA/h plot.

Targets to aim for: **≤ 0.1 FA/h (one per 10 h) at ≥ 95% clean recall** is a solid personal-use model.
Commercial assistants aim for roughly one per 24–72 h, usually with a second stage.

---

## 6. The false-alarm playbook

1. **Measure FA per hour on long streaming audio, never clip accuracy.** A model with 99.9% clip
   accuracy can still fire 20 times an hour. `evaluate.py --background` runs the real detector.
2. **Add more hours of real negatives.** Nothing else comes close. Include the exact audio your
   deployment hears: if this is for game streaming, add game soundtracks, voice chat, and other streamers.
3. **Mine hard negatives, 2–4 rounds.** `mine.py` cuts every near-firing out of negative audio.
   Mine at a threshold *below* your deployment threshold: near misses are as useful as hits.
   Never mine from the eval audio, or your FA numbers become meaningless.
4. **Fix specific confusers with data.** If `evaluate.py` lists "snag click" or "snack clip" at the top,
   generate more TTS of those (more voices and speeds) and add them as negatives. Decide now whether
   **"snag clips"**, **"snag clipping"**, **"snag... [pause]... clip"** and **"snag a clip"** should fire, then
   generate them with the matching label. The model can't guess your intent.
5. **Keep the partial phrases.** "snag", "snag it", "clip that", "nice clip" (distance 0) teach the model
   that half the phrase isn't enough. If you generate more data, keep that category big.
6. **Harvest false alarms from real life.** Run `listen.py --save-hits hits/` through a day of normal use.
   Listen to the saved files, move the false ones to `hits/false/`, then:
   `python prepare.py bank hits/false --out prepared/mined_live --append` and fine-tune with
   `--mined prepared/mined prepared/mined_live`. This is the fastest route to near-zero FAs *in your setup*.
7. **Your own speakers.** If the machine plays audio (games, music, TTS), the mic hears it. Add that audio
   as `--background`, or use echo cancellation. If you stream, never feed stream audio (viewer TTS
   donations!) into the detector, only your mic.
8. **Runtime knobs.** Raise the threshold; keep the 1 s refractory; optionally require 2 consecutive
   frames above threshold (a cheap FA cut).
9. **Second-stage verifier (cascade).** When the streaming model fires at a lower threshold, run a
   bigger non-streaming classifier over the last ~2 s of audio before accepting. This often cuts FAs
   several-fold with little recall loss, and your 10 MB budget easily fits it. Build it after the single model is solid.
10. **Don't trust TTS-only validation.** Test on real recordings (data #6) before calling it done.

---

## 7. Deploying

The ONNX takes raw audio, so there is no feature code to port:

| | |
|---|---|
| inputs | `audio` [1, N] float32 in [−1, 1], 16 kHz mono, N = any multiple of 320 (1280 = 80 ms recommended); `audio_cache`, `cache0..cache8` (zeros at start) |
| outputs | `prob` [1, N/320], one score per 20 ms; `*_out` = the next state (feed it back on the next call) |
| metadata | `threshold`, `refractory_sec`, `sample_rate`, `chunk_samples`, `wake_word` |

```python
from listen import WakeWord          # needs numpy + onnxruntime only
ww = WakeWord("runs/v2/wakeword.onnx")
probs, hits = ww.process(chunk_1280_float32)   # hits = [(time_sec, prob), ...]
```

* Latency: the model is trained to fire within 400 ms after the phrase ends, plus the chunk length (80 ms). Measure yours with `listen.py`.
* fp32 is the right default on a PC. The int8 file is 2.4× smaller but *slower* on x86 (dynamic quantization);
  use it for ARM / size limits only, and re-check FA/h with it first.
* Turn off Windows mic "enhancements" or AGC if detections feel inconsistent. `listen.py` shows the live input level.

---

## 8. Tuning knobs (`--set key=value`, full list in `kws/config.py`)

| Symptom | Try |
|---|---|
| train loss stays high, val recall plateaus | `width=224` (~1.6 M params), `steps=60000` |
| too many FAs at good recall | more background + mining first; then `w_negmax=2` |
| misses in noise | more `--noise` data, `snr=(-5.0,20.0)` |
| fires too late | `pos_after=0.3` |
| specific confusers | more of them in the data; `adv_weights={'0':3.0,'1':3.0,'2':1.5}` |
| slow (< 10 it/s) | `--workers 8`, put `prepared/` on an SSD |

---

## 9. Troubleshooting

* **"No label=1 clips"**: the shards with positives aren't prepared yet.
* **Great val numbers, misses live**: TTS → real-voice gap. Record real people; check the input level and
  that the stream opens at 16 kHz (if it errors, try another `--device` from `--list-devices`).
* **Live false alarms on one specific sound**: `--save-hits`, then mine (section 6.6).
* **torchaudio import error**: your torchaudio doesn't match torch 2.8. This project doesn't use it.
  To fix it anyway: `pip install torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129`.

---

## 10. Training on a cloud GPU (Linux)

The dataset isn't in this repo. Upload your parquet files to `data/parquet/` on the cloud machine.

```bash
git clone https://github.com/blocksdevpro/snag-clip-wakeword
cd snag-clip-wakeword
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
mkdir -p data/parquet                                        # upload your parquet files here

# noise (ESC-50, non-commercial), 100 h of training speech, and separate speech for evaluation
cd data
curl -L -o esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip
curl -L -O https://www.openslr.org/resources/12/train-clean-100.tar.gz
curl -L -O https://www.openslr.org/resources/12/dev-clean.tar.gz
python -m zipfile -e esc50.zip .
tar -xf train-clean-100.tar.gz
tar -xf dev-clean.tar.gz
cd ..

python prepare.py dataset data/parquet --out prepared/dataset
python prepare.py bank data/ESC-50-master/audio --out prepared/noise
python prepare.py bank data/LibriSpeech/train-clean-100 --out prepared/background
python prepare.py bank data/LibriSpeech/dev-clean --out prepared/eval_background

python train.py --data prepared/dataset --noise prepared/noise --background prepared/background --out runs/v1
python evaluate.py --ckpt runs/v1/best.pt --data prepared/dataset --noise prepared/noise --background prepared/eval_background
```

Download `runs/v1/` before you shut the machine down. `listen.py` needs a microphone, so run it on your own PC.
