"""Calibrate the "clear speech" threshold: synthesise whole utterances (AISHELL, with transcripts) under conditions
ranging from very clear to unclear, compute ESTOI for each (against the clean source), then have Whisper transcribe
it and compute the character error rate (CER). See at what ESTOI Whisper starts to get the transcript wrong, and
set the v3 label thresholds from that.

Conditions reuse the components of mix.py --profile v2: reverberation (DRR), the TV playback effect, background-noise
SNR, a nearby talker interjecting, room noise floor, device self-noise, microphone differences.
Usage: HF_ENDPOINT=https://hf-mirror.com python calib_clarity.py --n 400 [--threads 8]
Output: data/calib/clarity.csv + a binned table on the terminal
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from pystoi import stoi  # noqa: E402

import mix  # noqa: E402
from common import DATA, RAW, SR, log  # noqa: E402

PUNC = re.compile(r"[\s，。！？、,.!?；;：:\"'“”‘’()（）《》\-…·]")


def load_text():
    t = {}
    for line in open(RAW / "aishell" / "transcript" / "aishell_transcript_v0.8.txt", encoding="utf-8"):
        k, _, v = line.strip().partition(" ")
        t[k] = v.replace(" ", "")
    return t


def cer(ref, hyp):
    r, h = list(ref), list(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def make(rng, row, split="test"):
    """Returns (clean source, mixture, conditions)"""
    seg = mix.load(row).astype(np.float32)
    n = len(seg)
    x = np.concatenate([np.zeros(mix.PRE, np.float32), seg])
    fdb = mix.frame_db(seg)
    mask = fdb > max(fdb.max() - 30, -65)
    cond = str(rng.choice(["near", "wearer", "far", "tv"], p=[0.3, 0.15, 0.35, 0.2]))
    meta = {"src": []}
    if cond == "tv":
        x = mix.tv_effect(rng, x)
    drr = {"near": rng.uniform(-2, 12), "wearer": rng.uniform(8, 25), "far": rng.uniform(-12, 4), "tv": rng.uniform(-10, 6)}[cond]
    h, _ = mix.get_rir(rng, split, ["smallroom", "mediumroom"] if cond in ("near", "wearer") else ["mediumroom", "largeroom"], drr)
    y = mix.reverb(x, h)[-n:]
    lvl = {"near": rng.uniform(-50, -24), "wearer": rng.uniform(-38, -14), "far": rng.uniform(-64, -40), "tv": rng.uniform(-62, -36)}[cond]
    y = mix.gain_to(y, mix.active_db(y, mask), lvl)
    snr = None
    if rng.random() < 0.85:
        snr = float(rng.uniform(-10, 30))
        y = mix.add_bg(rng, split, y, lvl, snr, meta)
    if rng.random() < 0.2:
        o, od = mix.other_speech(rng, split, n, meta, far=rng.random() < 0.5)
        y = y + mix.gain_to(o, od, lvl - rng.uniform(0, 15))
    y = y + mix.room_floor(rng, split, n, meta)
    y = mix.mic_sim(rng, y, None, meta)
    return seg, y, {"cond": cond, "lvl": round(float(lvl), 1), "drr": round(float(drr), 1),
                    "snr": "" if snr is None else round(snr, 1), "floor_db": meta["floor"]["db"], "dev_db": meta.get("dev_db", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    mix.init_worker({"seed": a.seed, "dur": 1.0, "out": None, "profile": "v2"})
    text = load_text()
    rows = [r for r in mix.rows_of("speech", "test") if r["attr"].split("/")[-1][:-4] in text and 3.0 <= float(r["dur"]) <= 8.0]
    rng = np.random.default_rng(a.seed)
    from faster_whisper import WhisperModel
    from opencc import OpenCC
    t2s = OpenCC("t2s")
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=a.threads)
    out_dir = DATA / "calib"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    t0 = time.time()
    for k in range(a.n):
        for _ in range(10):
            row = rows[rng.integers(len(rows))]
            try:
                clean, y, c = make(rng, row)
                break
            except RuntimeError:          # occasionally no interjecting speech of sufficient length is found; try another utterance
                continue
        ref_text = text[row["attr"].split("/")[-1][:-4]]
        e_full = stoi(clean, y, SR, extended=True)
        secs = [stoi(clean[i * SR:(i + 1) * SR], y[i * SR:(i + 1) * SR], SR, extended=True) for i in range(len(y) // SR)]
        segs, _ = model.transcribe(y, language="zh", beam_size=5, vad_filter=False, condition_on_previous_text=False,
                                   initial_prompt="以下是普通话的句子。")
        segs = list(segs)
        hyp = PUNC.sub("", t2s.convert("".join(s.text for s in segs)))
        lp = float(np.mean([s.avg_logprob for s in segs])) if segs else -9.0
        c.update({"utt": row["attr"], "estoi": round(float(e_full), 3), "estoi_1s_mean": round(float(np.mean(secs)), 3) if secs else "",
                  "estoi_1s_min": round(float(np.min(secs)), 3) if secs else "", "cer": round(cer(ref_text, hyp), 3), "asr_lp": round(lp, 3),
                  "ref": ref_text, "hyp": hyp[:60]})
        res.append(c)
        if (k + 1) % 50 == 0 or k + 1 == a.n:
            log(f"  {k + 1}/{a.n}  {(time.time() - t0) / (k + 1):.1f}s/utterance")
            with open(out_dir / "clarity.csv", "w", newline="", encoding="utf-8") as fh:   # save as we go
                w = csv.DictWriter(fh, fieldnames=list(res[0]))
                w.writeheader()
                w.writerows(res)
    e = np.array([r["estoi"] for r in res])
    cr = np.array([r["cer"] for r in res])
    lp = np.array([r["asr_lp"] for r in res])
    print(f"\n{'ESTOI range':>12} {'n':>4} {'med CER':>8} {'CER<0.3':>9} {'CER<0.5':>9} {'med conf':>10}")
    for lo, hi in [(-1, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]:
        m = (e >= lo) & (e < hi)
        if m.any():
            print(f"{lo:5.1f}~{hi:<5.1f} {m.sum():6} {np.median(cr[m]):8.2f} {np.mean(cr[m] < 0.3) * 100:8.0f}% {np.mean(cr[m] < 0.5) * 100:8.0f}% {np.median(lp[m]):10.2f}")
    e1 = np.array([r["estoi_1s_mean"] for r in res if r["estoi_1s_mean"] != ""], float)
    ef = np.array([r["estoi"] for r in res if r["estoi_1s_mean"] != ""], float)
    print(f"\ncorrelation between whole-utterance ESTOI and mean per-second ESTOI {np.corrcoef(ef, e1)[0, 1]:.3f}, median of (per-second mean - whole utterance) {np.median(e1 - ef):+.3f}")
    print(f"correlation between ASR confidence and CER {np.corrcoef(lp, cr)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
