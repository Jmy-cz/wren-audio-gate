"""Reference labels for the keep-fraction metric: how many confidently transcribed characters fall in each second.

    python reference_labels.py recording.wav labels.npz

Steps, as in the paper:
  1. Transcribe with Whisper large-v3-turbo through faster-whisper: int8, beam size 5, language zh, a one-sentence
     Mandarin prompt, no conditioning on previous text, word timestamps, and the built-in VAD switched off so that the
     labels do not depend on any detector under test.
  2. Grade every segment. Good: average log-probability >= -0.45 and not junk. Bad: log-probability <= -0.7 or junk.
     Junk: contains a known hallucination phrase, or compression ratio > 2.4, or the same text (4 characters or longer)
     occurs 4 or more times in the session. Everything else is neither.
  3. Assign the characters of good and bad segments to seconds by word midpoints.

The paper transcribed each five-minute file of a session separately and counted repetitions over the whole session;
session_labels() does the same for a list of files.

These labels are a proxy: they measure what one recogniser transcribes confidently, not what a person would call clear.
"""
import json
import sys
from collections import Counter

import numpy as np

SR = 16000
LP_GOOD, LP_BAD = -0.45, -0.7
MAX_COMPRESSION = 2.4
REPEAT_COUNT, REPEAT_MIN_LEN = 4, 4
PROMPT = "以下是普通话的句子。"
# Phrases Whisper tends to produce on Mandarin audio that contains no clear speech (video sign-offs, subtitle credits).
HALLUCINATION_PHRASES = ["点赞", "订阅", "字幕", "志愿者", "李宗盛", "明镜", "栏目", "谢谢观看", "感谢观看", "下集", "请不吝", "打赏", "Amara"]


def transcribe(wav_path, model_name="large-v3-turbo", threads=8):
    """-> (segments, n_seconds). Each segment: {t0, t1, logprob, cr, text, words: [[start, end, word, prob], ...]}."""
    import soundfile as sf
    from faster_whisper import WhisperModel
    x, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{wav_path}: sample rate is {sr}, expected {SR}")
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    segs, _ = model.transcribe(x[:, 0], language="zh", vad_filter=False, beam_size=5, word_timestamps=True,
                               initial_prompt=PROMPT, condition_on_previous_text=False)
    out = []
    for s in segs:
        out.append({"t0": round(s.start, 2), "t1": round(s.end, 2), "logprob": round(s.avg_logprob, 3), "cr": round(s.compression_ratio, 2),
                    "text": s.text.strip(), "words": [[round(w.start, 2), round(w.end, 2), w.word, round(w.probability, 3)] for w in (s.words or [])]})
    return out, len(x) // SR


def norm(text):
    return "".join(c for c in text if c.isalnum())


def grade(seg, repeats, lp_good=LP_GOOD, lp_bad=LP_BAD):
    """-> "good", "bad" or "mid". `repeats` counts the normalised text of every segment in the session."""
    t = norm(seg["text"])
    junk = (any(k in seg["text"] for k in HALLUCINATION_PHRASES) or seg["cr"] > MAX_COMPRESSION
            or (repeats[t] >= REPEAT_COUNT and len(t) >= REPEAT_MIN_LEN))
    if seg["logprob"] >= lp_good and not junk:
        return "good"
    if seg["logprob"] <= lp_bad or junk:
        return "bad"
    return "mid"


def session_labels(files, lp_good=LP_GOOD, lp_bad=LP_BAD):
    """files: list of (segments, n_seconds), one entry per file of the session, in order.

    -> good, bad, mid: character counts per second over the whole session.
    """
    repeats = Counter(norm(s["text"]) for segs, _ in files for s in segs)
    parts = []
    for segs, n in files:
        arr = {"good": np.zeros(n), "bad": np.zeros(n), "mid": np.zeros(n)}
        for s in segs:
            a = arr[grade(s, repeats, lp_good, lp_bad)]
            for w0, w1, word, _ in s.get("words", []):
                i = int((w0 + w1) / 2)
                if 0 <= i < n:
                    a[i] += len(norm(word))
        parts.append(arr)
    return tuple(np.concatenate([p[k] for p in parts]) if parts else np.zeros(0) for k in ("good", "bad", "mid"))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.split("\n")[2].strip())
    segs, n = transcribe(sys.argv[1])
    good, bad, mid = session_labels([(segs, n)])
    np.savez(sys.argv[2], good=good, bad=bad, mid=mid)
    with open(sys.argv[2] + ".segments.jsonl", "w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{n} s, {len(segs)} segments, good characters {int(good.sum())}, bad {int(bad.sum())}, neither {int(mid.sum())}")


if __name__ == "__main__":
    main()
