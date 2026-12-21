"""Run Wren on a recording and print which seconds it would keep.

    python infer.py recording.wav
    python infer.py recording.wav --model ../models/wren_v3_tiny.onnx --threshold 0.4 --window 5
    python infer.py recording.wav --smooth 3 --window 0

The recording must be 16 kHz; the first channel is used. Needs numpy, soundfile and onnxruntime.
The front end below is the same computation as features.py and firmware/wren_frontend.c:
512-sample Hann frames, 320-sample hop, 40 HTK-mel bands from 50 to 8000 Hz, natural log.
The model normalises its input itself, so the log-mel patch is passed in raw.
"""
import argparse
from pathlib import Path

import numpy as np

SR = 16000
N_FFT, HOP, N_MELS = 512, 320, 40
FMIN, FMAX, EPS = 50.0, 8000.0, 1e-8
N_FRAMES = 1 + (SR - N_FFT) // HOP  # 49
LABELS = ("silence", "noise", "music", "unclear_speech", "clear_speech")
KEEP_CLASS = 4


def mel_matrix():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    bins = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    w = np.zeros((len(bins), N_MELS), np.float32)
    for m in range(N_MELS):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        w[:, m] = np.maximum(0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
    return w


MEL = mel_matrix()
WINDOW = np.hanning(N_FFT).astype(np.float32)


def logmel(x):
    """float32[16000] in -1..1 -> float32[49, 40]"""
    x = np.asarray(x, np.float32)
    if len(x) < SR:
        x = np.pad(x, (0, SR - len(x)))
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(N_FRAMES)[:, None]
    pw = np.abs(np.fft.rfft(x[idx] * WINDOW, n=N_FFT, axis=1)) ** 2
    return np.log(pw.astype(np.float32) @ MEL + EPS).astype(np.float32)


def load_model(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def probabilities(session, x):
    """x: float32 samples at 16 kHz -> [n_seconds, 5] class probabilities, one row per whole second."""
    name = session.get_inputs()[0].name
    out = np.zeros((len(x) // SR, len(LABELS)), np.float32)
    for i in range(len(out)):
        z = session.run(None, {name: logmel(x[i * SR:(i + 1) * SR])[None]})[0][0]
        e = np.exp(z - z.max())
        out[i] = e / e.sum()
    return out


def decide(score, threshold=0.5, window=5, smooth=0):
    """Keep a second if the (optionally smoothed) score within +/- window seconds reaches the threshold."""
    s = np.asarray(score, np.float64)
    if smooth > 1:      # centred mean, zero-padded at the ends
        s = np.convolve(np.concatenate([np.zeros(smooth // 2), s, np.zeros(smooth - 1 - smooth // 2)]), np.ones(smooth) / smooth, mode="valid")
    fired = s >= threshold
    if window == 0:
        return fired
    pad = np.concatenate([np.zeros(window, bool), fired, np.zeros(window, bool)])
    return np.lib.stride_tricks.sliding_window_view(pad, 2 * window + 1).any(1)


def main():
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent.parent / "models" / "wren_v3.onnx"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=5, help="seconds of context kept on each side of a kept second")
    ap.add_argument("--smooth", type=int, default=0, help="average the score over this many seconds first (0 = off)")
    ap.add_argument("--quiet", action="store_true", help="print the summary only")
    a = ap.parse_args()
    x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{a.wav}: sample rate is {sr}, expected {SR}")
    p = probabilities(load_model(a.model), x[:, 0])
    keep = decide(p[:, KEEP_CLASS], a.threshold, a.window, a.smooth)
    if not a.quiet:
        print("sec  " + "  ".join(f"{n[:7]:>7}" for n in LABELS) + "  kept")
        for i, row in enumerate(p):
            print(f"{i:4d} " + "  ".join(f"{v:7.3f}" for v in row) + ("  yes" if keep[i] else "  -"))
    print(f"{len(p)} s scored, {int((p[:, KEEP_CLASS] >= a.threshold).sum())} s at or above {a.threshold}, {int(keep.sum())} s kept ({keep.mean() * 100:.1f}%)" if len(p) else "less than one second of audio")


if __name__ == "__main__":
    main()
