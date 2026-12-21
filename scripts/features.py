"""Feature definition + batch precomputation.

This definition has to be reproduced bit-exactly on the watch and other microcontrollers, so it is kept deliberately simple:
  input    1 s of 16 kHz mono, int16 / 32768 → float
  framing  frame length 512 (32 ms), hop 320 (20 ms), 49 frames, no padding
  window   np.hanning(512)
  spectrum rfft(512) → 257 power values |X|^2
  mel      40 triangular filters, HTK mel scale, 50–8000 Hz (weights in mel_matrix(), can be exported directly as a C array)
  log      ln(mel energy + 1e-8)
  No per-clip normalisation: the global mean/variance normalisation sits in the first layer of the model (fixed constants), which keeps absolute level as a cue.

Usage (precompute the whole dataset):
  python features.py --version v1 --workers 8
Output data/feat/<version>/<split>.npz: X[N,49,40] float16, y, keep, rms_db, peak_db
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import DATA, MIX, SR, log, read_csv  # noqa: E402

N_FFT = 512
HOP = 320
N_MELS = 40
FMIN, FMAX = 50.0, 8000.0
EPS = 1e-8
N_FRAMES = 1 + (SR - N_FFT) // HOP  # 49
WINDOW = np.hanning(N_FFT).astype(np.float32)


def hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel2hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_matrix():
    """[257, 40] triangular filter weights."""
    bins = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    w = np.zeros((len(bins), N_MELS), np.float32)
    for m in range(N_MELS):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (bins - lo) / (c - lo)
        down = (hi - bins) / (hi - c)
        w[:, m] = np.maximum(0, np.minimum(up, down))
    return w


MEL = mel_matrix()


def logmel(x):
    """x: float32[16000] → float32[49, 40]"""
    x = np.asarray(x, np.float32)
    if len(x) < SR:
        x = np.pad(x, (0, SR - len(x)))
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(N_FRAMES)[:, None]
    frames = x[idx] * WINDOW
    pw = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    return np.log(pw.astype(np.float32) @ MEL + EPS).astype(np.float32)


def one(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    assert sr == SR
    peak = 20 * np.log10(np.abs(x).max() + 1e-9)
    return logmel(x[:SR]), float(peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    src = MIX / args.version
    out = DATA / "feat" / args.version
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "mel_matrix.npy", MEL)
    for split in ("train", "val", "test"):
        rows = read_csv(src / f"{split}.csv")
        paths = [str(src / r["file"]) for r in rows]
        X = np.zeros((len(rows), N_FRAMES, N_MELS), np.float16)
        peak = np.zeros(len(rows), np.float32)
        with ProcessPoolExecutor(args.workers) as ex:
            for i, (f, p) in enumerate(ex.map(one, paths, chunksize=128)):
                X[i] = f
                peak[i] = p
        np.savez(out / f"{split}.npz", X=X,
                 y=np.array([int(r["label_id"]) for r in rows], np.int64),
                 keep=np.array([int(r["keep"]) for r in rows], np.int64),
                 rms_db=np.array([float(r["rms_db"]) for r in rows], np.float32),
                 peak_db=peak)
        log(f"{split}: {X.shape}, feature range {float(X.min()):.1f} ~ {float(X.max()):.1f}")


if __name__ == "__main__":
    main()
