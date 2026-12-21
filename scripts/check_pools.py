"""Data check: scan the noise pool with Silero VAD (MIT) and find files that have someone talking in them.

An FSD50K label means "this sound is present"; it does not guarantee "no other sound is present", so speech in
the background may be unlabelled. If such files get into the noise class, they teach the model to drop speech
as noise, which is the worst error for this product.

Usage: python check_pools.py --pool noise --workers 8
Output: pools/check_<pool>.csv (per file: seconds of speech / ratio / longest continuous run)
        pools/exclude_<pool>.txt (attr list of files judged to contain speech, to be excluded; read by build_pools.py)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import DATA, POOLS, SR, THIRD, log, read_csv, to_16k_mono, write_csv  # noqa: E402

CHUNK, CTX = 512, 64
SESS = None


def init():
    global SESS
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    SESS = ort.InferenceSession(str(THIRD / "silero_vad" / "silero_vad.onnx"), so,
                                providers=["CPUExecutionProvider"])


def vad_probs(x):
    """Speech probability for every 32 ms (called the same way as the official silero OnnxWrapper: 64 context samples are prepended to each chunk)."""
    n = int(np.ceil(len(x) / CHUNK)) * CHUNK
    x = np.pad(x.astype(np.float32), (0, n - len(x)))
    state = np.zeros((2, 1, 128), np.float32)
    ctx = np.zeros((1, CTX), np.float32)
    sr = np.array(SR, dtype=np.int64)
    out = np.empty(n // CHUNK, np.float32)
    for i in range(0, n, CHUNK):
        inp = np.concatenate([ctx, x[None, i:i + CHUNK]], axis=1)
        p, state = SESS.run(None, {"input": inp, "state": state, "sr": sr})
        out[i // CHUNK] = p.reshape(-1)[0]
        ctx = inp[:, -CTX:]
    return out


def longest_run(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def one(row):
    try:
        x, sr = sf.read(str(DATA / row["path"]), dtype="float32", always_2d=False)
        x = to_16k_mono(x, sr)
        if np.abs(x).max() > 0:
            x = x / np.abs(x).max() * 0.5  # only whether speech is present matters, not the volume
        p = vad_probs(x)
    except Exception as e:  # noqa: BLE001
        return {**row, "speech_sec": "", "ratio": "", "longest_sec": "", "err": repr(e)[:80]}
    sp = p > 0.5
    fsec = CHUNK / SR
    return {**row, "speech_sec": f"{sp.sum() * fsec:.2f}", "ratio": f"{sp.mean():.3f}",
            "longest_sec": f"{longest_run(sp) * fsec:.2f}", "err": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="noise")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-longest", type=float, default=0.5, help="judged to contain speech only if the longest continuous speech run is ≥ this many seconds")
    ap.add_argument("--skip-groups", default="wind", help="groups that need no check (synthetic wind noise)")
    ap.add_argument("--files", nargs="*", help="check only these files (for debugging; paths relative to DATA)")
    args = ap.parse_args()

    if args.files:
        rows = [{"path": f, "group": "debug", "attr": f, "extra": ""} for f in args.files]
    else:
        skip = set(args.skip_groups.split(",")) if args.skip_groups else set()
        rows = [r for r in read_csv(POOLS / f"{args.pool}.csv") if r["group"] not in skip]
    log(f"checking {args.pool}: {len(rows)} files")
    res = []
    with ProcessPoolExecutor(args.workers, initializer=init) as ex:
        for i, r in enumerate(ex.map(one, rows, chunksize=16), 1):
            res.append(r)
            if i % 5000 == 0:
                log(f"  {i}/{len(rows)}")
    if args.files:
        for r in res:
            print(r["path"], r["speech_sec"], r["ratio"], r["longest_sec"], r["err"])
        return

    flagged = [r for r in res if r["longest_sec"] and float(r["longest_sec"]) >= args.min_longest]
    errs = [r for r in res if r["err"]]
    fields = list(rows[0].keys()) + ["speech_sec", "ratio", "longest_sec", "err"]
    write_csv(POOLS / f"check_{args.pool}.csv", res, fields)
    (POOLS / f"exclude_{args.pool}.txt").write_text("\n".join(r["attr"] for r in flagged) + "\n", encoding="utf-8")

    by_group = Counter(r["group"] for r in res)
    fl_group = Counter(r["group"] for r in flagged)
    log(f"judged to contain speech: {len(flagged)}/{len(res)} ({100 * len(flagged) / max(1, len(res)):.1f}%), failed to read: {len(errs)}")
    for g in by_group:
        log(f"    {g:14s} {fl_group[g]:5d}/{by_group[g]}")
    lab = Counter()
    lab_all = Counter()
    for r in res:
        for l in r.get("extra", "").split(","):
            if l:
                lab_all[l] += 1
    for r in flagged:
        for l in r.get("extra", "").split(","):
            if l:
                lab[l] += 1
    log("most common FSD50K labels among files judged to contain speech (share flagged):")
    for l, c in lab.most_common(25):
        log(f"    {l:40s} {c:5d}  ({100 * c / lab_all[l]:.0f}% of {lab_all[l]})")


if __name__ == "__main__":
    main()
