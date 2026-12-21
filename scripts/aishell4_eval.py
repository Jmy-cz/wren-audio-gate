"""Second test on public data: the AISHELL-4 test set (CC BY-SA 4.0, Mandarin meetings, 8-mic far field, human transcripts with timestamps), first microphone channel only.
Labels come from the human transcripts (not Whisper): characters per second = the characters of each speaker segment spread over its seconds in proportion to duration. Evaluation only, no training.
Usage: python aishell4_eval.py scores | eval

Expects the test set unpacked at $NF_DATA/public/aishell4/test (wav/*.flac and TextGrid/*.TextGrid) and silero_vad.onnx in
third_party/silero_vad/ (see the README). Scores models/wren_v3.onnx; set WREN_MODEL to the path of another ONNX model to score that instead."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import re  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402

ROOT = DATA / "public" / "aishell4" / "test"
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "wren_v3.onnx"
MODEL = Path(os.environ.get("WREN_MODEL", DEFAULT_MODEL))
OUT = DATA / "public" / "aishell4" / ("scores.npz" if "WREN_MODEL" not in os.environ else f"scores_{MODEL.stem}.npz")


def textgrid(p, n):
    """→ characters per second [n], fraction of each second with someone speaking [n] (overlapping speakers count once)."""
    t = open(p, encoding="utf-8", errors="ignore").read()
    ch = np.zeros(n)
    act = np.zeros(n * 100, bool)
    for a, b, s in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"\s*\n', t):
        a, b = float(a), float(b)
        c = sum(1 for x in s if "\u4e00" <= x <= "\u9fff" or x.isalnum())
        if not c or b <= a:
            continue
        act[int(a * 100):int(b * 100)] = True
        for i in range(int(a), min(int(b) + 1, n)):
            ch[i] += c * max(0.0, min(b, i + 1) - max(a, i)) / (b - a)
    return ch, act.reshape(n, 100).mean(1)


def one(f):
    import onnxruntime as ort
    import soundfile as sf
    import webrtcvad
    import check_pools
    from features import logmel
    check_pools.init()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    w = ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])
    nm = w.get_inputs()[0].name
    x = sf.read(str(f), dtype="float32", always_2d=True)[0][:, 0]
    n = len(x) // 16000
    x = x[:n * 16000]
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    ch, act = textgrid(ROOT / "TextGrid" / (f.stem + ".TextGrid"), n)
    X = np.stack([logmel(x[i * 16000:(i + 1) * 16000]) for i in range(n)])
    vp = check_pools.vad_probs(x)
    sil = np.array([[(vp[int(i * 31.25):int((i + 1) * 31.25)] > 0.5).mean(), vp[int(i * 31.25):int((i + 1) * 31.25)].mean()] for i in range(n)])
    W = np.zeros((n, 4), np.float32)
    for m in range(4):
        v = webrtcvad.Vad(m)
        for i in range(n):
            s = pcm[i * 16000:(i + 1) * 16000]
            W[i, m] = np.mean([v.is_speech(s[k * 480:(k + 1) * 480].tobytes(), 16000) for k in range(33)])
    P = {}
    for g in (-10, 0, 10, 20):                               # overall gain (dB): the meeting microphones and the watch microphone differ in sensitivity
        z = np.concatenate([w.run(None, {nm: (X[i:i + 1] + g * np.log(10) / 10).astype(np.float32)})[0] for i in range(n)])
        e = np.exp(z - z.max(1, keepdims=True))
        P[g] = (e / e.sum(1, keepdims=True)).astype(np.float32)
    lvl = 10 * np.log10(np.maximum((x.reshape(n, 16000).astype(np.float64) ** 2).mean(1), 1e-20))
    return f.stem, ch, act, sil, W, P, lvl


def scores():
    fs = sorted((ROOT / "wav").glob("*.flac"))
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, fs))
    d = {"fname": np.concatenate([[r[0]] * len(r[1]) for r in res]), "ch": np.concatenate([r[1] for r in res]), "act": np.concatenate([r[2] for r in res]),
         "sil": np.concatenate([r[3] for r in res]), "webrtc": np.concatenate([r[4] for r in res]), "lvl": np.concatenate([r[6] for r in res])}
    for g in res[0][5]:
        d[f"wren_{g}"] = np.concatenate([r[5][g] for r in res])
    np.savez(OUT, **d)
    print(f"{len(fs)} files, {len(d['ch']) / 3600:.1f} hours")


def auc(s, y):
    """Area under the ROC curve of score s for the boolean labels y (rank formula)."""
    r = np.argsort(np.argsort(s)) + 1.0
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def evaluate():
    from baselines import causal_floor
    from gate_metric import keep_fraction
    z = np.load(OUT)
    ch, act, lvl = z["ch"], z["act"], z["lvl"]
    n = len(ch)
    sp, ns = act >= 0.5, act == 0
    print(f"AISHELL-4 test set: {n / 3600:.1f} hours, {len(set(z['fname']))} meetings, {int(ch.sum())} human-transcribed characters")
    print(f"seconds with speech at least half the time {sp.mean() * 100:.1f}%, seconds with no speech at all {ns.mean() * 100:.1f}%; median level: speech seconds {np.median(lvl[sp]):.1f} dB, no-speech seconds {np.median(lvl[ns]):.1f} dB")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # the first second of each file has no history, which numpy reports as an all-NaN slice
        fl = np.concatenate([causal_floor(lvl[z["fname"] == f]) for f in sorted(set(z["fname"]))])     # files are sorted by name, the same order as the concatenation
    M = {"Silero (frame share)": z["sil"][:, 0], "Silero (mean prob)": z["sil"][:, 1]}
    for g in (-10, 0, 10, 20):
        M[f"Wren clear {g:+d}dB"] = z[f"wren_{g}"][:, 4]
        M[f"Wren speech {g:+d}dB"] = z[f"wren_{g}"][:, 3] + z[f"wren_{g}"][:, 4]
    for m in (2, 3):
        M[f"WebRTC mode {m}"] = z["webrtc"][:, m]
    M["Energy gate"] = np.where(np.isfinite(lvl - fl), lvl - fl, 99.0)
    print(f"\n{'method':20} {'AUC speech/no-speech':>20} | no window: share kept to retain 90/95/98% of characters | threshold 0.5 (no window): kept / characters retained / no-speech seconds kept")
    for k, s in M.items():
        nd = keep_fraction([s], [ch], w=0)["keep"]
        thr = 3.0 if k == "Energy gate" else 0.5          # the energy gate keeps a second that is at least 3 dB above the noise floor
        kp = s >= thr
        print(f"{k:20} {auc(s[sp | ns].astype(float), sp[sp | ns]):20.3f} | " + " / ".join(f"{v:5.1f}%" for v in nd)
              + f" | {kp.mean() * 100:5.1f}% / {ch[kp].sum() / ch.sum() * 100:5.1f}% / {kp[ns].mean() * 100:5.1f}%")
    print(f"every second that has characters: {(ch > 0).mean() * 100:.1f}% of the audio")
    room = np.array([str(f)[0] for f in z["fname"]])       # file names start with L, M or S: large, medium or small room
    print("\ncharacters retained at threshold 0.5 by room size (small / medium / large):")
    for k in ("Silero (mean prob)", "Wren clear +0dB"):
        kp = M[k] >= 0.5
        print(f"{k:20} " + " / ".join(f"{ch[kp & (room == r)].sum() / ch[room == r].sum() * 100:5.1f}%" for r in "SML"))


if __name__ == "__main__":
    scores() if sys.argv[1] == "scores" else evaluate()
