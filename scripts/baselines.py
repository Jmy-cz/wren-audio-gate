"""Per-second scores of the baselines compared in the paper, for one 16 kHz recording.

    python baselines.py recording.wav scores.npz --silero path/to/silero_vad.onnx

  silero   mean Silero VAD frame probability in each second. Its own hysteresis and padding are not used.
           The paper used the 16 kHz ONNX model of Silero VAD v6.3 (https://github.com/snakers4/silero-vad).
  webrtc   share of the 30 ms frames in each second that WebRTC VAD marks as speech, for modes 0 to 3.
  energy   level of each second above a causal noise floor: the 5th percentile of the previous 20 minutes.
  wren     clear-speech probability, with --wren path/to/wren_v3.onnx.

In the paper every score is followed by the same +/- 5 s window (see gate_metric.py).
"""
import argparse

import numpy as np

SR = 16000
CHUNK, CONTEXT = 512, 64


def silero_frame_probs(x, onnx_path):
    """Speech probability for each 32 ms chunk, calling the model the way the official ONNX wrapper does
    (every chunk is preceded by the last 64 samples of the previous one; the state is carried along)."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    n = int(np.ceil(len(x) / CHUNK)) * CHUNK
    x = np.pad(np.asarray(x, np.float32), (0, n - len(x)))
    state = np.zeros((2, 1, 128), np.float32)
    ctx = np.zeros((1, CONTEXT), np.float32)
    sr = np.array(SR, dtype=np.int64)
    out = np.empty(n // CHUNK, np.float32)
    for i in range(0, n, CHUNK):
        inp = np.concatenate([ctx, x[None, i:i + CHUNK]], axis=1)
        p, state = sess.run(None, {"input": inp, "state": state, "sr": sr})
        out[i // CHUNK] = p.reshape(-1)[0]
        ctx = inp[:, -CONTEXT:]
    return out


def silero_mean(x, onnx_path):
    """Mean frame probability in each whole second (31.25 chunks per second)."""
    vp = silero_frame_probs(x, onnx_path)
    return np.array([vp[int(i * 31.25):int((i + 1) * 31.25)].mean() for i in range(len(x) // SR)], np.float32)


def webrtc_fraction(pcm16):
    """pcm16: int16 samples. -> [n_seconds, 4]: share of 30 ms frames marked as speech, for modes 0..3.
    Each second contributes its first 33 frames; the detectors keep their state from one second to the next."""
    import webrtcvad
    vads = [webrtcvad.Vad(m) for m in range(4)]
    out = np.zeros((len(pcm16) // SR, 4), np.float32)
    for i in range(len(out)):
        seg = pcm16[i * SR:(i + 1) * SR]
        frames = [seg[k * 480:(k + 1) * 480].tobytes() for k in range(33)]
        for m in range(4):
            out[i, m] = np.mean([vads[m].is_speech(f, SR) for f in frames])
    return out


def level_db(x):
    """Level of each whole second in dBFS, after removing the mean of that second."""
    n = len(x) // SR
    s = np.asarray(x[:n * SR], np.float64).reshape(n, SR)
    s = s - s.mean(1, keepdims=True)
    return 10 * np.log10(np.maximum((s ** 2).mean(1), 1e-20))


def causal_floor(level, history=1200):
    """5th percentile of the previous `history` seconds. There is no floor during the first minute (-inf)."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.concatenate([np.full(history, np.nan), level])
    with np.errstate(all="ignore"):
        floor = np.nanpercentile(sliding_window_view(pad[:-1], history), 5, axis=1)
    floor[:60] = -np.inf
    return floor


def energy_gate(level):
    """Level above the causal floor. Seconds without a floor get a large score, so they are always kept."""
    with np.errstate(all="ignore"):
        s = level - causal_floor(level)
    return np.where(np.isfinite(s), s, 99.0)


def main():
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--silero", help="path to silero_vad.onnx")
    ap.add_argument("--wren", help="path to a Wren ONNX model")
    a = ap.parse_args()
    pcm, sr = sf.read(a.wav, dtype="int16", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{a.wav}: sample rate is {sr}, expected {SR}")
    pcm = pcm[:, 0]
    x = pcm.astype(np.float32) / 32768
    out = {"webrtc": webrtc_fraction(pcm), "level": level_db(x)}
    out["energy"] = energy_gate(out["level"])
    if a.silero:
        out["silero"] = silero_mean(x, a.silero)
    if a.wren:
        import infer
        out["wren"] = infer.probabilities(infer.load_model(a.wren), x)[:, infer.KEEP_CLASS]
    np.savez(a.out, **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
