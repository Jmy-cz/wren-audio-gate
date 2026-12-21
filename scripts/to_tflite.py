"""Wren → int8 TFLite (for TFLite Micro) + C headers. Run it in an environment that has tensorflow installed.

Steps: build a Keras replica of the DS-CNN in train.py (BN already folded into the convolutions by pt2npz.py) → parity check of the float outputs against the original ONNX
     → full int8 quantisation → compare int8 and float keep/drop on a validation set → write
       <out>/wren_v3.tflite, wren_model_data.h (model bytes), wren_frontend_tables.h (window, mel, normalisation constants, quantisation parameters)
Model input = normalised logmel [1,49,40,1] int8; the normalisation (x-mean)/std and the quantisation are done in C.

Two inputs have to be supplied; the files used for the released model contain features of private device recordings and are not in the repository:
  --calib  npz with X [N,49,40], raw log-mel patches that set the activation ranges. The released model used 3,000 patches:
           half from the synthetic training set, half from unlabelled device recordings.
  --val    npz with X [N,49,40], label [N] (keep_clear / drop_unclear / drop_quiet / drop_noise) and logits [N,5], the outputs of the
           float ONNX model for X. The released model was checked on labelled seconds of device recordings.
Usage: python to_tflite.py --weights weights.npz --calib calib.npz --val val.npz --out deploy
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 16000, 512, 320, 40, 50.0, 8000.0


def mel_matrix():
    """Identical to features.py, character for character."""
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)  # noqa: E731
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)  # noqa: E731
    bins = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    w = np.zeros((len(bins), N_MELS), np.float32)
    for m in range(N_MELS):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        w[:, m] = np.maximum(0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
    return w


def build(W):
    L = tf.keras.layers
    inp = tf.keras.Input((49, 40, 1), batch_size=1)
    x = L.ZeroPadding2D(((5, 5), (1, 1)))(inp)
    c = L.Conv2D(W["c0_w"].shape[-1], (10, 4), strides=2, padding="valid", activation="relu")
    x = c(x)
    c.set_weights([W["c0_w"], W["c0_b"]])
    for i in range(int(W["n_blocks"])):
        d = L.DepthwiseConv2D(3, padding="same", activation="relu")
        x = d(x)
        d.set_weights([W[f"dw{i}_w"], W[f"dw{i}_b"]])
        p = L.Conv2D(W[f"pw{i}_w"].shape[-1], 1, activation="relu")
        x = p(x)
        p.set_weights([W[f"pw{i}_w"], W[f"pw{i}_b"]])
    x = L.GlobalAveragePooling2D()(x)
    f = L.Dense(W["fc_b"].shape[0])
    out = f(x)
    f.set_weights([W["fc_w"], W["fc_b"]])
    return tf.keras.Model(inp, out)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def c_array(name, data, typ, per_line=16, fmt="{}"):
    vals = [fmt.format(v) for v in np.asarray(data).reshape(-1)]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    return f"static const {typ} {name}[{len(vals)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="wren_v3")
    a = ap.parse_args()
    out = Path(a.out)
    W = dict(np.load(a.weights))
    mean, std = W["mean"], W["std"]
    norm = lambda X: ((X - mean) / std)[..., None].astype(np.float32)  # noqa: E731
    model = build(W)

    v = np.load(a.val)
    Xv, lab, z_onnx = norm(v["X"]), v["label"], v["logits"]
    z_keras = np.concatenate([model(Xv[i:i + 256], training=False).numpy() for i in range(0, len(Xv), 256)])
    print(f"Keras replica vs original ONNX: max logit difference {np.abs(z_keras - z_onnx).max():.2e}")

    cal = norm(np.load(a.calib)["X"])

    def rep():
        for i in range(len(cal)):
            yield [cal[i:i + 1]]

    cv = tf.lite.TFLiteConverter.from_keras_model(model)
    cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = rep
    cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    cv.inference_input_type = tf.int8
    cv.inference_output_type = tf.int8
    tfl = cv.convert()
    (out / f"{a.name}.tflite").write_bytes(tfl)

    it = tf.lite.Interpreter(model_content=tfl)
    it.allocate_tensors()
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = di["quantization"]
    so, zo = do["quantization"]
    ops = sorted({o["op_name"] for o in it._get_ops_details()})
    z8 = np.zeros_like(z_onnx)
    for i in range(len(Xv)):
        q = np.clip(np.round(Xv[i:i + 1] / si) + zi, -128, 127).astype(np.int8)
        it.set_tensor(di["index"], q)
        it.invoke()
        z8[i] = (it.get_tensor(do["index"]).astype(np.float32) - zo) * so
    pf, p8 = softmax(z_onnx), softmax(z8)
    print(f"int8 model {len(tfl) / 1024:.1f} KB, ops {ops}")
    print(f"input quantisation scale {si:.5f} zp {zi}; output scale {so:.5f} zp {zo}")
    print(f"int8 vs float: argmax agreement {np.mean(pf.argmax(1) == p8.argmax(1)) * 100:.1f}%, mean 'clear speech' probability difference {np.abs(pf[:, 4] - p8[:, 4]).mean():.4f}")
    for lb in ["keep_clear", "drop_unclear", "drop_quiet", "drop_noise"]:
        m = lab == lb
        print(f"  {lb:13} {m.sum():5} s  kept (≥0.5) float {np.mean(pf[m, 4] >= 0.5) * 100:5.1f}%  int8 {np.mean(p8[m, 4] >= 0.5) * 100:5.1f}%")
    np.savez(out / f"{a.name}_val_int8.npz", logits_int8=z8)

    # ---- C headers
    b = np.frombuffer(tfl, np.uint8)
    (out / "wren_model_data.h").write_text(
        f"// {a.name}.tflite, {len(b)} bytes; generated by to_tflite.py, do not edit\n#pragma once\n#include <stdint.h>\n"
        f"#define WREN_MODEL_LEN {len(b)}\n"
        + c_array("wren_model_data", b, "uint8_t __attribute__((aligned(16)))", 20, "0x{:02x}"), encoding="utf-8")
    M = mel_matrix()                                   # [257, 40]
    start = np.array([int(np.nonzero(M[:, m])[0][0]) for m in range(N_MELS)], np.int32)
    length = np.array([int(np.nonzero(M[:, m])[0][-1]) - s + 1 for m, s in enumerate(start)], np.int32)
    wts = np.concatenate([M[s:s + n, m] for m, (s, n) in enumerate(zip(start, length))])
    off = np.concatenate([[0], np.cumsum(length)[:-1]]).astype(np.int32)
    labels = '"silence", "noise", "music", "unclear_speech", "clear_speech"'
    txt = (f"// Wren front-end constants, identical to features.py; generated by to_tflite.py, do not edit\n#pragma once\n#include <stdint.h>\n"
           f"#define WREN_N_FFT {N_FFT}\n#define WREN_HOP {HOP}\n#define WREN_N_MELS {N_MELS}\n#define WREN_N_FRAMES 49\n"
           f"#define WREN_N_CLASSES {W['fc_b'].shape[0]}\n#define WREN_KEEP_CLASS 4\n"
           f"static const char *const wren_labels[] = {{{labels}}};\n"
           f"#define WREN_IN_SCALE {si:.9e}f\n#define WREN_IN_ZP {zi}\n#define WREN_OUT_SCALE {so:.9e}f\n#define WREN_OUT_ZP {zo}\n"
           + c_array("wren_window", np.hanning(N_FFT).astype(np.float32), "float", 8, "{:.9e}f")
           + c_array("wren_mel_start", start, "int16_t", 20)
           + c_array("wren_mel_len", length, "int16_t", 20)
           + c_array("wren_mel_off", off, "int16_t", 20)
           + c_array("wren_mel_w", wts, "float", 8, "{:.9e}f")
           + c_array("wren_mean", mean, "float", 8, "{:.9e}f")
           + c_array("wren_inv_std", 1.0 / std, "float", 8, "{:.9e}f"))
    (out / "wren_frontend_tables.h").write_text(txt, encoding="utf-8")
    print(f"wrote {out / (a.name + '.tflite')}, wren_model_data.h, wren_frontend_tables.h ({len(wts)} mel weights)")


if __name__ == "__main__":
    main()
