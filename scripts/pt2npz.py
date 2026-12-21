"""Convert the model.pt (state_dict) saved by train.py to npz and fold batch norm into the preceding convolution, for to_tflite.py (its environment has no torch).
Usage: python pt2npz.py <model.pt> <out.npz>
Output keys: mean[40], std[40], c0_w[10,4,1,64] c0_b[64], per block dw{i}_w[3,3,64,1] dw{i}_b, pw{i}_w[1,1,64,64] pw{i}_b, fc_w[64,K] fc_b[K]
(kernels are already in TF layout: HWIO, or HW C 1 for depthwise convolutions)
"""
import sys

import numpy as np
import torch


def fold(sd, conv, bn, eps=1e-5):
    w = sd[f"{conv}.weight"].numpy().astype(np.float64)          # [out, in/groups, kh, kw]
    g, b = sd[f"{bn}.weight"].numpy(), sd[f"{bn}.bias"].numpy()
    m, v = sd[f"{bn}.running_mean"].numpy(), sd[f"{bn}.running_var"].numpy()
    s = g / np.sqrt(v + eps)
    return w * s[:, None, None, None], b - m * s


def main():
    sd = torch.load(sys.argv[1], map_location="cpu")
    out = {"mean": sd["mean"].numpy().reshape(-1), "std": sd["std"].numpy().reshape(-1)}
    w, b = fold(sd, "body.0", "body.1")
    out["c0_w"], out["c0_b"] = w.transpose(2, 3, 1, 0), b                    # → [kh, kw, in, out]
    n_blocks = (max(int(k.split(".")[1]) for k in sd if k.startswith("body.")) - 1) // 6   # index of the last BN = 6n+1
    for i in range(n_blocks):
        j = 3 + 6 * i
        w, b = fold(sd, f"body.{j}", f"body.{j + 1}")                         # [C, 1, 3, 3]
        out[f"dw{i}_w"], out[f"dw{i}_b"] = w.transpose(2, 3, 0, 1), b         # → [3, 3, C, 1]
        w, b = fold(sd, f"body.{j + 3}", f"body.{j + 4}")                     # [C, C, 1, 1]
        out[f"pw{i}_w"], out[f"pw{i}_b"] = w.transpose(2, 3, 1, 0), b
    fc = [k for k in sd if k.startswith("head.") and k.endswith(".weight")][0]
    out["fc_w"], out["fc_b"] = sd[fc].numpy().T, sd[fc.replace("weight", "bias")].numpy()
    np.savez(sys.argv[2], **{k: np.asarray(v, np.float32) for k, v in out.items()}, n_blocks=n_blocks)
    print(f"{n_blocks} blocks, {out['fc_b'].shape[0]} classes, {sum(np.asarray(v).size for k, v in out.items() if k not in ('mean', 'std'))} parameters in total")


if __name__ == "__main__":
    main()
