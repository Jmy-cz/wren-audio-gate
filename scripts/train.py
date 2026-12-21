"""Train the small on-device noise-recognition model (DS-CNN), evaluate it, export ONNX and try int8 quantisation.

Usage: python train.py --feat v1 --size small --epochs 30 --procs 8
Output data/runs/<feat>_<size>/: model.pt, model.onnx, model_int8.onnx, report.json, report.md, curve.csv

Evaluation metrics (the two numbers that matter most for this product):
  miss rate       = share of clips that should be kept (wearer / nearby other speaker) but are judged drop: information is lost
  false-keep rate = share of clips that should be dropped (silence / noise / music / far speech) but are judged keep: costs power and data
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import DATA, MIX, log, read_csv
from features import EPS, N_FRAMES, N_MELS

LABELS = ["silence", "noise", "music", "far_speech", "near_other", "wearer"]
CN = {"silence": "silence", "noise": "noise", "music": "music", "far_speech": "far speech",
      "near_other": "nearby other speaker", "wearer": "wearer"}
KEEP_IDS = [4, 5]


def merge_near():
    """--merge-near: do not distinguish "wearer" from "nearby other speaker"; merge them into one class, "near speech" (keep/drop depends only on whether there is speech nearby).
    Child processes started by mp.spawn re-import this module, so each process calls this once in run()."""
    global LABELS, KEEP_IDS
    LABELS = ["silence", "noise", "music", "far_speech", "near_speech"]
    CN["near_speech"] = "near speech"
    KEEP_IDS = [4]


def labels_from_mix(feat):
    """If the classes in the synthetic data's summary.json differ from v1 (v3: unclear / clear speech), use those."""
    global LABELS, KEEP_IDS
    p = MIX / feat / "summary.json"
    if not p.exists():
        return
    sm = json.loads(p.read_text(encoding="utf-8"))
    if sm.get("labels") and sm["labels"] != LABELS:
        LABELS = list(sm["labels"])
        KEEP_IDS = [LABELS.index(k) for k in sm["keep"]]
        CN.update({"unclear_speech": "unclear speech", "clear_speech": "clear speech"})


def merge_y(d):
    d["y"] = np.where(d["y"] == 5, 4, d["y"]).astype(d["y"].dtype)
    return d
SIZES = {"tiny": (32, 3), "small": (64, 4), "medium": (128, 5)}


class Net(nn.Module):
    """DS-CNN: one ordinary convolution + several depthwise-separable blocks + global average pooling + fully connected layer.
    The first step is a fixed global normalisation (mean / standard deviation of each mel band over the training set), not per-clip normalisation."""

    def __init__(self, mean, std, width, blocks, n_cls=6):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, 1, -1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, 1, -1))
        layers = [nn.Conv2d(1, width, (10, 4), stride=2, padding=(5, 1), bias=False),
                  nn.BatchNorm2d(width), nn.ReLU()]
        for _ in range(blocks):
            layers += [nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                       nn.Conv2d(width, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(width, n_cls))

    def forward(self, x):  # x: [B, 49, 40] raw log-mel
        x = (x.unsqueeze(1) - self.mean) / self.std
        return self.head(self.body(x))


def count_macs(model):
    macs = []

    def conv_hook(m, i, o):
        macs.append(o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1])

    def lin_hook(m, i, o):
        macs.append(m.in_features * m.out_features)

    hs = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hs += [m.register_forward_hook(lin_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, N_FRAMES, N_MELS))
    for h in hs:
        h.remove()
    return int(sum(macs))


def load(feat, split):
    d = np.load(DATA / "feat" / feat / f"{split}.npz")
    return {k: d[k] for k in d.files}


def augment(x, mean_band):
    """Light augmentation: overall gain ±2 dB, frequency masking, time masking (masked cells are filled with the training mean of that band)."""
    b = x.shape[0]
    x = x + (torch.rand(b, 1, 1) * 4 - 2) * (np.log(10) / 10)
    m = torch.zeros_like(x, dtype=torch.bool)
    for i in range(b):
        if torch.rand(1) < 0.5:
            f0, fw = int(torch.randint(0, N_MELS - 4, (1,))), int(torch.randint(1, 5, (1,)))
            m[i, :, f0:f0 + fw] = True
        if torch.rand(1) < 0.5:
            t0, tw = int(torch.randint(0, N_FRAMES - 6, (1,))), int(torch.randint(1, 7, (1,)))
            m[i, t0:t0 + tw, :] = True
    return torch.where(m, mean_band.expand_as(x), x)


@torch.no_grad()
def predict(model, X, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(torch.from_numpy(X[i:i + bs]).float()), 1).numpy())
    return np.concatenate(out)


def keep_stats(p_keep, keep, thr):
    pk = p_keep >= thr
    return {"thr": thr, "miss_rate": float(np.mean(~pk[keep == 1])), "false_keep_rate": float(np.mean(pk[keep == 0]))}


def at_recall(score, keep, target):
    """False-keep rate when the threshold is set so that at least `target` of the keep-worthy clips are kept (the model and the level thresholds are compared on the same basis)."""
    s_keep = np.sort(score[keep == 1])
    thr = s_keep[int(np.floor((1 - target) * len(s_keep)))]
    return {"keep_fraction": target, "threshold": float(thr), "false_keep_rate": float(np.mean(score[keep == 0] >= thr))}


def evaluate(prob, d, test_rows):
    y, keep = d["y"], d["keep"]
    pred = prob.argmax(1)
    nc = len(LABELS)
    cm = np.zeros((nc, nc), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per = {LABELS[i]: {"recall": float(cm[i, i] / max(1, cm[i].sum())),
                       "precision": float(cm[i, i] / max(1, cm[:, i].sum()))} for i in range(nc)}
    p_keep = prob[:, KEEP_IDS].sum(1)
    rep = {"acc": float((pred == y).mean()), "per_class": per, "confusion": cm.tolist(),
           "keep_argmax": {"miss_rate": float(np.mean(~np.isin(pred[keep == 1], KEEP_IDS))),
                           "false_keep_rate": float(np.mean(np.isin(pred[keep == 0], KEEP_IDS)))},
           "keep_thr": [keep_stats(p_keep, keep, t) for t in (0.2, 0.3, 0.5)],
           "model_at_recall": [at_recall(p_keep, keep, r) for r in (0.95, 0.98, 0.99)],
           "rms_gate_at_recall": [at_recall(d["rms_db"], keep, r) for r in (0.95, 0.98, 0.99)],
           "peak_gate_at_recall": [at_recall(d["peak_db"], keep, r) for r in (0.95, 0.98, 0.99)]}
    # how many keep-worthy clips are kept, by background-noise SNR
    buckets = {}
    for i, r in enumerate(test_rows):
        if keep[i] != 1:
            continue
        m = json.loads(r["meta"])
        snrs = [b["snr"] for b in m.get("bg", []) if b["kind"] == "noise"]
        k = "no background" if not snrs else ("<0dB" if snrs[0] < 0 else "0-10dB" if snrs[0] < 10
                                        else "10-20dB" if snrs[0] < 20 else ">=20dB")
        buckets.setdefault(k, []).append(int(p_keep[i] >= 0.5))
    rep["keep_by_snr"] = {k: {"n": len(v), "keep_fraction": float(np.mean(v))} for k, v in sorted(buckets.items())}
    # false keeps of far speech, by source
    far = {}
    for i, r in enumerate(test_rows):
        if LABELS[y[i]] == "far_speech":
            far.setdefault(json.loads(r["meta"]).get("mode", "?"), []).append(int(p_keep[i] >= 0.5))
    rep["far_false_keep_by_mode"] = {k: {"n": len(v), "false_keep_rate": float(np.mean(v))} for k, v in far.items()}
    return rep


def export_onnx(model, path):
    model.eval()
    dummy = torch.zeros(1, N_FRAMES, N_MELS)
    try:
        torch.onnx.export(model, (dummy,), str(path), input_names=["logmel"], output_names=["logits"],
                          opset_version=17, dynamo=False)
    except Exception as e:  # noqa: BLE001
        log(f"legacy exporter unavailable ({e!r}), falling back to dynamo export")
        torch.onnx.export(model, (dummy,), str(path), input_names=["logmel"], output_names=["logits"],
                          opset_version=18, dynamo=True)


def onnx_probs(path, X):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    out = np.zeros((len(X), len(LABELS)), np.float32)
    for i in range(len(X)):  # on the device it is one clip at a time
        z = s.run(None, {"logmel": X[i:i + 1].astype(np.float32)})[0][0]
        e = np.exp(z - z.max())
        out[i] = e / e.sum()
    return out


def quantize_int8(src, dst, calib_X):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"logmel": calib_X[i:i + 1].astype(np.float32)} for i in range(len(calib_X))])

        def get_next(self):
            return next(self.it, None)

    pre = dst.with_name("model_pre.onnx")
    quant_pre_process(str(src), str(pre))
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    pre.unlink()


def write_md(path, rep):
    L = [f"# {rep['name']}", "",
         f"- Architecture: DS-CNN, width {rep['width']}×{rep['blocks']} blocks; {rep['params']:,} parameters; {rep['macs']/1e6:.2f}M multiply-accumulates per inference",
         f"- Trained for {rep['epochs']} epochs in {rep['train_sec']/60:.1f} minutes; best validation accuracy {rep['best_val_acc']:.3f} (epoch {rep['best_epoch']})",
         "", "## Test set", "",
         f"| Version | {len(LABELS)}-class accuracy | Miss rate (argmax) | False-keep rate (argmax) |", "|---|---|---|---|"]
    for k in ("fp32", "onnx_fp32", "onnx_int8"):
        if k in rep["test"]:
            t = rep["test"][k]
            L.append(f"| {k} | {t['acc']:.3f} | {t['keep_argmax']['miss_rate']:.3f} | {t['keep_argmax']['false_keep_rate']:.3f} |")
    t = rep["test"]["fp32"]
    L += ["", "### Per-class recall / precision (fp32)", "", "| Class | Recall | Precision |", "|---|---|---|"]
    for lb in LABELS:
        L.append(f"| {CN[lb]} | {t['per_class'][lb]['recall']:.3f} | {t['per_class'][lb]['precision']:.3f} |")
    L += ["", "### Confusion matrix (rows = true, columns = predicted)", "", "| | " + " | ".join(CN[x] for x in LABELS) + " |",
          "|---" * (len(LABELS) + 1) + "|"]
    for i, lb in enumerate(LABELS):
        L.append(f"| {CN[lb]} | " + " | ".join(str(v) for v in t["confusion"][i]) + " |")
    L += ["", "### False-keep rate when keeping 95% / 98% / 99% of the keep-worthy clips (lower is better)", "",
          "| Method | 95% | 98% | 99% |", "|---|---|---|---|"]
    for k, name in (("model_at_recall", "Model"), ("rms_gate_at_recall", "Level (RMS) threshold only"),
                    ("peak_gate_at_recall", "Peak threshold only")):
        L.append(f"| {name} | " + " | ".join(f"{x['false_keep_rate']:.3f}" for x in t[k]) + " |")
    L += ["", "### Keep-worthy clips by background-noise SNR (threshold 0.5)", "", "| SNR | Clips | Share kept |", "|---|---|---|"]
    for k, v in t["keep_by_snr"].items():
        L.append(f"| {k} | {v['n']} | {v['keep_fraction']:.3f} |")
    L += ["", "### False-keep rate of far speech by source", "", "| Source | Clips | False-keep rate |", "|---|---|---|"]
    for k, v in t["far_false_keep_by_mode"].items():
        L.append(f"| {k} | {v['n']} | {v['false_keep_rate']:.3f} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="v1")
    ap.add_argument("--size", default="small", choices=list(SIZES))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64, help="batch size per process; total batch size = bs × procs")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--procs", type=int, default=8,
                    help="number of CPU data-parallel processes (each single-threaded). On macOS, multi-threaded PyTorch is slower; multiple processes are faster")
    ap.add_argument("--port", type=int, default=29571)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge-near", action="store_true", help="merge wearer / nearby other speaker into one class, near speech")
    args = ap.parse_args()
    if args.procs > 1:
        import torch.multiprocessing as mp
        mp.spawn(run, args=(args,), nprocs=args.procs, join=True)
    else:
        run(0, args)


def run(rank, args):
    world = args.procs
    ddp = world > 1
    if args.merge_near:
        merge_near()
    else:
        labels_from_mix(args.feat)
    torch.set_num_threads(1)
    if ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{args.port}", rank=rank, world_size=world)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    name = f"{args.feat}_{args.size}" + ("_m5" if args.merge_near else "")
    out = DATA / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    tr = load(args.feat, "train")
    if args.merge_near:
        merge_y(tr)
    Xtr = torch.from_numpy(tr["X"])
    ytr = torch.from_numpy(tr["y"])
    flat = tr["X"].astype(np.float32).reshape(-1, N_MELS)
    mean, std = flat.mean(0), flat.std(0) + 1e-3
    del flat
    width, blocks = SIZES[args.size]
    model = Net(mean, std, width, blocks, n_cls=len(LABELS))
    params = sum(p.numel() for p in model.parameters())
    macs = count_macs(model)
    dmodel = DDP(model) if ddp else model
    torch.manual_seed(args.seed + 1000 * rank)  # each process gets different augmentation random numbers
    if rank == 0:
        va = load(args.feat, "val")
        if args.merge_near:
            merge_y(va)
        log(f"{name}: {params:,} parameters, {macs/1e6:.2f}M multiply-accumulates per inference; {len(ytr)} training clips, "
            f"{world} processes × batch {args.bs}")

    opt = torch.optim.AdamW(dmodel.parameters(), lr=args.lr, weight_decay=1e-4)
    gbs = args.bs * world
    spe = len(ytr) // gbs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * spe, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    mean_band = torch.tensor(mean).view(1, 1, -1)
    gen = torch.Generator().manual_seed(args.seed)  # all processes use the same shuffle order and each takes its own slice
    best, best_ep, curve = -1.0, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        dmodel.train()
        perm = torch.randperm(len(ytr), generator=gen)
        tot, n = 0.0, 0
        for s in range(spe):
            idx = perm[s * gbs + rank * args.bs: s * gbs + (rank + 1) * args.bs]
            xb = augment(Xtr[idx].float(), mean_band)
            loss = lossf(dmodel(xb), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        if rank == 0:
            pv = predict(model, va["X"])
            acc = float((pv.argmax(1) == va["y"]).mean())
            lost = float(np.mean(~np.isin(pv.argmax(1)[va["keep"] == 1], KEEP_IDS)))
            curve.append({"epoch": ep, "loss": tot / n, "val_acc": acc, "val_miss_rate": lost})
            if acc > best:
                best, best_ep = acc, ep
                torch.save(model.state_dict(), out / "model.pt")
            log(f"  epoch {ep:2d} loss {tot / n:.4f} val accuracy {acc:.4f} miss rate {lost:.4f} ({time.time() - t0:.0f}s)")
        if ddp:
            dist.barrier()
    train_sec = time.time() - t0
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    if rank != 0:
        return

    te = load(args.feat, "test")
    if args.merge_near:
        merge_y(te)
    test_rows = read_csv(MIX / args.feat / "test.csv")
    model.load_state_dict(torch.load(out / "model.pt"))
    rep = {"name": name, "labels": LABELS, "keep_ids": KEEP_IDS, "width": width, "blocks": blocks, "params": params, "macs": macs,
           "epochs": args.epochs, "train_sec": train_sec, "best_val_acc": best, "best_epoch": best_ep,
           "feature": {"sr": 16000, "n_fft": 512, "hop": 320, "frames": N_FRAMES, "n_mels": N_MELS,
                       "fmin": 50, "fmax": 8000, "log_eps": EPS},
           "test": {"fp32": evaluate(predict(model, te["X"]), te, test_rows)}}

    onnx_path, q_path = out / "model.onnx", out / "model_int8.onnx"
    try:
        export_onnx(model, onnx_path)
        rep["test"]["onnx_fp32"] = evaluate(onnx_probs(onnx_path, te["X"]), te, test_rows)
        calib = tr["X"][np.random.default_rng(1).choice(len(tr["X"]), 600, replace=False)]
        quantize_int8(onnx_path, q_path, calib)
        rep["test"]["onnx_int8"] = evaluate(onnx_probs(q_path, te["X"]), te, test_rows)
        rep["onnx_bytes"] = onnx_path.stat().st_size
        rep["onnx_int8_bytes"] = q_path.stat().st_size
    except Exception as e:  # noqa: BLE001
        rep["onnx_error"] = repr(e)
        log(f"ONNX export/quantisation failed: {e!r}")

    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "curve.csv", "w", encoding="utf-8") as f:
        f.write("epoch,loss,val_acc,val_lost\n")
        for c in curve:
            f.write(f"{c['epoch']},{c['loss']:.5f},{c['val_acc']:.5f},{c['val_miss_rate']:.5f}\n")
    write_md(out / "report.md", rep)
    t = rep["test"]["fp32"]
    log(f"done {name}: test accuracy {t['acc']:.4f}, miss rate {t['keep_argmax']['miss_rate']:.4f}, "
        f"false-keep rate {t['keep_argmax']['false_keep_rate']:.4f}; int8: "
        f"{rep['test'].get('onnx_int8', {}).get('acc', float('nan')):.4f}")


if __name__ == "__main__":
    main()
