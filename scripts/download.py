"""Download public data and do a first round of organising (commercially usable licenses only).

Usage:
  python download.py musan     # MUSAN noise + music (unpacked from the stream, skipping the English speech part), about 11 GB of transfer
  python download.py aishell   # AISHELL-1 Chinese speech, 60 utterances from each of 400 speakers (extracted from the stream), about 15.6 GB of transfer
  python download.py rirs      # SLR28, simulated_rirs only (room impulse responses simulated by the authors' program), about 1.3 GB
  python download.py fsd50k    # FSD50K, only CC0 / CC-BY noise, crowd speech and some of the music, downloaded file by file
  python download.py wind      # synthesise wind noise with SC-Wind-Noise-Generator (MIT)
  python download.py all       # do all of the above in order

Every step can be interrupted and rerun: files that already exist are skipped.
"""
import argparse
import io
import json
import sys
import tarfile
import threading
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import soundfile as sf

import csv
import hashlib

from common import (FSD50K_HF, FSD_OK_LICENSES, OPENSLR, RAW, THIRD, CountingReader,
                    log, session, to_16k_mono, write_csv, write_wav)


def stream_tar(url, label, handle_member, attempts=5):
    """Stream a remote tar.gz and call handle_member(tar, member) for each member.
    On failure the whole stream is restarted (files that already exist are skipped)."""
    for k in range(attempts):
        try:
            s = session()
            r = s.get(url, stream=True, timeout=(20, 300))
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            reader = CountingReader(r.raw, total, label)
            with tarfile.open(fileobj=reader, mode="r|gz") as t:
                for m in t:
                    handle_member(t, m)
            return True
        except Exception as e:  # noqa: BLE001
            log(f"{label}: attempt {k+1} failed: {e!r}, retrying")
    return False


# ---------------------------------------------------------------- MUSAN
def dl_musan(args):
    out = RAW / "musan"
    if (out / ".done").exists():
        log("MUSAN already done, skipping")
        return
    keep = ("musan/noise/", "musan/music/")
    cnt = {"wav": 0, "skip": 0}

    def handle(t, m):
        if not m.isfile() or not m.name.startswith(keep):
            return
        rel = m.name[len("musan/"):]
        dst = out / rel
        if dst.exists() and dst.stat().st_size == m.size:
            cnt["skip"] += 1
            return
        data = t.extractfile(m).read()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        if dst.suffix == ".wav":
            cnt["wav"] += 1
            if cnt["wav"] % 500 == 0:
                log(f"MUSAN: {cnt['wav']} wav files extracted")

    if stream_tar(f"{OPENSLR}/17/musan.tar.gz", "MUSAN", handle):
        (out / ".done").write_text("ok")
        log(f"MUSAN done: {cnt['wav']} new wav files written, {cnt['skip']} skipped")


# ---------------------------------------------------------------- AISHELL-1
def dl_aishell(args):
    out = RAW / "aishell"
    if (out / ".done").exists():
        log("AISHELL already done, skipping")
        return
    K = args.per_speaker
    cnt = {"spk": 0}

    def handle(t, m):
        if not m.isfile():
            return
        if m.name.endswith(".txt"):
            dst = out / "transcript" / m.name.split("/")[-1]
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(t.extractfile(m).read())
            return
        if not m.name.endswith(".tar.gz"):
            return
        spk = m.name.split("/")[-1].replace(".tar.gz", "")
        sdir = out / spk
        if (sdir / ".done").exists():
            return
        inner = tarfile.open(fileobj=io.BytesIO(t.extractfile(m).read()), mode="r:gz")
        wavs = sorted([x for x in inner.getmembers() if x.isfile() and x.name.endswith(".wav")],
                      key=lambda x: x.name)
        if not wavs:
            return
        idx = sorted(set(np.linspace(0, len(wavs) - 1, min(K, len(wavs))).round().astype(int)))
        sdir.mkdir(parents=True, exist_ok=True)
        for i in idx:
            w = wavs[i]
            (sdir / w.name.split("/")[-1]).write_bytes(inner.extractfile(w).read())
        (sdir / ".done").write_text(str(len(idx)))
        cnt["spk"] += 1
        if cnt["spk"] % 20 == 0:
            log(f"AISHELL: {cnt['spk']} speakers processed")

    if stream_tar(f"{OPENSLR}/33/data_aishell.tgz", "AISHELL", handle):
        (out / ".done").write_text("ok")
        log(f"AISHELL done: {cnt['spk']} speakers processed in this run")


# ---------------------------------------------------------------- SLR28 RIR
def dl_rirs(args):
    out = RAW / "rirs"
    if (out / ".done").exists():
        log("RIR already done, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "rirs_noises.zip"
    url = f"{OPENSLR}/28/rirs_noises.zip"
    s = session()
    total = int(s.head(url, timeout=30).headers.get("Content-Length", 0))
    for k in range(8):
        have = zpath.stat().st_size if zpath.exists() else 0
        if have >= total > 0:
            break
        try:
            r = s.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=(20, 300))
            r.raise_for_status()
            reader = CountingReader(r.raw, total, "SLR28", every=100 * 1024 * 1024)
            reader.n = have
            with open(zpath, "ab") as f:
                while True:
                    b = reader.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:  # noqa: BLE001
            log(f"SLR28 download interrupted (attempt {k+1}): {e!r}, resuming")
    log("SLR28 download complete, extracting simulated_rirs")
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if not name.startswith("RIRS_NOISES/simulated_rirs/") or info.is_dir():
                continue
            dst = out / name[len("RIRS_NOISES/"):]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(info))
            n += 1
        # also keep a copy of the license / readme files
        for info in z.infolist():
            if info.filename.count("/") == 1 and not info.is_dir():
                (out / info.filename.split("/")[-1]).write_bytes(z.read(info))
    if not args.keep_zip:
        zpath.unlink()
    (out / ".done").write_text(str(n))
    log(f"RIR done: {n} files")


# ---------------------------------------------------------------- FSD50K
SPEECH_LABELS = {
    "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Chatter", "Crowd", "Human_voice", "Whispering",
    "Shout", "Yell", "Screaming", "Speech_synthesizer", "Laughter", "Giggle", "Chuckle_and_chortle",
    "Cheering", "Crying_and_sobbing", "Singing", "Male_singing", "Female_singing",
}
BABBLE_LABELS = {"Chatter", "Crowd", "Conversation"}
MUSIC_LABELS = {"Music", "Musical_instrument"}


def fsd_select(meta_dir, music_cap):
    rows = []
    for split, cf, jf in [("dev", "dev.csv", "dev_clips_info_FSD50K.json"),
                          ("eval", "eval.csv", "eval_clips_info_FSD50K.json")]:
        info = json.load(open(meta_dir / jf, encoding="utf-8"))
        for r in csv.DictReader(open(meta_dir / cf, encoding="utf-8")):
            labels = set(r["labels"].split(","))
            meta = info[r["fname"]]
            lic = FSD_OK_LICENSES.get(meta["license"])
            if lic is None:
                continue
            if labels & BABBLE_LABELS and not labels & MUSIC_LABELS:
                pool = "babble"
            elif labels & SPEECH_LABELS:
                continue  # contains speech but is not a background crowd: usable neither as noise nor as music, so drop it
            elif labels & MUSIC_LABELS:
                pool = "music"
            else:
                pool = "noise"
            rows.append({"fname": r["fname"], "orig_split": split, "pool": pool, "labels": r["labels"],
                         "license": lic, "uploader": meta.get("uploader", ""),
                         "title": meta.get("title", ""),
                         "freesound_url": f"https://freesound.org/s/{r['fname']}/"})
    music = [r for r in rows if r["pool"] == "music"]
    music.sort(key=lambda r: hashlib.md5(r["fname"].encode()).hexdigest())
    keep_music = {r["fname"] for r in music[:music_cap]}
    return [r for r in rows if r["pool"] != "music" or r["fname"] in keep_music]


def dl_fsd50k(args):
    base = RAW / "fsd50k"
    meta_dir = base / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    s = session()
    for f in ["labels/vocabulary.csv", "labels/dev.csv", "labels/eval.csv",
              "metadata/dev_clips_info_FSD50K.json", "metadata/eval_clips_info_FSD50K.json",
              "LICENSE-DATASET.md"]:
        dst = meta_dir / f.split("/")[-1]
        if not dst.exists():
            r = s.get(f"{FSD50K_HF}/{f}", timeout=120)
            r.raise_for_status()
            dst.write_bytes(r.content)
    rows = fsd_select(meta_dir, args.music_cap)
    from collections import Counter
    log("FSD50K selected:", dict(Counter(r["pool"] for r in rows)))
    fields = ["fname", "orig_split", "pool", "labels", "license", "uploader", "title", "freesound_url", "status"]
    write_csv(base / "selection.csv", rows, fields)  # write it once up front so the source pools can be built while the download is still running

    local = threading.local()

    def sess():
        if not hasattr(local, "s"):
            local.s = session()
        return local.s

    def one(r):
        dst = base / r["pool"] / f"{r['fname']}.wav"
        if dst.exists() and dst.stat().st_size > 44:
            return "skip"
        url = f"{FSD50K_HF}/clips/{r['orig_split']}/{r['fname']}.wav"
        last = None
        for _ in range(4):
            try:
                resp = sess().get(url, timeout=(20, 120))
                resp.raise_for_status()
                x, sr = sf.read(io.BytesIO(resp.content), dtype="float32", always_2d=False)
                write_wav(dst, to_16k_mono(x, sr))
                return "ok"
            except Exception as e:  # noqa: BLE001
                last = e
        return f"fail: {last!r}"

    stats = Counter()
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, r): r for r in rows}
        for i, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            stats["ok" if res == "ok" else "skip" if res == "skip" else "fail"] += 1
            if res.startswith("fail"):
                failed.append(futs[fu]["fname"])
            if i % 1000 == 0:
                log(f"FSD50K: {i}/{len(rows)} {dict(stats)}")
    failed = set(failed)
    for r in rows:
        r["status"] = "fail" if r["fname"] in failed else "ok"
    write_csv(base / "selection.csv", rows, fields)
    log(f"FSD50K done: {dict(stats)} (rerun this command to fetch the failed ones)")


# ---------------------------------------------------------------- wind noise
def lsf2poly(lsf):
    """Line spectral frequencies -> LPC coefficients (same algorithm as lsf2poly in the spectrum library, to avoid installing that package)."""
    lsf = np.asarray(lsf, dtype=float)
    p = len(lsf)
    z = np.exp(1j * lsf)
    rQ, rP = z[0::2], z[1::2]
    rQ = np.concatenate((rQ, rQ.conjugate()))
    rP = np.concatenate((rP, rP.conjugate()))
    Q, P = np.poly(rQ), np.poly(rP)
    if p % 2:
        P1, Q1 = np.convolve(P, [1, 0, -1]), Q
    else:
        P1, Q1 = np.convolve(P, [1, -1]), np.convolve(Q, [1, 1])
    a = 0.5 * (P1 + Q1)
    return a[:-1].real


def load_wind_generator():
    for name in ("sounddevice",):
        try:
            __import__(name)
        except Exception:  # noqa: BLE001
            sys.modules[name] = types.ModuleType(name)
    try:
        import matplotlib.pyplot  # noqa: F401
    except Exception:  # noqa: BLE001
        mpl = types.ModuleType("matplotlib")
        mpl.pyplot = types.ModuleType("matplotlib.pyplot")
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = mpl.pyplot
    spec = types.ModuleType("spectrum")
    spec.lsf2poly = lsf2poly
    sys.modules["spectrum"] = spec
    sys.path.insert(0, str(THIRD / "sc-wind-noise-generator"))
    from sc_wind_noise_generator import WindNoiseGenerator
    return WindNoiseGenerator


def dl_wind(args):
    out = RAW / "wind"
    gen_cls = load_wind_generator()
    rng = np.random.default_rng(20261214)
    n_new = 0
    for i in range(args.n_wind):
        dst = out / f"wind_{i:05d}.wav"
        gust = int(rng.integers(1, 11))
        stv = bool(rng.random() < 0.8)
        seed = int(rng.integers(0, 2**31 - 1))
        if dst.exists():
            continue
        g = gen_cls(fs=48000, duration=args.wind_dur, generate=True, gustiness=gust,
                    short_term_var=stv, start_seed=seed)
        x, _ = g.generate_wind_noise()
        write_wav(dst, 0.9 * to_16k_mono(x, 48000))
        n_new += 1
        if n_new % 200 == 0:
            log(f"wind noise: {n_new} generated")
    log(f"wind noise done: {n_new} newly generated, {args.n_wind} in total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["musan", "aishell", "rirs", "fsd50k", "wind", "all"])
    ap.add_argument("--per-speaker", type=int, default=60, help="AISHELL: utterances to take per speaker")
    ap.add_argument("--music-cap", type=int, default=3000, help="FSD50K: maximum number of music clips to download")
    ap.add_argument("--workers", type=int, default=12, help="FSD50K: number of concurrent downloads")
    ap.add_argument("--n-wind", type=int, default=1500)
    ap.add_argument("--wind-dur", type=int, default=4)
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()
    steps = {"musan": dl_musan, "aishell": dl_aishell, "rirs": dl_rirs, "fsd50k": dl_fsd50k, "wind": dl_wind}
    for name in (steps if args.what == "all" else [args.what]):
        log(f"==== {name} ====")
        steps[name](args)


if __name__ == "__main__":
    main()
