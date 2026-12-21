"""Scan raw/ and organise the downloaded material by purpose into source-pool lists, pools/*.csv.

Each pool has one row per source file, with: path, source group, license, attribution id, train/val/test split, duration.
Split rules (so that material from the same origin never ends up in both the training and the test set):
  - AISHELL: by speaker
  - FSD50K: by uploader (one uploader often has several clips cut from the same recording)
  - MUSAN / wind noise: by file
  - room impulse responses: by room
Can also be run while downloads are still in progress: only files already downloaded are included; just run it
again once all downloads have finished.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

from common import DATA, POOLS, RAW, log, read_csv, split_of, write_csv

FIELDS = ["path", "group", "license", "attr", "split", "dur", "sr", "extra"]


def rel(p):
    return p.relative_to(DATA).as_posix()


def probe(rows):
    """Fill in duration and sample rate; files that cannot be read are dropped."""
    def one(r):
        try:
            i = sf.info(str(DATA / r["path"]))
            r["dur"] = f"{i.frames / i.samplerate:.3f}"
            r["sr"] = str(i.samplerate)
            return r
        except Exception:  # noqa: BLE001
            return None
    with ThreadPoolExecutor(16) as ex:
        return [r for r in ex.map(one, rows) if r is not None]


def fsd_selection():
    p = RAW / "fsd50k" / "selection.csv"
    if p.exists():
        return read_csv(p)
    from download import fsd_select  # if the download step has not written the list yet, compute it now with the same rules
    return fsd_select(RAW / "fsd50k" / "meta", 3000)


def main():
    pools = defaultdict(list)

    # MUSAN noise / music
    for sub in ("noise", "music"):
        for p in sorted((RAW / "musan" / sub).rglob("*.wav")):
            key = "musan/" + p.relative_to(RAW / "musan").as_posix()
            pools[sub].append({"path": rel(p), "group": f"musan_{sub}", "attr": key,
                               "license": f"MUSAN (CC/PD, see raw/musan/{sub}/<subdir>/LICENSE)",
                               "split": split_of(key), "extra": ""})

    # FSD50K (CC0 / CC-BY only)
    for r in fsd_selection():
        p = RAW / "fsd50k" / r["pool"] / f"{r['fname']}.wav"
        if not p.exists():
            continue
        pools[r["pool"]].append({"path": rel(p), "group": f"fsd50k_{r['pool']}", "attr": f"fsd50k/{r['fname']}",
                                 "license": r["license"], "split": split_of("fsd_uploader/" + r["uploader"]),
                                 "extra": r["labels"]})

    # synthetic wind noise
    for p in sorted((RAW / "wind").glob("*.wav")):
        pools["noise"].append({"path": rel(p), "group": "wind", "attr": f"wind/{p.name}",
                               "license": "synthetic (SC-Wind-Noise-Generator, MIT)",
                               "split": split_of("wind/" + p.name), "extra": ""})

    # AISHELL-1 Chinese speech
    for sdir in sorted((RAW / "aishell").glob("S*")):
        if not (sdir / ".done").exists():
            continue
        spk = sdir.name
        for p in sorted(sdir.glob("*.wav")):
            pools["speech"].append({"path": rel(p), "group": "aishell", "attr": f"aishell/{spk}/{p.name}",
                                    "license": "Apache-2.0", "split": split_of("aishell_spk/" + spk),
                                    "extra": spk})

    # SLR28 simulated room impulse responses: simulated_rirs/<smallroom|mediumroom|largeroom>/RoomXXX/*.wav
    for p in sorted((RAW / "rirs" / "simulated_rirs").rglob("*.wav")):
        parts = p.relative_to(RAW / "rirs" / "simulated_rirs").parts
        rtype, room = parts[0], parts[1]
        pools["rir"].append({"path": rel(p), "group": rtype, "attr": f"slr28/{'/'.join(parts)}",
                             "license": "Apache-2.0 (OpenSLR SLR28 simulated)",
                             "split": split_of(f"rir/{rtype}/{room}"), "extra": room})

    POOLS.mkdir(parents=True, exist_ok=True)
    for name, rows in sorted(pools.items()):
        ex = POOLS / f"exclude_{name}.txt"  # files that check_pools.py flagged for exclusion (e.g. noise with someone talking in it)
        if ex.exists():
            bad = {l.strip() for l in ex.read_text(encoding="utf-8").splitlines() if l.strip()}
            before = len(rows)
            rows = [r for r in rows if r["attr"] not in bad]
            log(f"pool {name}: {ex.name} excludes {before - len(rows)} files")
        rows = probe(rows)
        if name == "speech":
            rows = [r for r in rows if float(r["dur"]) >= 1.5]
        write_csv(POOLS / f"{name}.csv", rows, FIELDS)
        stat = defaultdict(lambda: [0, 0.0])
        for r in rows:
            s = stat[(r["group"], r["split"])]
            s[0] += 1
            s[1] += float(r["dur"])
        log(f"pool {name}: {len(rows)} files")
        for (g, sp), (n, d) in sorted(stat.items()):
            log(f"    {g:14s} {sp:5s} {n:6d} files {d/3600:7.2f} h")
        srs = {r["sr"] for r in rows}
        if srs != {"16000"}:
            log(f"    note: not all sample rates are 16k: {srs} (resampled automatically when mixing)")


if __name__ == "__main__":
    main()
