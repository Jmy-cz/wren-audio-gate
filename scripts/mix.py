"""Synthesise labelled training clips (1 s, 16 kHz, mono) from the source pools.

Classes:
  0 silence     silence / noise floor                                           → drop
  1 noise       ambient noise (wind, keyboard, traffic, rubbing, cutlery, ...)  → drop
  2 music       music (including songs with vocals)                             → drop
  3 far_speech  far speech (TV, crowd, next table, 3 m or more away)            → drop
  4 near_other  other people talking nearby (about 1 m)                         → keep
  5 wearer      the wearer (mouth to wrist about 20–60 cm)                      → keep

Mixing rules: speech classes always get background noise (random SNR, can be very noisy), sometimes with music
or more distant speech on top. Whenever a clip contains speech, its label is the speech class in it that
"most deserves keeping". So "talking in the wind" is labelled wearer, not noise.

Note: wearer and near_other can only be told apart here by level and amount of reverberation, which stand in
for the difference in distance; this is a placeholder version. Once real recordings from the watch are
available, use them to calibrate the levels and fine-tune (see README).

v2 (--profile v2, calibrated against real recordings from the watch):
  - Every clip gets "device self-noise": the part that is uncorrelated between the watch's two mics measures
    ≈ -69 dBFS and is pinkish; use -73 to -65 with a random tilt, leaving margin for other devices.
    v1 only added white noise at -90 to -78, 10 to 20 dB quieter than the real device, so v1 never classified a
    single second of the real recordings as "silence".
  - Room noise floor (silence_ambient) raised from (-82, -66) to (-68, -50), and most non-silence clips get a layer too;
    one of three sources: quiet-room clips recorded with the watch (the watchbg pool), low-passed MUSAN noise,
    synthetic coloured noise (+ optional low-frequency hum), so the model does not memorise one room.
  - Speech levels adjusted to the real recordings (clips of the wearer talking at a desk, ~0.5 m away:
    p10/p50/p90 = -39/-32/-25): wearer -36 to -14, nearby others -48 to -26.
  - Overall microphone gain ±6 dB (v1: ±4).
  "wearer / nearby others" are merged into one class at training time (train.py --merge-near); they are still
  synthesised separately here to make analysis easier.

v3 (--profile v3; "valid" was redefined as "is the speech clear or not", regardless of distance and
of whether it is a live voice or played back through a loudspeaker):
  Classes: silence / noise / music / unclear speech / clear speech; only "clear speech" is kept.
  Speech is synthesised in 5 styles (wearer, nearby, far-field meeting, video/voice played back through a
  loudspeaker, far), plus crowd babble (always unclear);
  3 s are synthesised first and clarity is judged with ESTOI (against the clean source); a clip is accepted only
  if it meets the threshold of its target class (otherwise redraw, up to 20 times), then the 1 s with the most
  speech is cut out. Thresholds are calibrated by calib_clarity.py against Whisper character error rate.
  Device noise, room noise floor etc. are carried over from v2.

Usage:
  python mix.py --version v1 --per-class 8000 --per-class-eval 1000 --workers 8
  python mix.py --version v2 --profile v2 --per-class 8000 --per-class-eval 1000 --workers 8
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import butter, fftconvolve, lfilter, sosfilt  # noqa: E402

from common import DATA, MIX, POOLS, RAW, SR, log, read_csv, to_16k_mono, write_csv, write_wav  # noqa: E402

LABELS = ["silence", "noise", "music", "far_speech", "near_other", "wearer"]
KEEP = {"near_other", "wearer"}
SPLITS = ["train", "val", "test"]

# Nominal levels (dBFS; for speech classes, the RMS of active frames). Physical basis: mouth to wrist at ~0.3 m is
# about 10 dB louder than 1 m, and beyond 3 m it is about another 10 dB lower.
# These are placeholders, to be recalibrated from measurements once real recordings from the watch are available.
LEVEL = {
    "wearer": (-38, -20),
    "near_other": (-48, -34),
    "far_speech": (-60, -44),
    "music": (-60, -28),
    "noise": (-62, -18),
    "silence_ambient": (-82, -66),
}
LEVEL_V2 = {
    "wearer": (-36, -14),
    "near_other": (-48, -26),
    "far_speech": (-60, -42),
    "music": (-60, -28),
    "noise": (-62, -18),
    "silence_ambient": (-68, -50),   # room noise floor, excluding device self-noise
}
DEV_NOISE_DB = (-73, -65)            # total device self-noise level; measured on the watch ≈ -69
FLOOR_P = 0.9                        # v2: probability that a non-silence clip also gets the room noise floor
WATCH_EVENT_P = 0.12                 # v2: share of noise sources that are sound events recorded with the watch (kept low, so that room is not memorised)
# Device self-noise spectrum measured on the watch (the part that is uncorrelated between the two mics;
# octave-band centre Hz → dB/Hz)
DEV_BANDS = np.array([71, 141, 283, 566, 1131, 2263, 4525, 7155], float)
DEV_DBHZ = np.array([-92.7, -97.2, -99.2, -105.2, -107.6, -109.8, -116.6, -118.3])
NOISE_GROUP_W = {"fsd50k_noise": 0.55, "musan_noise": 0.25, "wind": 0.20}
MUSIC_GROUP_W = {"musan_music": 0.7, "fsd50k_music": 0.3}

FR = 320          # 20 ms frame
PRE = SR // 2     # 0.5 s of lead-in so the reverberation tail sounds natural
EPS = 1e-9

P = {}            # source pools inside a worker process: P[pool][split][group] -> rows
CFG = {}


# ------------------------------------------------------------------ worker init / loading
def init_worker(cfg):
    CFG.update(cfg)
    if cfg.get("profile") in ("v2", "v3"):
        LEVEL.update(LEVEL_V2)
    if cfg.get("profile") == "v3":
        use_v3_labels()
        set_estoi_thr(cfg.get("estoi_unclear"), cfg.get("estoi_clear"))
        set_quiet_clear(cfg.get("quiet_clear"))
    for name in ("noise", "music", "babble", "speech", "rir", "watchbg"):
        path = POOLS / f"{name}.csv"
        if name == "watchbg" and (cfg.get("profile") not in ("v2", "v3") or not path.exists()):
            P[name] = defaultdict(lambda: defaultdict(list))
            continue
        d = defaultdict(lambda: defaultdict(list))
        for r in read_csv(path):
            d[r["split"]][r["group"]].append(r)
        P[name] = d


def rows_of(pool, split, groups=None):
    d = P[pool][split]
    if not d:  # fall back to train when a small pool happens to have an empty split
        d = P[pool]["train"]
    if groups is None:
        return [r for g in d.values() for r in g]
    return [r for g in groups for r in d.get(g, [])]


def pick_group(rng, pool, split, weights):
    gs = [g for g in weights if rows_of(pool, split, [g])]
    w = np.array([weights[g] for g in gs], dtype=float)
    g = gs[rng.choice(len(gs), p=w / w.sum())]
    rows = rows_of(pool, split, [g])
    return g, rows[rng.integers(len(rows))]


def load(row, start=0, frames=-1):
    x, sr = sf.read(str(DATA / row["path"]), start=start, frames=frames, dtype="float32", always_2d=False)
    if x.ndim > 1 or sr != SR:
        x = to_16k_mono(x, sr)
    return x


def read_seg(rng, row, n, mode="place", tries=1):
    """Take n samples. If the file is long enough, cut a random segment (with tries>1, the loudest of several);
    if it is too short: place = put it at a random position in silence (for short events such as a door slam),
    tile = loop it to fill the length (for continuous noise)."""
    total = int(float(row["dur"]) * SR)
    if row.get("sr", "16000") != str(SR):  # files that are not 16 kHz are read whole and resampled before cutting
        x = load(row)
        if len(x) >= n:
            s = int(rng.integers(0, len(x) - n + 1))
            return x[s:s + n]
        total = -1
    elif total >= n:
        best, best_e = None, -1.0
        for _ in range(tries):
            s = int(rng.integers(0, total - n + 1))
            x = load(row, s, n)
            if len(x) < n:
                x = np.pad(x, (0, n - len(x)))
            e = float(np.mean(x ** 2))
            if e > best_e:
                best, best_e = x, e
        return best
    if total != -1:
        x = load(row)
    if len(x) == 0:
        return np.zeros(n, np.float32)
    if len(x) >= n:  # duration rounding error
        s = int(rng.integers(0, len(x) - n + 1))
        return x[s:s + n]
    if mode == "tile":
        reps = int(np.ceil(n / len(x))) + 1
        x = np.tile(x, reps)
        s = int(rng.integers(0, len(x) - n + 1))
        return x[s:s + n]
    out = np.zeros(n, np.float32)
    s = int(rng.integers(0, n - len(x) + 1))
    out[s:s + len(x)] = x
    return out


# ------------------------------------------------------------------ signal utilities
def rms_db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)


def frame_db(x):
    m = len(x) // FR
    e = (np.asarray(x[:m * FR], np.float64).reshape(m, FR) ** 2).mean(1)
    return 10 * np.log10(e + 1e-12)


def active_db(x, mask):
    """Level over active frames only."""
    fdb = frame_db(x)
    m = mask[:len(fdb)]
    if m.sum() == 0:
        return rms_db(x)
    return 10 * np.log10(np.mean(10 ** (fdb[m] / 10)) + 1e-12)


def gain_to(x, cur_db, target_db):
    return x * np.float32(10 ** ((target_db - cur_db) / 20))


def get_rir(rng, split, types, drr):
    rows = rows_of("rir", split, types)
    r = rows[rng.integers(len(rows))]
    h = load(r)[: int(0.8 * SR)].astype(np.float64)
    d = int(np.argmax(np.abs(h)))
    cut = d + 40  # direct sound = within 2.5 ms after the peak
    hd, hr = h.copy(), h.copy()
    hd[cut:] = 0
    hr[:cut] = 0
    ed, er = np.sum(hd ** 2), np.sum(hr ** 2) + 1e-12
    g = np.sqrt(ed / (er * 10 ** (drr / 10)))  # scale to the target direct-to-reverberant ratio (DRR)
    h = hd + g * hr
    h = h[max(0, d - 8):]
    h /= np.abs(h).max() + EPS
    return h.astype(np.float32), r["attr"]


def reverb(x, h):
    return fftconvolve(x, h)[: len(x)].astype(np.float32)


def tv_effect(rng, x):
    """Simulate playback through a TV / loudspeaker: band-pass + compression."""
    lo, hi = rng.uniform(120, 300), rng.uniform(4000, 7000)
    y = sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), x)
    drive = rng.uniform(1.0, 4.0)
    return np.tanh(drive * y / (np.abs(y).max() + EPS)).astype(np.float32)


def peaking(x, f0, gain_db, q):
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    al = np.sin(w0) / (2 * q)
    b = np.array([1 + al * a_, -2 * np.cos(w0), 1 - al * a_])
    a = np.array([1 + al / a_, -2 * np.cos(w0), 1 - al / a_])
    return lfilter(b / a[0], a / a[0], x)


def low_shelf_boost(x, fc, gain_db):
    """Proximity effect: low frequencies get thicker when the mouth is close to the mic.
    Approximated by adding back (low-passed component × gain)."""
    low = sosfilt(butter(2, fc, "lowpass", fs=SR, output="sos"), x)
    return x + (10 ** (gain_db / 20) - 1) * low


def device_noise(rng, n):
    """Generate device self-noise from the spectrum measured on the watch, with a random tilt of ±3 dB/octave (it differs between devices)."""
    f = np.fft.rfftfreq(n, 1 / SR)
    lf = np.log2(np.maximum(f, 40.0))
    shape = np.interp(lf, np.log2(DEV_BANDS), DEV_DBHZ) + rng.uniform(-3, 3) * (lf - np.log2(1000))
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * 10 ** (shape / 20)
    x = np.fft.irfft(spec, n)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-30)              # normalise first: the raw level is far below rms_db's 1e-12 floor, so gain_to alone would under-amplify
    return gain_to(x, 0.0, rng.uniform(*DEV_NOISE_DB))


def colored_noise(rng, n):
    """Coloured noise (tilt of -6 to -1 dB/octave); half the time a few low-frequency hum tones (fan / mains) are added."""
    f = np.fft.rfftfreq(n, 1 / SR)
    lf = np.log2(np.maximum(f, 30.0) / 1000)
    shape = rng.uniform(-6, -1) * lf
    if rng.random() < 0.5:                                   # roll off the highs a bit more; room sound is mostly dull
        shape -= np.maximum(0, np.log2(np.maximum(f, 1) / rng.uniform(1500, 5000))) * rng.uniform(3, 12)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * 10 ** (shape / 20)
    x = np.fft.irfft(spec, n)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-30)
    if rng.random() < 0.5:
        t = np.arange(n) / SR
        base = rng.uniform(45, 130)
        hum = sum(rng.uniform(0.2, 1) * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6.3)) for k in range(1, int(rng.integers(2, 6))))
        x = x + hum / (np.sqrt(np.mean(hum ** 2)) + EPS) * 10 ** (rng.uniform(-12, 3) / 20)
    return x.astype(np.float32)


def room_floor(rng, split, n, meta):
    """Room noise floor (the sound of a room when it is quiet), at level LEVEL["silence_ambient"].
    One of three sources, so the model does not memorise one particular room."""
    u = rng.random()
    kind = "synth"
    x = None
    if u < 0.35 and rows_of("watchbg", split, ["watch_quiet"]):
        rows = rows_of("watchbg", split, ["watch_quiet"])
        r = rows[rng.integers(len(rows))]
        x = read_seg(rng, r, n, mode="tile")
        kind = "watch"
        meta["src"].append(r["attr"])
    elif u < 0.7:
        rows = rows_of("noise", split, ["musan_noise"])
        r = rows[rng.integers(len(rows))]
        x = read_seg(rng, r, n, mode="tile")
        if rms_db(x) > -95:
            x = sosfilt(butter(2, rng.uniform(800, 4000), "lowpass", fs=SR, output="sos"), x).astype(np.float32)
            kind = "musan_lp"
            meta["src"].append(r["attr"])
        else:
            x = None
    if x is None or rms_db(x) < -95:
        x = colored_noise(rng, n)
        kind = "synth"
    lv = rng.uniform(*LEVEL["silence_ambient"])
    meta["floor"] = {"kind": kind, "db": round(float(lv), 1)}
    return gain_to(x, rms_db(x), lv)


# ------------------------------------------------------------------ source components
def pick_speech(rng, split, n, min_active=0.4):
    """Pick a Chinese utterance and cut a PRE+n segment in which at least 40% of the frames in the last n samples
    are speech. Returns (segment, frame mask, attr)."""
    rows = rows_of("speech", split)
    nf = n // FR
    for _ in range(40):
        r = rows[rng.integers(len(rows))]
        x = load(r)
        if len(x) < n:
            continue
        fdb = frame_db(x)
        act = fdb > max(fdb.max() - 30, -65)
        c = np.concatenate([[0], np.cumsum(act)])
        frac = (c[nf:] - c[:-nf]) / nf
        cands = np.flatnonzero(frac >= min_active)
        if len(cands) == 0:
            continue
        i = int(cands[rng.integers(len(cands))])
        s = i * FR
        seg = x[max(0, s - PRE): s + n]
        if s < PRE:
            seg = np.pad(seg, (PRE - s, 0))
        if len(seg) < PRE + n:
            seg = np.pad(seg, (0, PRE + n - len(seg)))
        return seg.astype(np.float32), act[i:i + nf], r["attr"]
    raise RuntimeError("no suitable speech segment found")


def noise_bed(rng, split, m, k=None, loud=False, meta=None):
    """1 to 3 noise sources summed, length m. Wind noise gets no reverberation (wind blows directly on the mic)."""
    if k is None:
        k = 1 if rng.random() < 0.6 else (2 if rng.random() < 0.8 else 3)
    total = np.zeros(m, np.float32)
    for _ in range(k):
        for _try in range(5):
            we = rows_of("watchbg", split, ["watch_event"]) if calibrated() else []
            if we and rng.random() < WATCH_EVENT_P:     # v2: occasionally use sound events recorded with the watch (keyboard / footsteps ...)
                g, r = "watch_event", we[rng.integers(len(we))]
            else:
                g, r = pick_group(rng, "noise", split, NOISE_GROUP_W)
            mode = "tile" if g in ("wind", "musan_noise", "watch_event") else "place"
            x = read_seg(rng, r, m, mode=mode, tries=3 if loud else 1)
            if rms_db(x) > -90:
                break
        if g not in ("wind", "watch_event") and rng.random() < 0.4:   # real recordings already contain room reverberation
            h, ra = get_rir(rng, split, ["smallroom", "mediumroom"], rng.uniform(-5, 10))
            x = reverb(x, h)
            if meta is not None:
                meta["src"].append(ra)
        x = gain_to(x, rms_db(x), rng.uniform(-12, 0))
        total += x
        if meta is not None:
            meta["src"].append(r["attr"])
            meta.setdefault("noise_groups", []).append(g)
    return total


def add_bg(rng, split, y, sig_db, snr, meta, kind="noise"):
    n = len(y)
    if kind == "noise":
        b = noise_bed(rng, split, PRE + n, meta=meta)[-n:]
    else:  # music
        g, r = pick_group(rng, "music", split, MUSIC_GROUP_W)
        b = read_seg(rng, r, n, mode="tile")
        meta["src"].append(r["attr"])
    if rms_db(b) < -95:
        return y
    meta.setdefault("bg", []).append({"kind": kind, "snr": round(float(snr), 1)})
    return y + gain_to(b, rms_db(b), sig_db - snr)


def other_speech(rng, split, n, meta, far=True):
    """Another (more distant) talker, used for overlap.
    Returns a signal of length n whose level is not yet set, and its active-frame level."""
    seg, mask, a = pick_speech(rng, split, n, min_active=0.3)
    if far:
        h, ra = get_rir(rng, split, ["mediumroom", "largeroom"], rng.uniform(-10, 2))
    else:
        h, ra = get_rir(rng, split, ["smallroom", "mediumroom"], rng.uniform(0, 10))
    x = reverb(seg, h)[-n:]
    meta["src"] += [a, ra]
    return x, active_db(x, mask)


# ------------------------------------------------------------------ per-class recipes
def make_silence(rng, split, n, meta):
    if calibrated():
        return room_floor(rng, split, n, meta), None
    y = np.zeros(n, np.float32)
    if rng.random() < 0.6:
        b = noise_bed(rng, split, n, k=1, meta=meta)
        if rms_db(b) > -95:
            y = gain_to(b, rms_db(b), rng.uniform(*LEVEL["silence_ambient"]))
    return y, None


def make_noise(rng, split, n, meta):
    for _ in range(5):
        y = noise_bed(rng, split, PRE + n, loud=True, meta=meta)[-n:]
        if rms_db(y) > -85:
            break
    return gain_to(y, rms_db(y), rng.uniform(*LEVEL["noise"])), None


def make_music(rng, split, n, meta):
    g, r = pick_group(rng, "music", split, MUSIC_GROUP_W)
    x = read_seg(rng, r, PRE + n, mode="tile", tries=2)
    meta["src"].append(r["attr"])
    if rng.random() < 0.7:  # played back through a loudspeaker
        h, ra = get_rir(rng, split, ["smallroom", "mediumroom", "largeroom"], rng.uniform(-5, 10))
        x = reverb(x, h)
        meta["src"].append(ra)
    y = x[-n:]
    lvl = rng.uniform(*LEVEL["music"])
    y = gain_to(y, rms_db(y), lvl)
    if rng.random() < 0.7:
        y = add_bg(rng, split, y, lvl, rng.uniform(5, 30), meta)
    return y, None


def make_far(rng, split, n, meta):
    mode = rng.choice(["tv", "room", "babble"], p=[0.35, 0.40, 0.25])
    meta["mode"] = str(mode)
    if mode == "babble":
        rows = rows_of("babble", split)
        r = rows[rng.integers(len(rows))]
        x = read_seg(rng, r, PRE + n, mode="tile", tries=2)
        meta["src"].append(r["attr"])
        if rng.random() < 0.5:
            h, ra = get_rir(rng, split, ["mediumroom", "largeroom"], rng.uniform(-10, 2))
            x = reverb(x, h)
            meta["src"].append(ra)
        y = x[-n:]
        cur = rms_db(y)
    else:
        seg, mask, a = pick_speech(rng, split, n)
        meta["src"].append(a)
        if mode == "tv":
            seg = tv_effect(rng, seg)
        h, ra = get_rir(rng, split, ["mediumroom", "largeroom"], rng.uniform(-10, 2))
        meta["src"].append(ra)
        y = reverb(seg, h)[-n:]
        cur = active_db(y, mask)
        if rng.random() < 0.3:  # someone else is also talking in the distance
            o, od = other_speech(rng, split, n, meta, far=True)
            y = y + gain_to(o, od, cur - rng.uniform(0, 8))
    lvl = rng.uniform(*LEVEL["far_speech"])
    y = gain_to(y, cur, lvl)
    if rng.random() < 0.8:
        y = add_bg(rng, split, y, lvl, rng.uniform(0, 20), meta)
    if rng.random() < 0.1:
        y = add_bg(rng, split, y, lvl, rng.uniform(5, 20), meta, kind="music")
    return y, None


def make_near(rng, split, n, meta):
    seg, mask, a = pick_speech(rng, split, n)
    drr = rng.uniform(0, 10)
    h, ra = get_rir(rng, split, ["smallroom", "mediumroom"], drr)
    meta["src"] += [a, ra]
    meta["drr"] = round(float(drr), 1)
    y = reverb(seg, h)[-n:]
    cur = active_db(y, mask)
    lvl = rng.uniform(*LEVEL["near_other"])
    y = gain_to(y, cur, lvl)
    if rng.random() < 0.25:
        o, od = other_speech(rng, split, n, meta, far=True)
        y = y + gain_to(o, od, lvl - rng.uniform(10, 20))
    if rng.random() < 0.85:
        y = add_bg(rng, split, y, lvl, rng.uniform(-3, 25), meta)
    if rng.random() < 0.1:
        y = add_bg(rng, split, y, lvl, rng.uniform(5, 25), meta, kind="music")
    return y, None


def make_wearer(rng, split, n, meta):
    seg, mask, a = pick_speech(rng, split, n)
    meta["src"].append(a)
    if rng.random() < 0.5:
        drr = rng.uniform(12, 25)
        h, ra = get_rir(rng, split, ["smallroom", "mediumroom"], drr)
        seg = reverb(seg, h)
        meta["src"].append(ra)
        meta["drr"] = round(float(drr), 1)
    if rng.random() < 0.5:
        seg = low_shelf_boost(seg, rng.uniform(200, 400), rng.uniform(2, 6)).astype(np.float32)
    y = seg[-n:]
    cur = active_db(y, mask)
    lvl = rng.uniform(*LEVEL["wearer"])
    y = gain_to(y, cur, lvl)
    if rng.random() < 0.3:  # someone nearby is also talking while the wearer speaks
        far = rng.random() < 0.5
        o, od = other_speech(rng, split, n, meta, far=far)
        y = y + gain_to(o, od, lvl - rng.uniform(6, 20))
    if rng.random() < 0.85:
        y = add_bg(rng, split, y, lvl, rng.uniform(-5, 30), meta)
    if rng.random() < 0.1:
        y = add_bg(rng, split, y, lvl, rng.uniform(5, 25), meta, kind="music")
    return y, {"clip": rng.random() < 0.06}


RECIPES = {"silence": make_silence, "noise": make_noise, "music": make_music,
           "far_speech": make_far, "near_other": make_near, "wearer": make_wearer}


# ------------------------------------------------------------------ v3: label speech by whether it is clear
LABELS_V3 = ["silence", "noise", "music", "unclear_speech", "clear_speech"]
ESTOI_CLEAR = 0.5       # ≥ this counts as clear speech (updated after calibration with calib_clarity.py)
ESTOI_UNCLEAR = 0.35    # ≤ this counts as unclear speech; clips in between are rejected to avoid ambiguous labels
V3_LONG = 3.0           # synthesise this many seconds first to compute ESTOI (1 s is too short: often too little is left without the silent frames)
# styles: level (active frames, dBFS), DRR, rooms, probability of the loudspeaker-playback effect, background SNR
STYLES = {
    "wearer":  dict(lvl=(-36, -14), drr=(8, 25), rooms=["smallroom", "mediumroom"], tv=0.0, snr=(-5, 30)),
    "near":    dict(lvl=(-48, -26), drr=(-2, 12), rooms=["smallroom", "mediumroom"], tv=0.0, snr=(-5, 30)),
    "meeting": dict(lvl=(-56, -36), drr=(-8, 6), rooms=["mediumroom", "largeroom"], tv=0.0, snr=(0, 30)),
    "media":   dict(lvl=(-56, -30), drr=(-4, 15), rooms=["smallroom", "mediumroom"], tv=1.0, snr=(0, 30)),
    "far":     dict(lvl=(-62, -42), drr=(-12, 2), rooms=["mediumroom", "largeroom"], tv=0.3, snr=(-5, 20)),
    # v3b: quiet but clear. In recording session 1, 47% of the seconds with correctly transcribed characters are below -45 dB,
    # while only 19% of v3 "clear speech" is below -45 dB. The idea was that the model had learned "quiet = unclear";
    # retraining with this style did not help (see the paper).
    "quiet":   dict(lvl=(-60, -44), drr=(-4, 10), rooms=["smallroom", "mediumroom", "largeroom"], tv=0.3, snr=(8, 30)),
}
STYLE_W = {"clear_speech": {"wearer": 0.2, "near": 0.3, "meeting": 0.25, "media": 0.25},
           "unclear_speech": {"far": 0.4, "meeting": 0.2, "media": 0.15, "near": 0.15, "babble": 0.1}}   # crowd babble is accepted on the first draw, so give it a lower weight


def use_v3_labels():
    LABELS[:] = LABELS_V3
    KEEP.clear()
    KEEP.add("clear_speech")


def set_quiet_clear(w):
    """v3b: add a "quiet but clear" style to "clear speech" with share w (the other styles are scaled down proportionally)."""
    if w:
        base = {"wearer": 0.2, "near": 0.3, "meeting": 0.25, "media": 0.25}
        STYLE_W["clear_speech"] = {**{k: v * (1 - w) for k, v in base.items()}, "quiet": float(w)}


def set_estoi_thr(lo, hi):
    global ESTOI_UNCLEAR, ESTOI_CLEAR
    if lo is not None:
        ESTOI_UNCLEAR = float(lo)
    if hi is not None:
        ESTOI_CLEAR = float(hi)


def calibrated():
    return CFG.get("profile") in ("v2", "v3")


def media_effect(rng, x):
    """Played back through a phone / computer loudspeaker: band-pass + light compression
    (lighter than tv_effect; videos and voice messages are mostly still quite clear)."""
    lo, hi = rng.uniform(150, 500), rng.uniform(3500, 7500)
    y = sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), x)
    drive = rng.uniform(0.5, 2.5)
    return (np.tanh(drive * y / (np.abs(y).max() + EPS)) / np.tanh(drive)).astype(np.float32)


def make_speech_v3(rng, split, n, meta, style, hard):
    """Returns (mixture, clean reference or None, active-frame mask).
    hard = when the target is "unclear speech", the nearby styles get much heavier background noise."""
    if style == "babble":
        rows = rows_of("babble", split)
        r = rows[rng.integers(len(rows))]
        x = read_seg(rng, r, PRE + n, mode="tile", tries=2)
        meta["src"].append(r["attr"])
        h, ra = get_rir(rng, split, ["mediumroom", "largeroom"], rng.uniform(-10, 4))
        meta["src"].append(ra)
        y = reverb(x, h)[-n:]
        y = gain_to(y, rms_db(y), rng.uniform(-60, -30))
        if rng.random() < 0.6:
            y = add_bg(rng, split, y, rms_db(y), rng.uniform(0, 20), meta)
        return y, None, np.ones(n // FR, bool)
    st = STYLES[style]
    seg, mask, a = pick_speech(rng, split, n)
    meta["src"].append(a)
    ref = seg[-n:].copy()
    x = seg
    if rng.random() < st["tv"]:
        x = media_effect(rng, x) if style in ("media", "quiet") else tv_effect(rng, x)
        meta["tv"] = True
    if style == "wearer" and rng.random() < 0.5:
        x = low_shelf_boost(x, rng.uniform(200, 400), rng.uniform(2, 6)).astype(np.float32)
    drr = rng.uniform(*st["drr"])
    h, ra = get_rir(rng, split, st["rooms"], drr)
    meta["src"].append(ra)
    y = reverb(x, h)[-n:]
    lvl = rng.uniform(*st["lvl"])
    y = gain_to(y, active_db(y, mask), lvl)
    if CFG.get("estoi_ref") == "rev":                         # v3c: clarity is computed against the reverberant speech;
        # reverberation alone does not count as unclear, only being masked by noise / other sounds does
        ref = y.copy()
    meta.update({"drr": round(float(drr), 1), "lvl": round(float(lvl), 1)})
    if rng.random() < 0.25:                                   # someone else is also talking nearby (more quietly)
        o, od = other_speech(rng, split, n, meta, far=rng.random() < 0.6)
        y = y + gain_to(o, od, lvl - rng.uniform(3, 20))
    if rng.random() < 0.85 or (hard and style != "far"):
        snr = rng.uniform(-12, 5) if hard and style != "far" else rng.uniform(*st["snr"])
        y = add_bg(rng, split, y, lvl, snr, meta)
    if rng.random() < 0.1:
        y = add_bg(rng, split, y, lvl, rng.uniform(0, 25), meta, kind="music")
    return y, ref, mask


def make_speech_task_v3(rng, split, label, n):
    """Rejection sampling: synthesise V3_LONG seconds, accept only if ESTOI falls in the range of the target class,
    then cut the n samples with the most speech."""
    from pystoi import stoi
    nl = int(V3_LONG * SR)
    w = STYLE_W[label]
    names = list(w)
    pw = np.array([w[k] for k in names], float)
    for t in range(20):
        style = names[rng.choice(len(names), p=pw / pw.sum())]
        meta = {"src": [], "style": style}
        y, ref, mask = make_speech_v3(rng, split, nl, meta, style, hard=label == "unclear_speech")
        if rng.random() < FLOOR_P:
            y = y + room_floor(rng, split, nl, meta)
        y = mic_sim(rng, y, {"clip": style == "wearer" and rng.random() < 0.06}, meta)
        if ref is None:
            e = 0.0
        else:
            e = float(stoi(ref, y, SR, extended=True))
            if e < 1e-3:                                      # pystoi returns 1e-5 when there are too few frames; treat it as not computed
                continue
        if (label == "clear_speech" and e >= ESTOI_CLEAR) or (label == "unclear_speech" and e <= ESTOI_UNCLEAR):
            nf = n // FR
            c = np.concatenate([[0], np.cumsum(mask[: len(y) // FR])])
            best = int(np.argmax(c[nf:] - c[:-nf])) if len(c) > nf else 0
            meta.update({"estoi": round(e, 3), "tries": t + 1})
            return y[best * FR: best * FR + n], meta
    return None, None


# ------------------------------------------------------------------ microphone simulation
def mic_sim(rng, y, flags, meta):
    """Simulate differences between microphones / boards: overall gain, high-pass and low-pass, frequency-response
    ripple, noise floor, and occasional clipping (which happens when the ES7210 gain is set high)."""
    n = len(y)
    v2 = calibrated()
    y = y.astype(np.float64) * 10 ** (rng.uniform(-6, 6) / 20 if v2 else rng.uniform(-4, 4) / 20)
    y = sosfilt(butter(2, rng.uniform(60, 200), "highpass", fs=SR, output="sos"), y)
    if rng.random() < 0.7:
        y = sosfilt(butter(4, rng.uniform(5500, 7800), "lowpass", fs=SR, output="sos"), y)
    if rng.random() < 0.7:
        y = peaking(y, rng.uniform(800, 5000), rng.uniform(-5, 5), rng.uniform(0.7, 2.0))
    if v2:
        dn = device_noise(rng, n)
        meta["dev_db"] = round(float(rms_db(dn)), 1)
        y = y + dn
    else:
        y = y + rng.standard_normal(n) * 10 ** (rng.uniform(-90, -78) / 20)
    if flags and flags.get("clip"):
        y = y * rng.uniform(1.5, 4.0) / (np.abs(y).max() + EPS)
        meta["clipped"] = True
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ tasks
def make_one(task):
    split, label, idx = task
    li = LABELS.index(label)
    rng = np.random.default_rng([CFG["seed"], SPLITS.index(split), li, idx])
    n = int(CFG["dur"] * SR)
    meta = {"src": []}
    if label in ("clear_speech", "unclear_speech"):
        for attempt in range(3):
            try:
                y, meta = make_speech_task_v3(rng, split, label, n)
                if y is not None:
                    break
            except Exception as e:  # noqa: BLE001
                meta = {"src": [], "err": repr(e)[:120]}
        else:
            return None
        if y is None:
            return None
        fname = f"{split}/{label}/{label}_{idx:06d}.wav"
        write_wav(CFG["out"] / fname, y)
        return {"file": fname, "split": split, "label": label, "label_id": li, "keep": int(label in KEEP),
                "rms_db": round(float(rms_db(y)), 1), "meta": json.dumps(meta, ensure_ascii=False)}
    for attempt in range(5):
        try:
            y, flags = RECIPES[label](rng, split, n, meta)
            break
        except Exception as e:  # noqa: BLE001
            meta = {"src": [], "retry": attempt + 1, "err": repr(e)[:120]}
    else:
        return None
    if calibrated() and label != "silence" and rng.random() < FLOOR_P:
        y = y + room_floor(rng, split, n, meta)
    y = mic_sim(rng, y, flags, meta)
    fname = f"{split}/{label}/{label}_{idx:06d}.wav"
    write_wav(CFG["out"] / fname, y)
    return {"file": fname, "split": split, "label": label, "label_id": li, "keep": int(label in KEEP),
            "rms_db": round(float(rms_db(y)), 1), "meta": json.dumps(meta, ensure_ascii=False)}


def write_attribution(out, rows):
    used = set()
    for r in rows:
        used.update(json.loads(r["meta"])["src"])
    sel = {}
    p = RAW / "fsd50k" / "selection.csv"
    if p.exists():
        sel = {r["fname"]: r for r in read_csv(p)}
    att = []
    for a in sorted(used):
        if a.startswith("fsd50k/"):
            s = sel.get(a.split("/", 1)[1], {})
            att.append({"attr": a, "dataset": "FSD50K", "license": s.get("license", ""),
                        "uploader": s.get("uploader", ""), "title": s.get("title", ""),
                        "url": s.get("freesound_url", "")})
        elif a.startswith("musan/"):
            att.append({"attr": a, "dataset": "MUSAN", "license": "CC/PD per file (see MUSAN LICENSE files)"})
        elif a.startswith("aishell/"):
            att.append({"attr": a, "dataset": "AISHELL-1", "license": "Apache-2.0"})
        elif a.startswith("slr28/"):
            att.append({"attr": a, "dataset": "OpenSLR SLR28 simulated RIR", "license": "Apache-2.0"})
        elif a.startswith("watch/"):
            att.append({"attr": a, "dataset": "device recordings (private, not released)", "license": "private"})
        elif a.startswith("wind/"):
            att.append({"attr": a, "dataset": "SC-Wind-Noise-Generator (synthetic)", "license": "MIT (code)"})
    write_csv(out / "ATTRIBUTION.csv", att, ["attr", "dataset", "license", "uploader", "title", "url"])
    return Counter(a["dataset"] for a in att)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--per-class", type=int, default=8000, help="clips per class for train")
    ap.add_argument("--per-class-eval", type=int, default=1000, help="clips per class for val/test")
    ap.add_argument("--dur", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--profile", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--estoi-clear", type=float, default=None, help="v3: ESTOI ≥ this counts as clear speech")
    ap.add_argument("--estoi-unclear", type=float, default=None, help="v3: ESTOI ≤ this counts as unclear speech")
    ap.add_argument("--estoi-ref", default="dry", choices=["dry", "rev"], help="v3c: ESTOI reference; rev = reverberant speech (reverberation does not count as unclear)")
    ap.add_argument("--quiet-clear", type=float, default=0.0, help="v3b: share of the 'quiet but clear' style within clear speech")
    args = ap.parse_args()
    set_estoi_thr(args.estoi_unclear, args.estoi_clear)
    set_quiet_clear(args.quiet_clear)
    if args.profile in ("v2", "v3"):
        LEVEL.update(LEVEL_V2)
    if args.profile == "v3":
        use_v3_labels()

    out = MIX / args.version
    cfg = {"seed": args.seed, "dur": args.dur, "out": out, "profile": args.profile,
           "estoi_clear": args.estoi_clear, "estoi_unclear": args.estoi_unclear, "quiet_clear": args.quiet_clear, "estoi_ref": args.estoi_ref}
    tasks = [(sp, lb, i) for sp in SPLITS for lb in LABELS
             for i in range(args.per_class if sp == "train" else args.per_class_eval)]
    log(f"mixing {len(tasks)} clips → {out} ({args.workers} processes)")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(cfg,)) as ex:
        for i, r in enumerate(ex.map(make_one, tasks, chunksize=64), 1):
            if r is not None:
                rows.append(r)
            if i % 5000 == 0:
                log(f"  {i}/{len(tasks)}, {i / (time.time() - t0):.0f} clips/s")
    fields = ["file", "split", "label", "label_id", "keep", "rms_db", "meta"]
    for sp in SPLITS:
        write_csv(out / f"{sp}.csv", [r for r in rows if r["split"] == sp], fields)
    att = write_attribution(out, rows)
    stat = defaultdict(list)
    for r in rows:
        stat[(r["split"], r["label"])].append(r["rms_db"])
    summary = {"version": args.version, "profile": args.profile, "estoi_thr": [ESTOI_UNCLEAR, ESTOI_CLEAR] if args.profile == "v3" else None, "dur": args.dur, "seed": args.seed, "n": len(rows),
               "failed": len(tasks) - len(rows), "labels": LABELS, "keep": sorted(KEEP), "level_ranges": LEVEL,
               "per_split_label": {f"{s}/{lb}": {"n": len(v), "rms_db_median": float(np.median(v))}
                                   for (s, lb), v in sorted(stat.items())},
               "sources_used": dict(att)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"done: {len(rows)} clips, {len(tasks) - len(rows)} failed, took {time.time() - t0:.0f}s; sources used: {dict(att)}")


if __name__ == "__main__":
    main()
