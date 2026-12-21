"""Shared configuration and helper functions. All scripts take their paths and constants from here."""
import csv
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from scipy.signal import resample_poly
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent.parent
# The data directory can be pointed elsewhere with the NF_DATA environment variable (e.g. to an external volume on macOS)
DATA = Path(os.environ.get("NF_DATA", ROOT / "data"))
if str(DATA).startswith("/Volumes/"):
    _vol = "/".join(str(DATA).split("/")[:3])
    if not os.path.ismount(_vol):
        sys.exit(f"external volume {_vol} is not mounted (run diskutil mount first); exiting so that data is not written to the internal disk")
RAW = DATA / "raw"
POOLS = DATA / "pools"
MIX = DATA / "mix"
THIRD = ROOT / "third_party"

SR = 16000

# Measured over a direct connection: the OpenSLR European mirror gave about 3 MB/s, the China mirror was very slow, the US mirror was unreachable
OPENSLR = "https://openslr.elda.org/resources"
# FSD50K uses the per-file mirror on hf-mirror, so only the clips that are needed get downloaded
FSD50K_HF = "https://hf-mirror.com/datasets/Fhrozen/FSD50k/resolve/main"

# only commercially usable licenses are accepted
FSD_OK_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def session():
    """Direct-connection session: ignores HTTP_PROXY from the environment (these sources are faster over a direct connection)."""
    s = requests.Session()
    s.trust_env = False
    retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    s.mount("http://", ad)
    s.mount("https://", ad)
    s.headers["User-Agent"] = "noisefilter-dataset-builder/0.1"
    return s


def split_of(key, val=0.1, test=0.1):
    """Stable train/val/test split by the hash of key: the same source file / speaker / room always lands in the same set."""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 2**32
    if h < test:
        return "test"
    if h < test + val:
        return "val"
    return "train"


def to_16k_mono(x, sr):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def write_wav(path, x):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), SR, subtype="PCM_16")


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class CountingReader:
    """Wraps a stream and counts the bytes read, to print download progress."""

    def __init__(self, raw, total, label, every=200 * 1024 * 1024):
        self.raw, self.total, self.label, self.every = raw, total, label, every
        self.n = 0
        self.next_report = every
        self.t0 = time.time()

    def read(self, size=-1):
        b = self.raw.read(size)
        self.n += len(b)
        if self.n >= self.next_report:
            self.next_report += self.every
            sp = self.n / max(time.time() - self.t0, 1e-6) / 1e6
            pct = 100 * self.n / self.total if self.total else 0
            log(f"{self.label}: {self.n/1e9:.2f}/{self.total/1e9:.2f} GB ({pct:.0f}%), {sp:.1f} MB/s")
        return b
