"""Keep-fraction metric for a pre-transcription gate, as used in the Wren paper.

Everything works on per-second arrays for one or more recording segments:

    score[t]  detector score for second t (higher means keep)
    good[t]   number of good characters whose word midpoint falls in second t
    bad[t]    number of bad characters (optional)

A second is kept when the highest score within +/- w seconds is at or above the threshold.
For a retention target R, the metric is the smallest share of seconds kept at which at least
R of the good characters fall in kept seconds. The threshold is swept over every distinct
score value, several segments share one threshold, and the window does not cross segment
boundaries.

Run this file to see the functions on synthetic data.
"""
import numpy as np

TARGETS = (0.90, 0.95, 0.98)


def window_max(score, w):
    """Highest score within +/- w seconds of each second (w = 0 returns the score itself)."""
    score = np.asarray(score, np.float64)
    if w == 0:
        return score
    pad = np.concatenate([np.full(w, -np.inf), score, np.full(w, -np.inf)])
    return np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1).max(1)


def pooled(scores, w):
    """Windowed scores of several segments, concatenated. The window stays inside each segment."""
    return np.concatenate([window_max(s, w) for s in scores])


def smooth(score, n=3):
    """Centred n-second mean of the score (zero-padded at the ends)."""
    s = np.concatenate([np.zeros(n // 2), np.asarray(score, np.float64), np.zeros(n - 1 - n // 2)])
    return np.convolve(s, np.ones(n) / n, mode="valid")


def tradeoff(m, good, bad=None, weights=None):
    """Sweep the threshold over every distinct value of m, from high to low.

    Returns (kept_pct, retained, threshold[, bad_pct]), one entry per distinct threshold.
    `weights` gives each second a weight; the bootstrap uses it.
    """
    order = np.argsort(-m, kind="stable")
    ms = m[order]
    last = np.flatnonzero(np.r_[ms[1:] != ms[:-1], True])
    ws = np.ones(len(m)) if weights is None else weights[order]
    ck = np.cumsum(ws)
    cg = np.cumsum(ws * good[order])
    out = [ck[last] / ck[-1] * 100, cg[last] / cg[-1], ms[last]]
    if bad is not None:
        cb = np.cumsum(ws * bad[order])
        out.append(cb[last] / max(cb[-1], 1e-9) * 100)
    return out


def keep_fraction(scores, goods, targets=TARGETS, w=5, bads=None):
    """Audio kept (%) to retain each target share of good characters.

    scores, goods, bads: lists with one array per segment.
    Returns {"keep": [...], "threshold": [...], "bad": [...]}; "bad" is the share of bad characters passed.
    """
    m = pooled(scores, w)
    g = np.concatenate(goods)
    b = None if bads is None else np.concatenate(bads)
    t = tradeoff(m, g, b)
    i = [int(np.searchsorted(t[1], q - 1e-12)) for q in targets]
    out = {"keep": [float(x) for x in t[0][i]], "threshold": [float(x) for x in t[2][i]]}
    if b is not None:
        out["bad"] = [float(x) for x in t[3][i]]
    return out


def label_oracle(goods, w=5):
    """Share of audio (%) taken up by the seconds that contain good characters, plus the window.

    This corresponds to 100% retention. It is a reference point for scale, not a lower bound on keep_fraction().
    """
    return float(pooled([(np.asarray(g) > 0).astype(float) for g in goods], w).mean() * 100)


def at_threshold(scores, goods, threshold=0.5, w=5, bads=None):
    """Audio kept (%) and good characters retained (%) at a fixed threshold."""
    k = pooled(scores, w) >= threshold
    g = np.concatenate(goods)
    out = {"keep": float(k.mean() * 100), "retain": float(g[k].sum() / g.sum() * 100)}
    if bads is not None:
        b = np.concatenate(bads)
        out["bad"] = float(b[k].sum() / max(b.sum(), 1) * 100)
    return out


def block_bootstrap_diff(scores_a, scores_b, goods, block_sec, w=5, targets=TARGETS, n_boot=2000, seed=0):
    """Block bootstrap of keep_fraction(a) - keep_fraction(b), in percentage points.

    Each segment is cut into blocks of block_sec seconds (the remainder joins the last block).
    Blocks are resampled with replacement; a block drawn k times gives its seconds weight k.
    The windowed scores are computed once on the unresampled recording.
    Returns the difference on the full data and the 2.5 / 97.5 percentiles over the resamples.
    """
    g = np.concatenate(goods)
    blocks, offset = [], 0
    for a in goods:
        n = max(1, len(a) // block_sec)
        blocks.append(np.minimum(np.arange(len(a)) // block_sec, n - 1) + offset)
        offset += n
    blocks = np.concatenate(blocks)
    n_blocks = offset
    pre = []
    for scores in (scores_a, scores_b):
        m = pooled(scores, w)
        order = np.argsort(-m, kind="stable")
        ms = m[order]
        pre.append((np.flatnonzero(np.r_[ms[1:] != ms[:-1], True]), g[order], blocks[order]))

    def one(block_weight):
        out = []
        for last, go, bo in pre:
            ws = block_weight[bo]
            ck = np.cumsum(ws)
            cg = np.cumsum(ws * go)
            retained = cg[last] / cg[-1]
            kept = ck[last] / ck[-1] * 100
            out.append([kept[int(np.searchsorted(retained, q - 1e-12))] for q in targets])
        return out

    rng = np.random.default_rng(seed)
    full = np.array(one(np.ones(n_blocks)))
    bs = np.array([one(np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks).astype(np.float64)) for _ in range(n_boot)])
    d = bs[:, 0] - bs[:, 1]
    return {"blocks": int(n_blocks), "diff": [float(x) for x in full[0] - full[1]],
            "lo": [float(x) for x in np.percentile(d, 2.5, 0)], "hi": [float(x) for x in np.percentile(d, 97.5, 0)]}


def _demo():
    rng = np.random.default_rng(0)
    n = 6 * 3600
    speech = np.zeros(n, bool)
    for start in rng.integers(0, n - 60, 40):
        speech[start:start + rng.integers(5, 60)] = True
    good = np.where(speech, rng.poisson(3, n), 0).astype(float)
    sharp = np.clip(speech * 0.8 + rng.normal(0, 0.15, n), 0, 1)
    blurry = np.clip(speech * 0.5 + rng.normal(0, 0.25, n), 0, 1)
    print("label oracle (%):", round(label_oracle([good]), 2))
    for name, s in (("sharp detector", sharp), ("blurry detector", blurry)):
        print(name, "keeps (%) at 90/95/98:", [round(x, 2) for x in keep_fraction([s], [good])["keep"]])
    print("blurry, 3 s mean, no window:", [round(x, 2) for x in keep_fraction([smooth(blurry)], [good], w=0)["keep"]])
    b = block_bootstrap_diff([blurry], [sharp], [good], block_sec=1800, n_boot=200)
    print("blurry minus sharp, points:", [round(x, 2) for x in b["diff"]], "95% interval at 95%:", round(b["lo"][1], 2), "to", round(b["hi"][1], 2))


if __name__ == "__main__":
    _demo()
