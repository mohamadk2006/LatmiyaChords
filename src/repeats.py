"""Can "same melody here as there" tell the plugin where a chord the user fixed should repeat?

For each bar, a context vector: the vocal pitch-class histogram of the bars around it
(bars b-k .. b+k, each bar = mean of its beats, centred by the track mean, concatenated).
Two bars at least 4 bars apart whose context vectors have cosine similarity >= thr are called
"repeats". Measured on labelled bars: how often do two repeats carry the same chord (precision),
compared with random pairs of bars in the same track (base rate), and how many bars find a repeat.

Window and threshold are chosen on train + validation; test is reported once.
Usage: python src/repeats.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import progression as G
import train_chords as T


def bar_context(t, bounds, k):
    h = t["x"][:, :24]
    B = np.stack([h[s:e].mean(0) for s, e in bounds])
    B = B - B.mean(0, keepdims=True)
    n = len(B)
    pad = np.vstack([np.zeros((k, 24)), B, np.zeros((k, 24))])
    C = np.stack([pad[i:i + 2 * k + 1].ravel() for i in range(n)])
    return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)


def pairs(tracks, k, min_gap=4):
    """(similarity, same chord?) for all labelled bar pairs at least min_gap bars apart."""
    sims, same, cover = [], [], []
    for t in tracks:
        bounds = G.bar_bounds(t)
        lab = np.array(G.bar_labels(t, bounds))
        C = bar_context(t, bounds, k)
        S = C @ C.T
        idx = np.where(lab >= 0)[0]
        for a in idx:
            others = idx[np.abs(idx - a) >= min_gap]
            others = others[others > a]
            sims.append(S[a, others]); same.append(lab[others] == lab[a])
        cover.append((S - np.eye(len(S)) * 9 + np.tril(np.ones_like(S)) * 0, lab, idx))
    return np.concatenate(sims), np.concatenate(same), cover


def coverage(cover, thr, min_gap=4):
    """Share of labelled bars that have at least one repeat at or above thr."""
    hit = n = 0
    for S, lab, idx in cover:
        for a in idx:
            far = np.abs(np.arange(len(S)) - a) >= min_gap
            n += 1; hit += (S[a, far] >= thr).any()
    return hit / max(n, 1)


if __name__ == "__main__":
    data = T.load_split()
    dev = data["train"] + data["val"]
    print("choosing on train + validation:")
    best = None
    for k in (0, 1, 2):
        s, y, cov = pairs(dev, k)
        base = y.mean()
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
            m = s >= thr
            if m.sum() < 200:
                continue
            prec, c = y[m].mean(), coverage(cov, thr)
            print(f"  window +-{k} bars, thr {thr:.1f}: same chord {prec:.1%} (random pairs {base:.1%}), "
                  f"{m.sum()} pairs, bars with a repeat {c:.0%}", flush=True)
            if prec >= 0.75 and (best is None or c > best[3]):
                best = (k, thr, prec, c)
    print("chosen:", best and {"window": best[0], "threshold": best[1], "precision": round(best[2], 3), "coverage": round(best[3], 3)})
    if best:
        k, thr = best[0], best[1]
        s, y, cov = pairs(data["test"], k)
        m = s >= thr
        print(f"TEST: same chord {y[m].mean():.1%} on {m.sum()} repeat pairs (random pairs {y.mean():.1%}); "
              f"bars with a repeat {coverage(cov, thr):.0%}")
        (T.MODELS / "repeats.json").write_text(json.dumps({"window_bars": k, "threshold": thr, "min_gap_bars": 4,
                                                            "dev_precision": best[2], "chosen_on": "train+val"}))
