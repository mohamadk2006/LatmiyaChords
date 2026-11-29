"""Progression model on top of the chord classifier (the HMM / Viterbi step of the design).

1. Transition model, learned from the training labels only, one chord per bar:
       P(next chord | current chord) = P(quality_next, interval | quality_now)
   where interval is the root movement in semitones (0-11). Counting movements instead of
   absolute chords makes it key-independent: "minor chord, then major chord 8 semitones up"
   is the same move in C#m (C#m -> A) as in Gm (Gm -> Eb).
2. Decoding: per bar, the classifier's average log-probability for each of the 24 chords
   (emission) plus lam * log P(transition); Viterbi picks the best whole sequence.
   lam is chosen on the validation reciters only.

Usage: python src/progression.py fit            # learn transitions -> models/progression.json
       python src/progression.py tune           # choose lam on validation, report test
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

BARS = json.loads((T.ROOT / "data" / "bars.json").read_text())
OUT = T.MODELS / "progression.json"
INTERVAL = ["stay/same root", "+1", "+2", "+3", "+4", "+5", "+6", "+7", "+8", "+9", "+10", "+11"]


def bar_bounds(t):
    """Bar segments (start, end) in beat indices, covering every beat of the track."""
    n = len(t["root"])
    st = [s for s in BARS[T.nf(t["name"])]["starts"] if 0 < s < n]
    edges = [0] + st + [n]
    return list(zip(edges[:-1], edges[1:]))


def bar_labels(t, bounds):
    """Majority label per bar from trusted beats (-1 if the bar has no clear label)."""
    lab = t["root"] * 2 + np.minimum(t["qual"], 1)
    out = []
    for s, e in bounds:
        m = t["ok_chord"][s:e]
        if m.sum() >= 2:
            c, k = Counter(lab[s:e][m]).most_common(1)[0]
            out.append(int(c) if k >= 0.5 * m.sum() else -1)
        else:
            out.append(-1)
    return out


def fit(tracks, alpha=1.0):
    """counts[q_now, interval, q_next] from consecutive labelled bars."""
    C = np.full((2, 12, 2), alpha)
    for t in tracks:
        lab = bar_labels(t, bar_bounds(t))
        for a, b in zip(lab, lab[1:]):
            if a >= 0 and b >= 0:
                C[a % 2, (b // 2 - a // 2) % 12, b % 2] += 1
    return C / C.sum((1, 2), keepdims=True)


def matrix(P):
    """24x24 log transition matrix from the key-independent table."""
    M = np.zeros((24, 24))
    for a in range(24):
        for b in range(24):
            M[a, b] = np.log(P[a % 2, (b // 2 - a // 2) % 12, b % 2])
    return M


def decode(logp, bounds, logM, lam):
    """logp: (beats, 24) log-probabilities. Returns one class per beat."""
    E = np.stack([logp[s:e].mean(0) for s, e in bounds])
    D = E[0].copy()
    back = []
    for e in E[1:]:
        S = D[:, None] + lam * logM
        back.append(S.argmax(0))
        D = S.max(0) + e
    path = [int(D.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    path = path[::-1]
    k = np.zeros(len(logp), int)
    for (s, e), c in zip(bounds, path):
        k[s:e] = c
    return k


def model_logp(predict, t, offset):
    lg = predict.logits(t).reshape(len(t["root"]), 24).copy()
    lg[:, 0::2] += offset
    return lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)


def make_predictor(predict, offset, logM, lam):
    cache = {}

    def f(t):
        if t["name"] not in cache:
            cache[t["name"]] = decode(model_logp(predict, t, offset), bar_bounds(t), logM, lam)
        k = cache[t["name"]]
        return k // 2, k % 2
    return f


if __name__ == "__main__":
    from evaluate import load_model
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tune"
    data = T.load_split()
    P = fit(data["train"])
    OUT.write_text(json.dumps({"P": P.tolist(), "note": "P[q_now][interval][q_next], q 0=major 1=minor; fit on train split"}))
    print("Most likely moves (from training labels):")
    for q in (1, 0):
        top = sorted(((P[q, i, r], i, r) for i in range(12) for r in range(2)), reverse=True)[:6]
        print(f"  after a {'minor' if q else 'major'} chord:",
              ", ".join(f"{INTERVAL[i]} {'minor' if r else 'major'} {p:.0%}" for p, i, r in top))
    if cmd == "fit":
        sys.exit()
    predict = load_model("gru")
    offset = json.loads((T.MODELS / "calibration.json").read_text())["major_offset"]
    logM = matrix(P)
    res = {}
    for lam in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        f = make_predictor(predict, offset, logM, lam)
        v, te = T.score(data["val"], f), T.score(data["test"], f)
        res[lam] = (v, te)
        print(f"lam {lam:4.2f} | val chord {v['chord']:.3f} | test chord {te['chord']:.3f} root {te['root']:.3f} non-majority {te['non_majority']:.3f}", flush=True)
    best = max(res, key=lambda l: res[l][0]["chord"])
    print("chosen on validation: lam", best)
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    cal["progression_lambda"] = best
    (T.MODELS / "calibration.json").write_text(json.dumps(cal))
