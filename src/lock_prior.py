"""Learn from the user's locks: after a few bars are fixed by hand, favour the chords that usually
appear in the same song as the locked ones, in every bar.

Song-level chord prior, learned from the training labels only (one chord per bar), key-free:
    Q[q_l, interval, q_c] = average share of a song's bars that are chord c, over training songs
                            containing chord l, with interval = root(c) - root(l)
So "a song with a locked Am usually also has C and G, and many more Am bars" becomes
"minor chord l -> +3 major, +10 major, and l itself are common". Given the locked bars L:
    prior(c) = log( mean over locked bars l of Q[q_l, root(c) - root(l), q_c] )
    emission'(bar, c) = emission(bar, c) + w * prior(c)          (unlocked bars only)
then the plugin's Viterbi (lambda 0.25, locks as hard constraints) runs as before.
With no locks nothing changes.

Simulated user (no Cubase needed): goes through the song left to right and fixes the first bar
that is still wrong (locks it to the label), re-decodes, and repeats, k = 1..8 times.
Scored on the bars the user did not lock, bar-level (majority of confident beats, as in
progression.py). w is chosen on the validation reciters; the test reciters are scored once.

Usage: python src/lock_prior.py     -> outputs/lock_prior.json, models/lock_prior.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import progression as G
import train_chords as T
from evaluate import load_model
import repeats as R

REP = json.loads((T.MODELS / "repeats.json").read_text())
WIN, THR, MIN_GAP = REP["window_bars"], REP["threshold"], REP["min_gap_bars"]

KMAX = 8
WS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def fit_Q(tracks, alpha=0.01):
    S = np.zeros((2, 12, 2)); N = np.zeros(2)
    for t in tracks:
        lab = [c for c in G.bar_labels(t, G.bar_bounds(t)) if c >= 0]
        if not lab:
            continue
        share = np.zeros(24)
        for c, k in Counter(lab).items():
            share[c] = k / len(lab)
        for l in set(lab):
            N[l % 2] += 1
            for c in range(24):
                S[l % 2, (c // 2 - l // 2) % 12, c % 2] += share[c]
    Q = S / N[:, None, None] + alpha
    return Q / Q.sum((1, 2), keepdims=True)


def prior(Q, locks):
    if not locks:
        return np.zeros(24)
    p = np.zeros(24)
    for l in locks:
        for c in range(24):
            p[c] += Q[l % 2, (c // 2 - l // 2) % 12, c % 2]
    return np.log(p / len(locks))


def viterbi(E, locked, logM, lam):
    NEG = -1e9
    em = E.copy()
    for b, c in locked.items():
        em[b] = NEG; em[b, c] = 0.0
    D = em[0].copy(); back = []
    for e in em[1:]:
        S = D[:, None] + lam * logM
        back.append(S.argmax(0)); D = S.max(0) + e
    path = [int(D.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    return path[::-1]


def adapt(E0, locked, wrong_pred, ctx, Q, prm):
    """Emissions after the user's locks. prm: w (song chord prior), eta (per-song bias: the chord
    the user chose is pushed up, the one the model had there pushed down, in every bar),
    gamma (melody: bars whose +-2-bar melody resembles a locked bar's get that bar's chord)."""
    E = E0.copy()
    if not locked:
        return E
    if prm.get("w"):
        E += prm["w"] * prior(Q, list(locked.values()))
    if prm.get("eta"):
        for b, c in locked.items():
            E[:, c] += prm["eta"]
            if b in wrong_pred:
                E[:, wrong_pred[b]] -= prm["eta"]
    if prm.get("gamma"):
        n = len(E)
        for b, c in locked.items():
            sim = ctx @ ctx[b]
            far = np.abs(np.arange(n) - b) >= MIN_GAP
            E[:, c] += prm["gamma"] * np.where(far, np.clip(sim - THR, 0, None) / (1 - THR), 0)
    return E


def simulate(tracks, logps, Q, prm, logM, lam):
    """acc[k]: unlocked labelled bars right after k corrections (pooled over tracks)."""
    hits = np.zeros(KMAX + 1); tot = np.zeros(KMAX + 1)
    for t in tracks:
        bounds = G.bar_bounds(t)
        lab = np.array(G.bar_labels(t, bounds))
        E0 = np.stack([logps[t["name"]][s:e].mean(0) for s, e in bounds])
        ctx = R.bar_context(t, bounds, WIN)
        locked, wrong_pred = {}, {}
        for k in range(KMAX + 1):
            path = np.array(viterbi(adapt(E0, locked, wrong_pred, ctx, Q, prm), locked, logM, lam))
            free = (lab >= 0) & ~np.isin(np.arange(len(lab)), list(locked))
            hits[k] += (path[free] == lab[free]).sum(); tot[k] += free.sum()
            wrong = np.where(free & (path != lab))[0]
            if len(wrong):
                b = int(wrong[0])
                locked[b] = int(lab[b]); wrong_pred[b] = int(path[b])
    return hits / np.maximum(tot, 1), tot


def main():
    data = T.load_split()
    Q = fit_Q(data["train"])
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    lam = cal.get("progression_lambda", 0.25)
    logM = G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"]))
    model = load_model("gru")
    logps = {t["name"]: G.model_logp(model, t, cal["major_offset"]) for ts in (data["val"], data["test"]) for t in ts}

    grids = {"none": [{}],
             "song prior (w)": [{"w": w} for w in (0.1, 0.25, 0.5, 1.0)],
             "song bias (eta)": [{"eta": e} for e in (0.1, 0.25, 0.5, 1.0, 2.0)],
             "melody (gamma)": [{"gamma": g} for g in (0.5, 1.0, 2.0, 4.0, 8.0)]}
    res = {"lambda": lam, "kmax": KMAX, "val": {}, "test": {}}
    gain = lambda a: float(np.mean(a[1:6]))          # mean over k = 1..5 corrections
    best = {}
    for name, grid in grids.items():
        for prm in grid:
            acc, _ = simulate(data["val"], logps, Q, prm, logM, lam)
            res["val"][f"{name} {prm}"] = acc.round(4).tolist()
            print(f"val  {name:16s} {str(prm):16s} " + " ".join(f"{a:.3f}" for a in acc), flush=True)
            if name not in best or gain(acc) > best[name][1]:
                best[name] = (prm, gain(acc))
    # combination of the best settings of each, also checked on validation
    comb = {k: v for name in grids if name != "none" for k, v in best[name][0].items()}
    acc, _ = simulate(data["val"], logps, Q, comb, logM, lam)
    res["val"][f"combined {comb}"] = acc.round(4).tolist()
    print(f"val  {'combined':16s} {str(comb):16s} " + " ".join(f"{a:.3f}" for a in acc), flush=True)
    best["combined"] = (comb, gain(acc))
    chosen = max((b for b in best if b != "none"), key=lambda b: best[b][1])
    print("best per method on validation:", {k: v[0] for k, v in best.items()}, "| chosen:", chosen)
    for name in grids.keys() | {"combined"}:
        acc, tot = simulate(data["test"], logps, Q, best[name][0], logM, lam)
        res["test"][f"{name} {best[name][0]}"] = acc.round(4).tolist()
        res["test_bars"] = tot.astype(int).tolist()
        print(f"test {name:16s} {str(best[name][0]):16s} " + " ".join(f"{a:.3f}" for a in acc), flush=True)
    res["chosen"] = {"method": chosen, "params": best[chosen][0]}
    (T.ROOT / "outputs" / "lock_prior.json").write_text(json.dumps(res, indent=1))
    (T.MODELS / "lock_prior.json").write_text(json.dumps({"Q": Q.tolist(), **best[chosen][0],
        "note": "Q[q_locked][interval][q_chord], q 0=major 1=minor; fit on train split labels; params chosen on validation"}))
    # what Q says, for the report
    for q in (1, 0):
        top = sorted(((Q[q, i, r], i, r) for i in range(12) for r in range(2)), reverse=True)[:5]
        print(f"songs with a {'minor' if q else 'major'} chord X also use:",
              ", ".join(f"{'X' if i == 0 and r == q else f'+{i} ' + ('min' if r else 'maj')} {p:.0%}" for p, i, r in top))


if __name__ == "__main__":
    main()
