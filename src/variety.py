"""Chord variety of the old vs new (GCE) model, and fixes that restore variety.
Per song (bar level, as the plugin decodes): distinct chords, share of bars where the chord changes,
and bar accuracy vs the bar labels. Fixes tried on the new model (chosen on validation):
  lam : progression weight (lower = more changes)
  tau : song-prior correction, subtract tau * log(mean chord probability over the song) from each
        beat's log-probs (pushes away from the song's dominant chord)
Usage: python src/variety.py -> outputs/variety.json
Needs models/gru.pt, the November network, which is not shipped: the results are kept in outputs/variety.json.
Written for the earlier model (gce, major offset 0); chord_model() now returns gcev5.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import progression as G
import train_chords as T
import plugin_helper as H
from evaluate import load_model


def stats(tracks, logps, logM, lam, tau=0.0):
    d, ch, ok, n = [], [], 0, 0
    for t in tracks:
        lp = logps[t["name"]]
        if tau:
            pri = np.log(np.exp(lp).mean(0) + 1e-6)
            lp = lp - tau * pri
        b = G.bar_bounds(t)
        k = G.decode(lp, b, logM, lam)
        bars = np.array([k[s] for s, e in b])
        lab = np.array(G.bar_labels(t, b))
        d.append(len(set(bars))); ch.append((bars[1:] != bars[:-1]).mean())
        m = lab >= 0; ok += (bars[m] == lab[m]).sum(); n += m.sum()
    return {"distinct": round(float(np.mean(d)), 2), "change_rate": round(float(np.mean(ch)), 3), "bar_acc": round(ok / n, 4)}


def label_stats(tracks):
    d, ch = [], []
    for t in tracks:
        lab = np.array(G.bar_labels(t, G.bar_bounds(t))); l = lab[lab >= 0]
        d.append(len(set(l))); ch.append((l[1:] != l[:-1]).mean())
    return {"distinct": round(float(np.mean(d)), 2), "change_rate_labelled_bars": round(float(np.mean(ch)), 3)}


def main():
    data = T.load_split()
    logM = G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"]))
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    old = load_model("gru"); new, *_ = H.chord_model()
    res = {}
    for part in ("val", "test"):
        tr = data[part]
        lo = {t["name"]: G.model_logp(old, t, cal["major_offset"]) for t in tr}
        ln = {t["name"]: G.model_logp(new, t, 0.0) for t in tr}
        r = {"labels": label_stats(tr), "old": stats(tr, lo, logM, cal.get("progression_lambda", 0.25)),
             "new": stats(tr, ln, logM, 0.25)}
        for lam in (0.0, 0.1):
            r[f"new_lam{lam}"] = stats(tr, ln, logM, lam)
        for tau in (0.25, 0.5, 0.75, 1.0):
            r[f"new_tau{tau}"] = stats(tr, ln, logM, 0.25, tau)
        res[part] = r
        for k, v in r.items():
            print(part, f"{k:14s}", v, flush=True)
    (T.ROOT / "outputs" / "variety.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
