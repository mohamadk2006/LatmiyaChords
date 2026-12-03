"""Active learning in the plugin: which bars should the user check first?

Simulated user reviews k bars of a song; each reviewed bar is locked to its label (a fix if the
model was wrong, a confirmation if it was right), then the plugin re-decodes (Viterbi with locks,
as ChordModel::decode). Score: share of all labelled bars that are right after k reviews
(reviewed bars count as right), pooled over songs. Order strategies:
  sequential  : bars in time order (what a user does today)
  random      : random bars (seeded)
  uncertain   : the bar whose two best chords are closest in the decoder's per-bar score
                (emission margin), re-computed after every lock
  changes     : bars where the decoded chord changes first (the model's chord changes are its weak spot)
Only bars with a label can be reviewed (the simulated user needs an answer). Chosen on validation;
test reported for the chosen one too.
Usage: python src/active_sim.py  -> outputs/active_sim_<model>.json (active_sim_gce.json: the 24 Nov model)
The newer version of this test, on the 759 cross-validation songs, is src/producer_view.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import progression as G
import train_chords as T
from evaluate import load_model
from lock_prior import viterbi

KS = [0, 2, 5, 10, 20]


def run(tracks, logps, logM, lam, strategy, seed=0):
    rng = np.random.default_rng(seed)
    right = np.zeros(len(KS)); tot = 0
    for t in tracks:
        bounds = G.bar_bounds(t)
        lab = np.array(G.bar_labels(t, bounds))
        E = np.stack([logps[t["name"]][s:e].mean(0) for s, e in bounds])
        cand = list(np.where(lab >= 0)[0])
        if not cand:
            continue
        tot += len(cand)
        locked = {}
        order = list(rng.permutation(cand)) if strategy == "random" else list(cand)
        for k in range(max(KS) + 1):
            path = np.array(viterbi(E, locked, logM, lam))
            if k in KS:
                right[KS.index(k)] += (path[cand] == lab[cand]).sum()
            free = [b for b in cand if b not in locked]
            if not free:
                continue
            if strategy in ("sequential", "random"):
                b = next(b for b in order if b not in locked)
            elif strategy == "uncertain":
                srt = np.sort(E[free], 1)
                b = free[int(np.argmin(srt[:, -1] - srt[:, -2]))]
            else:   # changes: first unreviewed bar where the decoded chord differs from the previous bar
                ch = [b for b in free if b > 0 and path[b] != path[b - 1]]
                b = ch[0] if ch else free[0]
            locked[int(b)] = int(lab[b])
    return (right / tot).round(4).tolist()


def main():
    data = T.load_split()
    import plugin_helper as H
    model, offset, lam, *_ = H.chord_model()      # the model the plugin uses (gcev5 since 29 Nov)
    logM = G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"]))
    logps = {t["name"]: G.model_logp(model, t, offset) for p in ("val", "test") for t in data[p]}
    res = {"k": KS}
    for part in ("val", "test"):
        res[part] = {}
        for s in ("sequential", "random", "uncertain", "changes"):
            res[part][s] = run(data[part], logps, logM, lam, s)
            print(part, f"{s:11s}", " ".join(f"k={k}: {a:.3f}" for k, a in zip(KS, res[part][s])), flush=True)
    (T.ROOT / "outputs" / ("active_sim_" + H.MODELS[H.WHICH][0] + ".json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
