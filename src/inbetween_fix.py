"""Tuning fix test. Songs whose voice sits mostly on the in-between (odd) bins: slide the voice histogram one
quarter-tone (bin) up or down, rerun the round's networks (never heard the reciter), choose the direction
WITHOUT labels (the networks' mean confidence), score against labels. Control: 50 ordinary songs, same rule.
The 45% line was chosen after looking at these same test songs (src/inbetween_share.py).
Run (3 Dec): PYTHONUTF8=1 LATMIYA_DRIVE=<data drive> python src/inbetween_fix.py  (needs the cross-validation network scores
cached by src/repeat_decode.py in <temp>/latmiya_logits; about 20 minutes with the round networks models/exp/night_cv2034_f*). Printed results: outputs/pitch_failure_log.json
"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import night_final as F
import repeat_decode as RD
import train_chords as T

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
OFF = 1.0
cache = Path(tempfile.gettempdir()) / "latmiya_logits"


def odd_share(t):
    v = t["x"][:, 24] > 0.2
    hh = t["x"][v, :24].sum(0)
    return float(hh[1::2].sum() / hh.sum()) if v.any() else 0.0


def score(lg, t):
    lp = lg.reshape(len(t["root"]), 24).copy(); lp[:, 0::2] += OFF
    lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
    m = t["ok_chord"]
    tgt = t["root"] * 2 + np.minimum(t["qual"], 1)
    top3 = np.argsort(-lp, 1)[:, :3]
    v = t["x"][:, 24] > 0.2
    conf = float(np.exp(lp[v].max(1)).mean()) if v.any() else 0.0      # label-free
    return int((lp.argmax(1) == tgt)[m].sum()), int((top3 == tgt[:, None]).any(1)[m].sum()), int(m.sum()), conf


rng = np.random.default_rng(0)
import pickle
PART = Path(tempfile.gettempdir()) / "inbetween_fix_partial.pkl"
res, done = (pickle.loads(PART.read_bytes()) if PART.exists() else ({"detuned": [], "control": []}, set()))
for k in range(5):
    if k in done:
        print(f"round {k + 1}: saved earlier", flush=True)
        continue
    tr = RD.load_fold(k, ["test"])["test"]
    odd = {t["name"]: odd_share(t) for t in tr}
    det = [t for t in tr if odd[t["name"]] >= 0.45]
    ordinary = [t for t in tr if odd[t["name"]] < 0.35]
    ctl = [ordinary[i] for i in rng.choice(len(ordinary), 10, replace=False)]
    ens = F.ens(F.models(f"cv2034_f{k}"))
    for group, ts in (("detuned", det), ("control", ctl)):
        for t in ts:
            row = {"name": t["name"], "reciter": t["reciter"], "odd": odd[t["name"]]}
            for s in (0, 1, -1):
                x = t["x"].copy(); x[:, :24] = np.roll(x[:, :24], s, 1)
                lg = ens.logits(dict(t, xin=x))
                row[s] = score(lg, t)
            res[group].append(row)
    done.add(k); PART.write_bytes(pickle.dumps((res, done)))
    print(f"round {k + 1}: {len(det)} detuned songs, 10 control songs done", flush=True)


def report(group, rows):
    tot = lambda pick: np.sum([r[pick(r)][:3] for r in rows], 0)
    choose3 = lambda r: max((0, 1, -1), key=lambda s: r[s][3])              # keep, up or down: most confident
    choose2 = lambda r: max((1, -1), key=lambda s: r[s][3])                 # always shift, most confident way
    oracle = lambda r: max((0, 1, -1), key=lambda s: r[s][0])               # uses labels: upper bound only
    print(f"\n{group}: {len(rows)} songs")
    for lab, pick in [("as now (no shift)", lambda r: 0), ("shift up 1 bin", lambda r: 1), ("shift down 1 bin", lambda r: -1),
                      ("shift, direction by confidence", choose2), ("keep/up/down by confidence", choose3),
                      ("best of 3 using labels (ceiling)", oracle)]:
        e, t3, n = tot(pick)
        print(f"  {lab:34s} exact {e / n:6.1%}   right among top 3 {t3 / n:6.1%}")
    kept = sum(choose3(r) == 0 for r in rows)
    print(f"  confidence rule kept the original on {kept} of {len(rows)} songs")
    return {lab: (tot(p)[0] / tot(p)[2], tot(p)[1] / tot(p)[2]) for lab, p in
            [("none", lambda r: 0), ("conf2", choose2), ("conf3", choose3), ("oracle", oracle)]}


out = {g: report(g, r) for g, r in res.items()}
d = res["detuned"]
better = sum(r[max((1, -1), key=lambda s: r[s][3])][0] > r[0][0] for r in d)
worse = sum(r[max((1, -1), key=lambda s: r[s][3])][0] < r[0][0] for r in d)
print(f"\ndetuned songs, shift by confidence vs no shift: better on {better}, worse on {worse}, same on {len(d) - better - worse}")
print("by odd share: >=50%:", sum(r["odd"] >= .5 for r in d), "songs")
(ROOT / "outputs" / "inbetween_fix.json").write_text(json.dumps(
    {g: [{**{kk: vv for kk, vv in r.items() if isinstance(kk, str)}, **{str(s): r[s] for s in (0, 1, -1)}} for r in rows]
     for g, rows in res.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
