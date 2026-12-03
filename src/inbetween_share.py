"""Detuning on all 759 CV songs: share of the voice on the in-between (odd) bins vs accuracy, and the
'one semitone off' signature (model root = label root +-1). Saved CV scores only, no inference.
Run (3 Dec): PYTHONUTF8=1 LATMIYA_DRIVE=<data drive> python src/inbetween_share.py  (needs the cross-validation network scores
cached by src/repeat_decode.py in <temp>/latmiya_logits). Printed results: outputs/pitch_failure_log.json
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import repeat_decode as RD
import train_chords as T

cache = Path(tempfile.gettempdir()) / "latmiya_logits"
logits = {}
for k in range(5):
    for n, v in np.load(cache / f"cv2034_f{k}.npz").items():
        logits[T.nf(n)] = v
pv = {T.nf(r["name"]): r for r in json.loads((ROOT / "outputs/producer_view.json").read_text(encoding="utf-8"))["rows"]["base"]}

rows = []
for s in RD.OFFICIAL["songs"]:
    name = T.nf(s["name"])
    t = RD.load_track(name, s["reciter"])
    v = t["x"][:, 24] > 0.2
    if not v.any() or not s["beats"]:
        continue
    hh = t["x"][v, :24].sum(0)
    odd = float(hh[1::2].sum() / hh.sum())
    lg = logits[name][:len(t["root"])].copy(); lg[:, 0::2] += 1.0
    p = lg.argmax(1); m = t["ok_chord"][:len(p)]
    d = (p[m] // 2 - t["root"][:len(p)][m]) % 12
    semi = float(np.isin(d, [1, 11]).mean()) if m.any() else np.nan
    r = pv.get(name)
    rows.append((odd, s["exact"] / s["beats"], r["shown3"] / r["beats"] if r else np.nan, semi, s["beats"], s["reciter"]))

a = np.array([r[:5] for r in rows], float)
odd, ex, sh3, semi, beats = a.T
print(f"{len(rows)} songs; in-between share: median {np.median(odd):.0%}, 90th pct {np.percentile(odd, 90):.0%}")
print(f"correlation with exact: {np.corrcoef(odd, ex)[0, 1]:+.2f}; with 'one semitone off' share: {np.corrcoef(odd, semi)[0, 1]:+.2f}\n")
print(f"{'in-between share':18s} {'songs':>5s} {'exact':>7s} {'among 3':>8s} {'1 semitone off':>15s}")
for lo, hi in [(0, .15), (.15, .25), (.25, .35), (.35, .45), (.45, 1.01)]:
    k = (odd >= lo) & (odd < hi)
    w = beats[k]
    print(f"{lo:4.0%} - {min(hi, 1):4.0%}      {k.sum():5d} {np.average(ex[k], weights=w):7.1%} {np.average(sh3[k], weights=w):8.1%} {np.average(semi[k], weights=w):15.1%}")
hi = odd >= 0.45
print("\nsongs with >= 45% in-between, by reciter:", dict(sorted(((r, sum(1 for x in rows if x[0] >= .45 and x[5] == r)) for r in {x[5] for x in rows if x[0] >= .45}), key=lambda z: -z[1])))
