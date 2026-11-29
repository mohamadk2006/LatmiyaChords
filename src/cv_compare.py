"""Paired comparison of two cross-validation runs on the same test songs (29 Nov): does more training data help?
cv723 (each fold trained on ~570 songs) vs cv2034 (same folds, same val/test songs, ~1,550 training songs).
Per rule: both scores on the songs they share, the difference, and 95% ranges of the difference by resampling
songs and by resampling reciters (paired: the same songs are drawn for both runs); songs where each run wins.
Usage: python src/cv_compare.py [A=cv723] [B=cv2034]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
A = sys.argv[1] if len(sys.argv) > 1 else "cv723"
B = sys.argv[2] if len(sys.argv) > 2 else "cv2034"
RULES = ["exact", "root", "near", "near+mel"]


def main():
    ra = {r["name"]: r for r in json.loads((ROOT / "outputs" / f"{A}_eval.json").read_text())["songs"]}
    rb = {r["name"]: r for r in json.loads((ROOT / "outputs" / f"{B}_eval.json").read_text())["songs"]}
    names = sorted(set(ra) & set(rb))
    rec = np.array([ra[n]["reciter"] for n in names]); ur = np.unique(rec)
    idx_by = {u: np.where(rec == u)[0] for u in ur}
    beats = np.array([ra[n]["beats"] for n in names])
    rng = np.random.default_rng(0)
    print(f"{len(names)} shared songs, {len(ur)} reciters ({len(ra)} in {A}, {len(rb)} in {B})")
    print(f"{'rule':10s}{A:>9s}{B:>9s}{'diff':>8s}{'95% songs':>18s}{'95% reciters':>18s}")
    out = {"songs": len(names), "reciters": len(ur)}
    for rule in RULES:
        ka = np.array([ra[n][rule] for n in names]); kb = np.array([rb[n][rule] for n in names])
        d = lambda i: (kb[i].sum() - ka[i].sum()) / beats[i].sum()
        ds = [d(rng.integers(0, len(names), len(names))) for _ in range(5000)]
        dr = [d(np.concatenate([idx_by[u] for u in rng.choice(ur, len(ur))])) for _ in range(5000)]
        a, b = ka.sum() / beats.sum(), kb.sum() / beats.sum()
        cs, cr = np.percentile(ds, [2.5, 97.5]), np.percentile(dr, [2.5, 97.5])
        print(f"{rule:10s}{a * 100:8.1f}%{b * 100:8.1f}%{(b - a) * 100:+7.1f}  [{cs[0] * 100:+5.1f}, {cs[1] * 100:+5.1f}]  "
              f"  [{cr[0] * 100:+5.1f}, {cr[1] * 100:+5.1f}]")
        out[rule] = {A: a, B: b, "diff": b - a, "ci_songs": cs.tolist(), "ci_reciters": cr.tolist()}
    sa = np.array([ra[n]["exact"] / ra[n]["beats"] for n in names]); sb = np.array([rb[n]["exact"] / rb[n]["beats"] for n in names])
    print(f"\nexact per song: {B} better on {(sb > sa).sum()}, worse on {(sb < sa).sum()}, equal on {(sb == sa).sum()}")
    print("per reciter (exact), largest changes:")
    per = []
    for u in ur:
        i = idx_by[u]
        per.append((u, len(i), sa[i] @ beats[i] / beats[i].sum(), sb[i] @ beats[i] / beats[i].sum()))
    per.sort(key=lambda x: x[3] - x[2])
    for x in per[:5] + [None] + per[-5:]:
        if x is None:
            print("  ..."); continue
        u, n, a, b = x
        print(f"  {u[:28]:28s} {n:3d} songs  {a * 100:5.1f}% -> {b * 100:5.1f}%  ({(b - a) * 100:+.1f})")
    print(f"reciters improved: {sum(b > a for _, _, a, b in per)} of {len(per)}")
    out["per_reciter"] = {u: {"songs": n, A: a, B: b} for u, n, a, b in per}
    (ROOT / "outputs" / f"{A}_vs_{B}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
