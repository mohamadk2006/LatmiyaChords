"""Score the external chord labellers (BTC, madmom CNN+CRF, Chordino) and votes against the
synthetic benchmark's known chords, with the same scorer as src/synth_benchmark.py
(time-weighted on a 50 ms grid, 150 ms around true changes skipped).

All labellers see the same Demucs stems; ours uses pads + bass with its own beat grid,
the others get other + bass mixed (ext/run_ext.py).
Measures: root, majmin (only where the truth chord has a third: maj / min), exact.
Votes are made per beat on our beat grid: each labeller's chord at the beat's middle.

Usage: python src/ext_eval.py
"""
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_chords as L
import synth_benchmark as SB

EXT = L.ROOT / "data" / "ext_labels"
NAMES = ["btc", "madmom", "chordino"]


def read_lab(p):
    rows = []
    for line in Path(p).read_text().splitlines():
        s, e, c = line.split()
        rows.append((float(s), float(e), int(c)))
    return rows


def at(segs, t):
    for s, e, c in segs:
        if s <= t < e:
            return c
    return -1


def rows_from_idx(times, idx):
    return [{"time": float(t), "chord": "N" if c < 0 else L.PCS[c // 2] + ("m" if c % 2 else ""),
             "root": -1 if c < 0 else c // 2, "quality": "N" if c < 0 else ("m" if c % 2 else "maj")}
            for t, c in zip(times, idx)]


def ours_idx(m):
    rows = SB.new_rows(m, L.PARAMS)
    out = []
    for r in rows:
        if r["root"] < 0:
            out.append(-1)
        else:            # sus / power chords have no third: keep the root, call them major for the 24-class vote
            out.append(r["root"] * 2 + (1 if r["quality"] == "m" else 0))
    return np.array([r["time"] for r in rows]), out, rows


def main(split_names=("dev", "test")):
    meta = json.loads((SB.DIR / "truth.json").read_text())
    res = {}
    for part in split_names:
        items = [m for m in meta if m["split"] == part]
        tot = {}
        for m in items:
            times, ours, our_rows = ours_idx(m)
            mids = np.append((times[:-1] + times[1:]) / 2, times[-1] + 0.25)
            labs = {"ours": ours}
            for n in NAMES:
                segs = read_lab(EXT / "synth" / n / f"{m['name']}.lab")
                labs[n] = [at(segs, t) for t in mids]
            systems = dict(labs)
            # votes: majority over the members; ties -> first member in the list (ours first)
            for members in [("ours", "btc", "madmom"), ("ours", "btc", "chordino"), ("ours", "madmom", "chordino"),
                            ("btc", "madmom", "chordino"), ("ours", "btc", "madmom", "chordino")]:
                v = []
                for i in range(len(times)):
                    c = Counter(labs[k][i] for k in members).most_common()
                    v.append(c[0][0] if c[0][1] > 1 else labs[members[0]][i])
                systems["vote " + "+".join(members)] = v
            # agreement: beats where all three external labellers + ours agree
            for name, idx in systems.items():
                rows = our_rows if name == "ours_full" else rows_from_idx(times, idx)
                s, _ = SB.score_rows(rows, m["segments"], SB.EXCERPT)
                for k, val in s.items():
                    tot[(name, k)] = tot.get((name, k), 0) + val
            s, _ = SB.score_rows(our_rows, m["segments"], SB.EXCERPT)       # ours with sus / 5 kept
            for k, val in s.items():
                tot[("ours (own vocabulary)", k)] = tot.get(("ours (own vocabulary)", k), 0) + val
        names = sorted({k[0] for k in tot}, key=lambda x: (x.startswith("vote"), x))
        res[part] = {}
        print(f"--- {part} ({len(items)} items)")
        for n in names:
            r = {"root": tot[(n, "root")] / tot[(n, "n")], "majmin": tot[(n, "majmin")] / max(1, tot.get((n, "majmin_n"), 1)),
                 "exact": tot[(n, "exact")] / tot[(n, "n")]}
            res[part][n] = r
            print(f"{n:34s} root {r['root']:.1%}  majmin {r['majmin']:.1%}  exact {r['exact']:.1%}")
    (L.ROOT / "outputs" / "ext_labellers_synth.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
