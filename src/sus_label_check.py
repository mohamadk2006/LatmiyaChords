"""How trustworthy are the sus labels as training targets for the 36-chord model? (1 Dec)

The README (21 Nov) found sus/power labels right only 26-38% of the time on the synthetic benchmark, against
60-62% for major/minor. Two things that measurement did not account for, both relevant to src/train_sus.py:
  1. the 36-chord model merges Csus2 and Gsus4 (same three notes), so that confusion is not an error there;
  2. training only uses beats the labeller is confident about (confidence > 0.08, train_chords.CONF_CUT).

Here the current labeller (label_chords.decode with label_chords.PARAMS, as used for data/labels) runs on the
12 synthetic-benchmark excerpts (known chords, already separated by Demucs, on the data drive), and every beat
is scored against the known chord at the middle of the beat (beats within 150 ms of a true chord change are
skipped, as in synth_benchmark.score_rows). Reported, for beats the labeller CALLS major/minor and for beats it
calls sus, i.e. what training would learn from: how often that label is right,
  exact   : same name (Csus2 vs Gsus4 counts as wrong; what the README measured)
  merged  : Csus2 = Gsus4 (what the 36-chord model is trained on)
  root    : same root
by confidence cut, dev half (to choose a cut) and test half (to check it).
Two benchmarks (synth_benchmark: free progressions; synth_rep: looping verse/refrain progressions, 12 excerpts
each) and two pad sources: the Demucs "other"/"bass" stems (what real songs go through) or the clean synthetic
pads before separation (--oracle: separates the labeller's own errors from separation errors).
Reads only from the drive; writes outputs/sus_label_check[_rep][_oracle].json.
Usage: LATMIYA_DRIVE=<drive>/LatmiyaChords python src/sus_label_check.py [--bench synth_benchmark|synth_rep] [--oracle]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_chords as L
import synth_benchmark as SB

CUTS = [0.0, 0.08, 0.15, 0.25, 0.4, 0.6]
EXCERPT = 150.0


def canon(root, q):
    """Csus2 -> Gsus4 (same notes); everything else unchanged."""
    return ((root + 7) % 12, "sus4") if q == "sus2" and root >= 0 else (root, q)


def beats_of(m):
    _, bt, (P, Bc, ep, eb, starts) = SB.prepared(m)
    path, conf = L.decode(P, Bc, ep, eb, L.PARAMS)
    edges = np.array([s for s, *_ in m["segments"]] + [m["segments"][-1][1]])
    out = []
    for i, k in enumerate(path):
        s = starts[i]
        e = starts[i + 1] if i + 1 < len(starts) else s + 0.5
        mid = (s + e) / 2
        if mid >= EXCERPT or np.abs(edges - mid).min() < 0.15 + (e - s) / 2:
            continue
        _, troot, tq = SB.truth_at(m["segments"], mid)
        if tq == "N":
            continue
        root, q = (L.CHORDS[k] if k < len(L.CHORDS) else (-1, "N"))
        out.append({"split": m["split"], "root": root, "q": q or "maj", "conf": float(conf[i]),
                    "troot": troot, "tq": tq or "maj"})
    return out


def table(rows, group):
    res = []
    for cut in CUTS:
        r = [x for x in rows if x["conf"] > cut and x["root"] >= 0 and x["q"] in group]
        n = len(r)
        if not n:
            res.append({"cut": cut, "beats": 0}); continue
        exact = sum(x["root"] == x["troot"] and x["q"] == x["tq"] for x in r)
        merged = sum(canon(x["root"], x["q"]) == canon(x["troot"], x["tq"]) for x in r)
        root = sum(x["root"] == x["troot"] for x in r)
        res.append({"cut": cut, "beats": n, "exact": exact / n, "merged": merged / n, "root": root / n})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="synth_benchmark", choices=["synth_benchmark", "synth_rep"])
    ap.add_argument("--oracle", action="store_true", help="label the clean synthetic pads instead of the Demucs stems")
    a = ap.parse_args()
    SB.ORACLE = a.oracle
    drive = os.environ.get("LATMIYA_DRIVE")
    local = SB.ROOT / "data" / a.bench
    SB.DIR = local if local.exists() else Path(drive) / "project" / "data" / a.bench
    print(f"benchmark {a.bench}, pads: {'clean (before separation)' if a.oracle else 'Demucs stems'}", flush=True)
    meta = json.loads((SB.DIR / "truth.json").read_text(encoding="utf-8"))
    rows = []
    for m in meta:
        b = beats_of(m)
        rows += b
        print(f"  {m['name']} ({m['split']}): {len(b)} beats scored", flush=True)
    truth_share = {q: sum(x["tq"] == q for x in rows) / len(rows) for q in ("maj", "m", "sus2", "sus4", "5")}
    print(f"\n{len(rows)} beats; true chord types: " + ", ".join(f"{q} {v:.0%}" for q, v in truth_share.items()))
    out = {"truth_share": truth_share, "tables": {}}
    for split in ("dev", "test", "all"):
        part = [x for x in rows if split == "all" or x["split"] == split]
        print(f"\n== {split}: when the labeller says ... how often is it right")
        for gname, group in (("major/minor", ("maj", "m")), ("sus (sus2/sus4)", ("sus2", "sus4")), ("power (5)", ("5",))):
            t = table(part, group)
            out["tables"][f"{split}:{gname}"] = t
            print(f"  {gname}")
            for r in t:
                if r["beats"]:
                    print(f"    confidence > {r['cut']:.2f}: {r['beats']:5d} beats  exact {r['exact']:5.1%}  "
                          f"merged (Csus2=Gsus4) {r['merged']:5.1%}  root {r['root']:5.1%}")
    # what the true chord is on beats the labeller calls sus (all, current cut)
    sus = [x for x in rows if x["q"] in ("sus2", "sus4") and x["conf"] > 0.08]
    conf_m = {}
    for x in sus:
        key = "same notes (merged)" if canon(x["root"], x["q"]) == canon(x["troot"], x["tq"]) else (
            f"true {x['tq']}, same root" if x["root"] == x["troot"] else f"true {x['tq']}, other root")
        conf_m[key] = conf_m.get(key, 0) + 1
    print("\nlabelled sus with confidence > 0.08, what the truth was:")
    for k, v in sorted(conf_m.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:5d}  ({v / max(len(sus), 1):.0%})")
    out["sus_truth_breakdown"] = conf_m
    p = SB.ROOT / "outputs" / ("sus_label_check" + ("_rep" if a.bench == "synth_rep" else "") + ("_oracle" if a.oracle else "") + ".json")
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n-> {p.relative_to(SB.ROOT)}")


if __name__ == "__main__":
    main()
