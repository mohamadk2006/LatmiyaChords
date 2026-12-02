"""What the producer sees in the plugin, scored on the 759 cross-validation test songs (2 Dec).

The headline numbers (44.0% exact, 76.6% top-3) are per beat, and top-3 is taken before decoding. The plugin
shows something else: one decoded chord per bar plus 2 alternatives (ChordModel::alternative: the 2
best-scoring chords other than the chosen one), and it flags the bars to check first (ChordModel::checkFirst:
smallest gap between the bar's two best scores). Measured here, with exactly those rules:
  1. shown3     : the label is the bar's chord or one of its 2 alternatives (beats)
  2. review sim : a producer checks N bars per song and sets each to its label (the bar's majority label;
                  only labelled bars can be checked), in three orders: flagged first (the plugin's order),
                  in time order (no help), random (seeded). Score: exact beats after N checks.
  3. flags      : how often a flagged bar is wrong, and when it is, how often the right chord is already
                  one of its 2 alternatives (a one-click fix); against the same numbers for all bars.
Both decodings: base (the official settings, outputs/cv2034_eval.json) and repeat-aware (the per-fold settings
of outputs/repeat_decode.json). Same fold networks; the network scores come from src/repeat_decode.py's cache.
Note: all folds chose progression weight 0 (the plugin ships 0.25); with weight 0 checking a bar does not
change its neighbours, so no re-decoding is needed.
Usage: PYTHONUTF8=1 LATMIYA_DRIVE=<drive> python src/producer_view.py  -> outputs/producer_view.json
"""
import argparse
import json
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import progression as G
import repeat_decode as RD
import train_chords as T

NS = [0, 5, 10, 20, 50]
FLAG_N = 10
ORDERS = ["flagged", "time", "random"]


def song_stats(s, E, rng):
    """Per song counts for one decoding. E: bar scores (bars, 24); with weight 0 the chord is the argmax."""
    order = np.argsort(-E, 1)
    chosen = order[:, 0]
    shown = order[:, :3]                                             # chosen + 2 alternatives
    m = s.mask
    shown_beats = s.beats(np.arange(len(E)))                         # bar index per beat
    in3 = (shown[shown_beats] == s.target[:, None]).any(1)
    margin = E[np.arange(len(E)), order[:, 0]] - E[np.arange(len(E)), order[:, 1]]
    lab = np.array(G.bar_labels(s.t, s.bounds))
    labelled = np.where(lab >= 0)[0]
    orders = {"flagged": labelled[np.argsort(margin[labelled], kind="stable")],
              "time": labelled,
              "random": rng.permutation(labelled)}
    out = {"beats": int(m.sum()), "exact": int(((s.beats(chosen) == s.target) & m).sum()),
           "shown3": int((in3 & m).sum())}
    for name, o in orders.items():
        for n in NS:
            c = chosen.copy(); c[o[:n]] = lab[o[:n]]
            out[f"{name}_{n}"] = int(((s.beats(c) == s.target) & m).sum())
    wrong = (chosen != lab) & (lab >= 0)
    alt_ok = (shown[:, 1:] == lab[:, None]).any(1)
    fl = orders["flagged"][:FLAG_N]
    out |= {"bars_lab": len(labelled), "bars_wrong": int(wrong.sum()), "bars_wrong_alt": int((wrong & alt_ok).sum()),
            "flag_bars": len(fl), "flag_wrong": int(wrong[fl].sum()), "flag_wrong_alt": int((wrong & alt_ok)[fl].sum())}
    return out


def ci(rows, key, rng, n=3000):
    rec = defaultdict(lambda: np.zeros(2))
    for r in rows:
        rec[r["reciter"]] += (r[key], r["beats"])
    H = np.array(list(rec.values()))
    b = [(lambda x: x[0] / x[1])(H[rng.integers(0, len(H), len(H))].sum(0)) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "latmiya_logits"))
    a = ap.parse_args()
    saved = {f["fold"]: f for f in RD.OFFICIAL["folds"]}
    rep = {f["fold"]: f for f in json.loads((T.ROOT / "outputs" / "repeat_decode.json").read_text(encoding="utf-8"))["folds"]}
    rows = {"base": [], "repeat": []}
    for k in map(int, a.folds.split(",")):
        t0 = time.time()
        assert saved[k]["lambda"] == 0, "the simulation assumes progression weight 0 (no re-decoding after a check)"
        print(f"fold {k}: loading songs", flush=True)
        d = RD.load_fold(k, ("test",))
        L = RD.net_logits(k, d["test"], a.cache)
        for t in d["test"]:
            s = RD.Song(t, L[T.nf(t["name"])], saved[k]["offset"])
            if not s.mask.any():
                continue
            for name, E in (("base", s.E), ("repeat", s.emissions(rep[k]["alpha"], rep[k]["thr"]))):
                rng = np.random.default_rng(zlib.crc32(T.nf(t["name"]).encode()))   # same random order every run
                rows[name].append({"name": T.nf(t["name"]), "reciter": t["reciter"], **song_stats(s, E, rng)})
        print(f"fold {k} done ({time.time() - t0:.0f} s)", flush=True)

    rng = np.random.default_rng(0)
    out = {"flag_n": FLAG_N, "checks_per_song": NS, "decodings": {}}
    bars_per_song = np.mean([r["bars_lab"] for r in rows["base"]])
    print(f"\n{len(rows['base'])} test songs, {sum(r['beats'] for r in rows['base'])} labelled beats, "
          f"{bars_per_song:.0f} labelled bars per song on average")
    for name, rr in rows.items():
        S = lambda key: sum(r[key] for r in rr)
        nb = S("beats")
        res = {"exact": S("exact") / nb, "shown3": S("shown3") / nb, "shown3_ci_reciters": list(ci(rr, "shown3", rng))}
        print(f"\n== {name} decoding")
        print(f"  chord shown right               {res['exact'] * 100:5.1f}%")
        print(f"  right chord among the 3 shown   {res['shown3'] * 100:5.1f}%   95% range (reciters) "
              f"[{res['shown3_ci_reciters'][0] * 100:.1f}, {res['shown3_ci_reciters'][1] * 100:.1f}]")
        print(f"  after N checked bars per song: " + "".join(f"{n:>8d}" for n in NS))
        res["review"] = {}
        for o in ORDERS:
            v = [S(f"{o}_{n}") / nb for n in NS]
            res["review"][o] = v
            print(f"    {o:28s}" + "".join(f"{x * 100:7.1f}%" for x in v))
        res["flags"] = {"flagged_bars": S("flag_bars"), "flagged_wrong": S("flag_wrong") / max(S("flag_bars"), 1),
                        "flagged_wrong_fix_in_alternatives": S("flag_wrong_alt") / max(S("flag_wrong"), 1),
                        "all_bars_wrong": S("bars_wrong") / S("bars_lab"),
                        "all_wrong_fix_in_alternatives": S("bars_wrong_alt") / max(S("bars_wrong"), 1)}
        f = res["flags"]
        print(f"  the {FLAG_N} flagged bars per song: wrong {f['flagged_wrong']:.0%} "
              f"(all bars: {f['all_bars_wrong']:.0%}); when wrong, the right chord is one of the 2 alternatives "
              f"{f['flagged_wrong_fix_in_alternatives']:.0%} (all wrong bars: {f['all_wrong_fix_in_alternatives']:.0%})")
        out["decodings"][name] = res
    out["rows"] = rows
    p = T.ROOT / "outputs" / "producer_view.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {p.relative_to(T.ROOT)}")


if __name__ == "__main__":
    main()
