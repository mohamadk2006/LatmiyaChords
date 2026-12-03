"""Recompute the README's headline numbers from the saved per-song results, and check them.

Needs only the repository (no audio, no data drive, no GPU, about 10 s). Each line: the README value, the value
recomputed here from per-song counts, and OK if they agree within the tolerance (0.1 point: rounding).
  1. exact chord, reciter cross-validation, 759 songs (outputs/cv2034_eval.json, per-song hits / beats)
  2. best no-learning baselines on the same songs (same file)
  3. right chord among the 3 shown, and the reciters meeting the 70% line (outputs/producer_view.json)
  4. CHECK marks: share of flagged bars that are wrong vs all bars (same file)
  5. the 'chords that fit the melody' rule (outputs/melody_baseline.json, src/melody_baseline.py)
  6. gain from 723 to 2,034 training songs, paired on the same songs (outputs/cv723_eval.json vs cv2034)
  7. optional (--demo): the example vocal through src/demo.py: 10/16 exact, 16/16 among the 3 shown
The per-song files themselves come from: src/cv_eval.py cv2034 (needs the features, labels and the 15
cross-validation networks), src/producer_view.py. Usage: python src/check_results.py [--demo]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TOL = 0.1
bad = []


def check(what, readme, got, tol=TOL):
    ok = abs(readme - got) <= tol
    bad.extend([] if ok else [what])
    print(f"{'OK ' if ok else 'BAD'} {what:62s} README {readme:6.1f}   recomputed {got:6.2f}")


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    cv = load("cv2034_eval.json")
    songs = [s for s in cv["songs"] if s["beats"]]
    hit, n = sum(s["exact"] for s in songs), sum(s["beats"] for s in songs)
    print(f"{len(songs)} songs, {len({s['reciter'] for s in songs})} reciters, {n} labelled beats\n")
    check("exact chord, all 759 songs (%)", 44.0, 100 * hit / n)
    a = cv["all_trusted"]["exact"]
    check("  95% range by reciters, low (%)", 41.1, 100 * a["ci_reciters"][0])
    check("  95% range by reciters, high (%)", 46.3, 100 * a["ci_reciters"][1])
    check("baseline: the song's tonic chord (%)", 17.5, 100 * a["tonic"])
    check("baseline: chord of the local melody (%)", 18.6, 100 * a["local_mel"])

    pv = load("producer_view.json")["rows"]["base"]
    b3, nb = sum(r["shown3"] for r in pv), sum(r["beats"] for r in pv)
    check("right chord among the 3 shown (%)", 76.3, 100 * b3 / nb)
    per = defaultdict(lambda: [0, 0])
    for r in pv:
        per[r["reciter"]][0] += r["shown3"]; per[r["reciter"]][1] += r["beats"]
    check("reciters meeting the 70% line (of 41)", 33, sum(h / m >= 0.7 for h, m in per.values()), tol=0)
    fw, fb = sum(r["flag_wrong"] for r in pv), sum(r["flag_bars"] for r in pv)
    aw, ab = sum(r["bars_wrong"] for r in pv), sum(r["bars_lab"] for r in pv)
    check("a CHECK bar is wrong (%)", 71.2, 100 * fw / fb)
    check("any labelled bar is wrong (%)", 56.0, 100 * aw / ab)

    mb = load("melody_baseline.json")
    rr = mb["rows"]
    check("rule 'chords that fit the melody': among the 3 shown (%)", 54.5, 100 * sum(r["shown3"] for r in rr) / sum(r["beats"] for r in rr))
    check("rule 'chords that fit the melody': exact (%)", 29.4, 100 * sum(r["exact"] for r in rr) / sum(r["beats"] for r in rr))

    old = {s["name"]: s for s in load("cv723_eval.json")["songs"] if s["beats"]}
    pair = [(s, old[s["name"]]) for s in songs if s["name"] in old]
    gain = 100 * (sum(s["exact"] for s, _ in pair) / sum(s["beats"] for s, _ in pair)
                  - sum(o["exact"] for _, o in pair) / sum(o["beats"] for _, o in pair))
    check("gain from 723 to 2,034 training songs (points)", 2.8, gain)

    if "--demo" in sys.argv:
        sys.path.insert(0, str(ROOT / "src"))
        import demo as D
        truth = json.loads((ROOT / "demo" / "example_chords.json").read_text(encoding="utf-8"))
        r = D.run(ROOT / "demo" / "example_vocal.wav", bpm=truth["bpm"])
        ex = sum(b["chord"] == t for b, t in zip(r["bars"], truth["chords"]))
        in3 = sum(t in [b["chord"]] + b["alternatives"] for b, t in zip(r["bars"], truth["chords"]))
        check("example vocal: exact bars (of 16)", 10, ex, tol=0)
        check("example vocal: right chord among the 3 shown (of 16)", 16, in3, tol=0)

    print("\nall numbers agree" if not bad else f"\n{len(bad)} number(s) disagree: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
