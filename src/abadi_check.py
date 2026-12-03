"""Hussein Al-Abadi (6% exact in cross-validation): is the model's chord a constant distance from the label
(a tuning or key shift), song by song? Per beat, no smoothing, major offset 1.0, saved cross-validation scores.
Run (3 Dec): PYTHONUTF8=1 LATMIYA_DRIVE=<data drive> python src/abadi_check.py  (needs the cross-validation network scores
cached by src/repeat_decode.py in <temp>/latmiya_logits). Printed results: outputs/pitch_failure_log.json
"""
import json, sys, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import repeat_decode as RD
import train_chords as T

songs = RD.OFFICIAL["songs"]
cache = Path(tempfile.gettempdir()) / "latmiya_logits"
logits = {}
for k in range(5):
    for n, v in np.load(cache / f"cv2034_f{k}.npz").items():
        logits[T.nf(n)] = v
offset = 1.0


def stats(rows):
    shift, qual, n, exact, tune = Counter(), Counter(), 0, 0, []
    for s in rows:
        name = T.nf(s["name"])
        t = RD.load_track(name, s["reciter"])
        lg = logits[name][:len(t["root"])].copy()
        lg[:, 0::2] += offset
        p = lg.argmax(1)
        m = t["ok_chord"][:len(p)]
        pr, pq = p[m] // 2, p[m] % 2
        lr, lq = t["root"][:len(p)][m], np.minimum(t["qual"][:len(p)][m], 1)
        shift.update(((pr - lr) % 12).tolist())
        qual.update(zip(lq.tolist(), pq.tolist()))
        n += m.sum(); exact += ((pr == lr) & (pq == lq)).sum()
        h = t["x"][:, :24]; v = t["x"][:, 24] > 0.2           # voice histogram (24 quarter-tone bins)
        if v.any():
            hh = h[v].sum(0); tune.append(hh[1::2].sum() / hh.sum())   # share on the in-between bins
    return n, exact, shift, qual, float(np.mean(tune))


groups = {"Hussein Al-Abadi": [s for s in songs if s["reciter"] == "Hussein Al-Abadi"],
          "all other reciters": [s for s in songs if s["reciter"] != "Hussein Al-Abadi"]}
for g, rows in groups.items():
    n, ex, sh, q, tune = stats(rows)
    print(f"\n{g}: {len(rows)} songs, {n} labelled beats, exact (per beat, no smoothing) {ex / n:.1%}")
    print("  model root minus label root, in semitones (share of beats):")
    print("   " + "  ".join(f"{d:+d}:{sh[d] / n:.0%}" for d in [0, 1, 2, 3, 4, 5, 6, -5, -4, -3, -2, -1] if True))
    print("  label minor share %.0f%%, model minor share %.0f%%" % (100 * (q[(1, 0)] + q[(1, 1)]) / n, 100 * (q[(0, 1)] + q[(1, 1)]) / n))
    print(f"  voice on in-between (quarter-tone) bins: {tune:.0%}")

# per Al-Abadi song: most common shift
print("\nper Al-Abadi song: most common (model - label) root shift")
for s in groups["Hussein Al-Abadi"]:
    n, ex, sh, q, tune = stats([s])
    d, c = sh.most_common(1)[0]
    print(f"  {ex / max(n, 1):5.0%} exact | most common shift {((d + 6) % 12) - 6:+d} on {c / max(n, 1):.0%} of beats | in-between bins {tune:.0%}")
