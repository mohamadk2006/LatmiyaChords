"""Does the singer sing a neutral third more often over "no-third" chords? (2 Dec)

Question: the labeller (src/label_chords.py) folds the pads to 12 notes, so a pad chord with a neutral third
(C - E half-flat - G) matches neither the C nor the Cm template and may be labelled sus or power chord. If so, the
singer should sing the neutral third more often on beats labelled sus / 5 than on major / minor beats.

For every confident labelled beat of the 2,077 usable songs (split_v5 train + val + test; confidence > CONF_CUT),
the vocal 24-bin histogram (bin 2p = semitone p, bin 2p+1 = a quarter tone above it) is read at the minor third
(root + 6 bins), the neutral third (root + 7) and the major third (root + 8) of the labelled root:
  share      : mean share of the beat's vocal energy at each of the three
  third sung : beats where the three together hold more than 5% of the vocal energy
  neutral    : of those, the beats where the neutral third is the strongest of the three
Reads only data/features and data/labels; writes outputs/neutral_third_vocal.json.
Usage: python src/neutral_third_vocal.py
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

QUALS = ("maj", "m", "sus2", "sus4", "5")


def main():
    songs = [t["track"] for part in json.loads((T.ROOT / "data" / "split_v5.json").read_text()).values() for t in part]
    share, beats, sung, neutral = defaultdict(lambda: np.zeros(3)), Counter(), Counter(), Counter()
    for s in songs:
        f, lab = T.FEAT / f"{s}.npz", T.LABELS / f"{s}.csv"
        if not f.exists() or not lab.exists():
            continue
        rows = list(csv.DictReader(lab.open(encoding="utf-8")))
        h = np.load(f)["hist24"][:len(rows)].astype(float)
        for i, r in enumerate(rows[:len(h)]):
            q, root, conf = r["quality"], int(r["root"]), float(r["confidence"])
            tot = h[i].sum()
            if root < 0 or conf <= T.CONF_CUT or q not in QUALS or tot <= 0:
                continue
            three = np.array([h[i][(2 * root + k) % 24] for k in (6, 7, 8)]) / tot
            share[q] += three; beats[q] += 1
            if three.sum() > 0.05:
                sung[q] += 1
                neutral[q] += three[1] > max(three[0], three[2])
    out = {"songs": len(songs)}
    print(f"{len(songs)} songs, confident labelled beats with singing")
    print(f"{'label':6s}{'beats':>9s}{'minor 3rd':>11s}{'neutral':>9s}{'major 3rd':>11s}{'third sung':>12s}{'neutral of sung':>17s}")
    for q in QUALS:
        a = share[q] / max(beats[q], 1)
        out[q] = {"beats": beats[q], "share_minor": a[0], "share_neutral": a[1], "share_major": a[2],
                  "third_sung": sung[q] / max(beats[q], 1), "neutral_of_sung": neutral[q] / max(sung[q], 1)}
        print(f"{q:6s}{beats[q]:9d}{a[0] * 100:10.1f}%{a[1] * 100:8.1f}%{a[2] * 100:10.1f}%"
              f"{out[q]['third_sung'] * 100:11.1f}%{out[q]['neutral_of_sung'] * 100:16.1f}%")
    (T.ROOT / "outputs" / "neutral_third_vocal.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
