"""Labels v3: Chordino's chord per beat, trusted where Chordino and BTC agree.

Chosen on the dev half of the synthetic benchmark (src/ext_eval.py): on majmin truth, Chordino alone
83.9% (dev) / 81.8% (test) vs our labeller 64.4% / 66.7%; where Chordino and BTC agree the label is
right 96.6% / 93.9% of the time, on ~70% of beats.

Same beat grid and file format as data/labels/<track>.csv (beat,time,chord,root,quality,confidence,bass);
confidence = 1 where trusted (Chordino == BTC, both a chord), else 0, so train_chords' CONF_CUT keeps
only the trusted beats. Also writes data/labels_consensus/ (trusted only where Chordino, BTC and our
old labeller (confident, maj/min) all agree: 96-99.7% on the synthetic benchmark) as a common
yardstick for comparing models trained on different labels.
Each beat takes the chord covering most of the beat interval.

Usage: python src/labels_v3.py
"""
import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

EXT = T.ROOT / "data" / "ext_labels" / "real"
OLD = T.ROOT / "data" / "labels"
V3 = T.ROOT / "data" / "labels_v3"
CONS = T.ROOT / "data" / "labels_consensus"
PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
nf = lambda s: unicodedata.normalize("NFC", s)


def read_lab(p):
    return [(float(s), float(e), int(c)) for s, e, c in (l.split() for l in p.read_text().splitlines())]


def per_beat(segs, starts, ends):
    out = []
    j = 0
    for s, e in zip(starts, ends):
        cover = Counter()
        while j < len(segs) and segs[j][1] <= s:
            j += 1
        k = j
        while k < len(segs) and segs[k][0] < e:
            cover[segs[k][2]] += min(e, segs[k][1]) - max(s, segs[k][0])
            k += 1
        out.append(cover.most_common(1)[0][0] if cover else -1)
    return np.array(out)


def main():
    V3.mkdir(exist_ok=True); CONS.mkdir(exist_ok=True)
    labs = {nf(p.stem): p for p in EXT.joinpath("chordino").glob("*.lab")}
    btcs = {nf(p.stem): p for p in EXT.joinpath("btc").glob("*.lab")}
    stats = Counter()
    for old in sorted(OLD.glob("*.csv")):
        k = nf(old.stem)
        if k not in labs or k not in btcs:
            stats["missing"] += 1
            continue
        rows = list(csv.DictReader(old.open(encoding="utf-8")))
        times = np.array([float(r["time"]) for r in rows])
        ends = np.append(times[1:], times[-1] + np.median(np.diff(times)))
        ch, bt = per_beat(read_lab(labs[k]), times, ends), per_beat(read_lab(btcs[k]), times, ends)
        trusted = (ch >= 0) & (ch == bt)
        old_ok = np.array([float(r["confidence"]) > T.CONF_CUT and r["quality"] in T.QUAL for r in rows])
        old_c = np.array([int(r["root"]) * 2 + T.QUAL.get(r["quality"], 0) if int(r["root"]) >= 0 else -9 for r in rows])
        cons = trusted & old_ok & (old_c == ch)
        stats["beats"] += len(rows); stats["trusted"] += trusted.sum(); stats["consensus"] += cons.sum()
        stats["old_ok"] += old_ok.sum(); stats["old_agree_chordino"] += (old_ok & (old_c == ch)).sum()
        for out, mask in ((V3, trusted), (CONS, cons)):
            with (out / old.name).open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["beat", "time", "chord", "root", "quality", "confidence", "bass"])
                for i, r in enumerate(rows):
                    c = int(ch[i])
                    name = "N" if c < 0 else PCS[c // 2] + ("m" if c % 2 else "")
                    w.writerow([r["beat"], r["time"], name, -1 if c < 0 else c // 2,
                                "N" if c < 0 else ("m" if c % 2 else "maj"), 1.0 if mask[i] else 0.0, ""])
        stats["tracks"] += 1
    print(dict(stats))
    print(f"trusted share {stats['trusted'] / stats['beats']:.1%}, consensus share {stats['consensus'] / stats['beats']:.1%}, "
          f"old confident labels agreeing with Chordino {stats['old_agree_chordino'] / stats['old_ok']:.1%}")


if __name__ == "__main__":
    main()
