"""Find where bars start in each track, from the drum accents, following drift.

Beats come from data/beats/. Bars are 4 beats. The bar start is the beat position (0-3) with
the strongest drum hit, but that position is NOT constant over a 15-minute track: the beat
tracker slips now and then and the music has pick-ups and pauses. So the position is estimated
in overlapping 64-beat windows and a Viterbi path keeps it steady unless the drums insist.

Saved to data/bars.json: {track: {"starts": [beat indices of bar starts], "shifts": n, "contrast": c}}

Usage: python src/make_bars.py
"""
import json
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beats as B

nf = lambda t: unicodedata.normalize("NFC", t)
FEAT = B.ROOT / "data" / "features"
WIN, HOP_B, SWITCH_COST = 64, 16, 1.5


def bar_starts(acc):
    """acc: drum hit strength per beat -> (bar start indices, number of phase shifts, contrast)."""
    n = len(acc)
    idx = np.arange(n)
    wins = list(range(0, max(1, n - WIN + 1), HOP_B)) or [0]
    E = []
    for s in wins:
        seg, ph = acc[s:s + WIN], idx[s:s + WIN] % 4
        m = np.array([seg[ph == p].mean() if (ph == p).any() else 0 for p in range(4)])
        E.append((m - m.mean()) / (m.std() + 1e-9))            # z-score: how much each position stands out
    E = np.array(E)
    D, back = E[0].copy(), []
    for e in E[1:]:
        M = D[:, None] - SWITCH_COST * (1 - np.eye(4))
        back.append(M.argmax(0)); D = M.max(0) + e
    path = [int(D.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    path = path[::-1]
    phase = np.zeros(n, int)
    for s, p in zip(wins, path):                               # each window owns its central hop
        a = s + (WIN - HOP_B) // 2 if s > 0 else 0
        phase[a:] = p
    starts = [int(i) for i in idx if (i - phase[i]) % 4 == 0]
    # drop bar starts that would make a bar shorter than 3 beats at a phase shift
    keep = [starts[0]] if starts else []
    for s in starts[1:]:
        if s - keep[-1] >= 3:
            keep.append(s)
    contrast = float(np.mean([E[i, p] for i, p in enumerate(path)]))
    return keep, int(np.sum(np.diff(path) != 0)), contrast


def one(stem_dir):
    try:
        f = next(p for p in FEAT.glob("*.npz") if nf(p.stem) == nf(stem_dir.name))
    except StopIteration:
        return None
    bt = np.load(f)["beat_times"]
    o = librosa.onset.onset_strength(y=B.load_stem(stem_dir, "drums"), sr=B.SR, hop_length=B.HOP)
    fr = np.clip((bt * B.FPS).astype(int), 1, len(o) - 3)
    acc = np.maximum.reduce([o[fr - 1], o[fr], o[fr + 1], o[fr + 2]])
    starts, shifts, contrast = bar_starts(acc)
    return nf(stem_dir.name), {"starts": starts, "shifts": shifts, "contrast": round(contrast, 2)}


def one_mix(raw):
    """26 Nov: new tracks whose drums stem was already deleted: accents from the full mix
    (latmiya percussion dominates the mix). Used only to fit chord transitions in training."""
    f = next((p for p in FEAT.glob("*.npz") if nf(p.stem) == nf(raw.stem)), None)
    if f is None:
        return None
    bt = np.load(f)["beat_times"]
    y, _ = librosa.load(raw, sr=B.SR, mono=True)
    o = librosa.onset.onset_strength(y=y, sr=B.SR, hop_length=B.HOP)
    fr = np.clip((bt * B.FPS).astype(int), 1, len(o) - 3)
    acc = np.maximum.reduce([o[fr - 1], o[fr], o[fr + 1], o[fr + 2]])
    starts, shifts, contrast = bar_starts(acc)
    return nf(raw.stem), {"starts": starts, "shifts": shifts, "contrast": round(contrast, 2), "source": "mix"}


if __name__ == "__main__" and "--mix-missing" in sys.argv:
    out = B.ROOT / "data" / "bars.json"
    old = json.loads(out.read_text())
    split = json.loads((B.ROOT / "data" / "split_v2.json").read_text())
    need = {nf(t["track"]) for v in split.values() for t in v} - set(old)
    raws = [p for p in (B.ROOT / "data" / "raw").glob("*.mp3") if nf(p.stem) in need]
    with ProcessPoolExecutor(5) as ex:
        add = dict(r for r in ex.map(one_mix, raws) if r)
    old.update(add)
    out.write_text(json.dumps(old, ensure_ascii=False))
    print(f"added {len(add)} of {len(need)} missing tracks (from the mix)")
    sys.exit()

if __name__ == "__main__" and "--new-only" in sys.argv:   # 26 Nov: add tracks not in bars.json yet
    out = B.ROOT / "data" / "bars.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    dirs = sorted(d for d in B.STEMS.iterdir() if (d / "drums.mp3").exists() and nf(d.name) not in old)
    with ProcessPoolExecutor(5) as ex:
        add = dict(r for r in ex.map(one, dirs) if r)
    old.update(add)
    out.write_text(json.dumps(old, ensure_ascii=False))
    print(f"bars: added {len(add)} tracks")
    sys.exit()

if __name__ == "__main__":
    dirs = sorted(d for d in B.STEMS.iterdir() if (d / "drums.mp3").exists())
    with ProcessPoolExecutor(5) as ex:
        res = dict(r for r in ex.map(one, dirs) if r)
    (B.ROOT / "data" / "bars.json").write_text(json.dumps(res, ensure_ascii=False))
    sh = np.array([v["shifts"] for v in res.values()])
    print(len(res), "tracks | bar-position shifts per track: median %d, max %d | tracks with no shift: %d" % (np.median(sh), sh.max(), (sh == 0).sum()))
