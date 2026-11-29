"""Sub-beat and held-note vocal features (29 Nov experiment: is the per-beat histogram too coarse?).

From the pitch track already stored in data/features/<track>.npz (f0, vprob, beat_times; no new pYIN), build per beat
three extra 24-bin quarter-tone histograms, each normalised to sum 1 (zeros where nothing is sung):
  first   frames in the first half of the beat
  second  frames in the second half of the beat
  held    frames inside a held note: the same quarter-tone bin for >= HELD_S seconds in a row
The per-beat histogram loses *when* a note falls in the beat and *how long* it is held; held and stressed notes
are the ones that usually decide the harmony.
Saved to data/features_sub/<track>.npz: sub (beats, 72) = [first | second | held].
Usage: python src/subbeat_features.py [split json]      (default: the splits used by the models)
"""
import json
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FEAT, OUT = ROOT / "data" / "features", ROOT / "data" / "features_sub"
SR, HOP, HELD_S = 22050, 512, 0.25
C1 = 32.703195662574764           # librosa.note_to_hz("C1"), same reference as extract_features.py
nf = lambda t: unicodedata.normalize("NFC", t)


def norm(h):
    return h / (h.sum(1, keepdims=True) + 1e-6)


def sub_features(f0, vprob, beat_times):
    t = np.arange(len(f0)) * HOP / SR
    ok = np.isfinite(f0) & (f0 > 0)
    bins = np.full(len(f0), -1)
    bins[ok] = np.round(24 * np.log2(f0[ok] / C1)).astype(int) % 24
    # held: runs of the same bin at least HELD_S long
    held = np.zeros(len(f0), bool)
    min_run, i = int(round(HELD_S * SR / HOP)), 0
    while i < len(bins):
        j = i
        while j + 1 < len(bins) and bins[j + 1] == bins[i]:
            j += 1
        if bins[i] >= 0 and j - i + 1 >= min_run:
            held[i:j + 1] = True
        i = j + 1
    B = len(beat_times)
    ends = np.append(beat_times[1:], t[-1] + 1e-3)
    mids = (beat_times + ends) / 2
    idx = np.searchsorted(np.append(beat_times, ends[-1]), t, side="right") - 1
    first, second, hh = (np.zeros((B, 24), np.float32) for _ in range(3))
    w = np.nan_to_num(vprob.astype(np.float32))
    for b in range(B):
        m = (idx == b) & ok
        if not m.any():
            continue
        a = m & (t < mids[b])
        np.add.at(first[b], bins[a], w[a])
        np.add.at(second[b], bins[m & ~a], w[m & ~a])
        np.add.at(hh[b], bins[m & held], w[m & held])
    return np.concatenate([norm(first), norm(second), norm(hh)], 1).astype(np.float32)


def run(name):
    out = OUT / (name + ".npz")
    if out.exists():
        return "skip"
    files = {nf(p.stem): p for p in FEAT.glob("*.npz")}
    d = np.load(files[nf(name)])
    np.savez_compressed(out, sub=sub_features(d["f0"], d["vprob"], d["beat_times"]))
    return "ok"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    splits = sys.argv[1:] or ["split_v3.json"]
    names = sorted({t["track"] for s in splits for v in json.loads((ROOT / "data" / s).read_text()).values() for t in v})
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(run, names))
    print({k: res.count(k) for k in set(res)}, "of", len(names))
