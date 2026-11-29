"""Is the CNN reading the singer, or chord bleed left in the Demucs vocals stem?

Real use: a clean vocal recording, no pads in it. If the CNN scores well where nobody sings,
it must be hearing the accompaniment that leaked into the vocal stem (data leakage, C2).

Tests, on the validation reciters, CNN vs the histogram GRU:
  1. accuracy split by how much of the beat is sung (voiced share from pYIN)
  2. same model with the spectrogram blanked on unvoiced frames-beats (voiced share < 0.2)
  3. how much pad energy is in the vocals stem at all: CQT energy on silent beats

Usage: python src/leak_check.py <exp model tag, e.g. cnn+hist_s0>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import train_chords as T
import train_cnn as C
from evaluate import load_model

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "cnn+hist_s0"
    data = C.add_cqt(I.add_conf(T.load_split()))
    val = data["val"]
    cnn = C.predictor([C.load(I.EXP / f"{tag}.pt")])
    gru = load_model("gru")
    bins = [(0, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 1.01)]
    print(f"{'voiced share of beat':22s} {'beats':>7s} {'GRU (histogram)':>16s} {'CNN':>8s}")
    res = {}
    for name, p in (("gru", gru), ("cnn", cnn)):
        res[name] = [(p(t), t) for t in val]
    for lo, hi in bins:
        row = []
        for name in ("gru", "cnn"):
            ok = n = 0
            for (r, q), t in res[name]:
                v = t["x"][:, 24]
                m = t["ok_chord"] & (v >= lo) & (v < hi)
                ok += ((r == t["root"]) & (q == t["qual"]))[m].sum(); n += m.sum()
            row.append((ok / max(n, 1), n))
        print(f"{lo:.2f}-{min(hi, 1):.2f}{'':13s} {row[0][1]:7d} {row[0][0]:16.1%} {row[1][0]:8.1%}")
    # blank the spectrogram where the reciter is (almost) silent
    for t in val:
        t["cqt_orig"] = t["cqt"]
        t["cqt"] = t["cqt"] * (t["x"][:, 24] >= 0.2)[:, None, None].astype(np.float16)
    s = T.score(val, C.predictor([C.load(I.EXP / f"{tag}.pt")]))["chord"]
    print(f"CNN with spectrogram blanked on beats sung < 20%: val chord {s:.1%}")
    e_sil = np.concatenate([t["cqt_orig"][t["x"][:, 24] < 0.05].astype(float).mean((1, 2)) for t in val])
    e_voc = np.concatenate([t["cqt_orig"][t["x"][:, 24] > 0.7].astype(float).mean((1, 2)) for t in val])
    print(f"mean vocal-stem level (0-1 scale): silent beats {e_sil.mean():.3f}, sung beats {e_voc.mean():.3f}")
