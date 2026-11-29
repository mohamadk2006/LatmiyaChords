"""Save the labeller's per-beat scores for the 24 major/minor chords (for soft-label training).

The hard labels in data/labels/ keep only the Viterbi winner. Here the same labeller (same
stems, beats and PARAMS) is re-run and the score of every major and minor chord is kept, so a
beat where Am and C scored almost the same can be told apart from a beat where Am clearly won.
The re-run Viterbi path is compared with the stored CSV as a consistency check.

Usage: python src/export_scores.py [--jobs 4]       -> data/label_scores/<track>.npz
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import label_chords as L

OUT = L.ROOT / "data" / "label_scores"
IDX24 = [L.CHORDS.index((r, q)) for r in range(12) for q in ("", "m")]   # class 2r = major, 2r+1 = minor


def run(d):
    d = Path(d)
    bj, lab = L.BEATS / (d.name + ".json"), L.OUT / (d.name + ".csv")
    if not (bj.exists() and lab.exists()):
        return d.name, None
    pads, bass = L.load_stem(d, "other"), L.load_stem(d, "bass")
    P, Bc, ep, eb, _ = L.features(pads, bass, json.loads(bj.read_text())["beats"])
    path, conf, E = L.decode(P, Bc, ep, eb, return_scores=True)
    stored = [r["chord"] for r in csv.DictReader(lab.open(encoding="utf-8"))]
    agree = float(np.mean([L.NAMES[k] == s for k, s in zip(path, stored)])) if stored else 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / (d.name + ".npz"), s24=E[IDX24].T.astype(np.float32), conf=conf.astype(np.float32))
    return d.name, agree


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    dirs = sorted(d for d in L.STEMS.iterdir() if (d / "other.mp3").exists())
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, agree in ex.map(run, dirs):
            print(f"{name[:40]:40s} agreement with stored labels: {agree}", flush=True)
    print("SCORES_DONE")
