"""Vocal features per beat, aligned with the chord labels in data/labels/.

For every track that has chord labels: pitch-track the Demucs vocals stem (pYIN), then
for each beat build a 24-bin pitch-class histogram (quarter-tone resolution, so the
neutral 2nds/3rds of Bayati, Rast, Saba land in their own bins).

Saved to data/features/<track>.npz:
  hist24      (beats, 24)  pitch-class histogram per beat, weighted by voicing confidence
  voiced      (beats,)     share of the beat that is sung
  level       (beats,)     vocal loudness of the beat relative to the track
  beat_times  (beats,)     start time of each beat (same rows as the label CSV)
  f0, vprob   per frame    raw pitch track, kept so features can be rebuilt without pYIN

Usage: python src/extract_features.py [--jobs 5]
"""
import argparse
import csv
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STEMS = ROOT / "data" / "stems" / "htdemucs"
LABELS = ROOT / "data" / "labels"
OUT = ROOT / "data" / "features"
SR, HOP = 22050, 512
nf = lambda t: unicodedata.normalize("NFC", t)


def beat_histograms(f0, vprob, rms, beat_times):
    t = librosa.frames_to_time(np.arange(len(f0)), sr=SR, hop_length=HOP)
    ok = np.isfinite(f0) & (f0 > 0)
    bins = np.full(len(f0), -1)
    # 24 bins per octave, bin 0 = C, bin 1 = C half-sharp, bin 2 = C#, ...
    bins[ok] = np.round(24 * np.log2(f0[ok] / librosa.note_to_hz("C1"))).astype(int) % 24
    edges = np.append(beat_times, t[-1] + 1)
    B = len(beat_times)
    hist, voiced, level = np.zeros((B, 24), np.float32), np.zeros(B, np.float32), np.zeros(B, np.float32)
    idx = np.searchsorted(edges, t, side="right") - 1
    ref = np.percentile(rms, 90) + 1e-9
    for b in range(B):
        m = idx == b
        if not m.any():
            continue
        mv = m & ok
        np.add.at(hist[b], bins[mv], vprob[mv])
        voiced[b] = mv.sum() / m.sum()
        level[b] = min(2.0, rms[m].mean() / ref)
    return hist, voiced, level


def run(name):
    out = OUT / (name + ".npz")
    if out.exists():
        return name, "skip"
    try:
        rows = list(csv.DictReader((LABELS / (name + ".csv")).open(encoding="utf-8")))
        beat_times = np.array([float(r["time"]) for r in rows])
        y = librosa.load(STEMS / name / "vocals.mp3", sr=SR)[0]
        f0, vflag, vprob = librosa.pyin(y, sr=SR, hop_length=HOP, frame_length=2048,
                                        fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"))
        f0 = np.where(vflag, f0, np.nan)
        rms = librosa.feature.rms(y=y, hop_length=HOP)[0][:len(f0)]
        hist, voiced, level = beat_histograms(f0, vprob, rms, beat_times)
        np.savez_compressed(out, hist24=hist, voiced=voiced, level=level, beat_times=beat_times.astype(np.float32),
                            f0=f0.astype(np.float32), vprob=vprob.astype(np.float16))
        return name, f"ok {len(beat_times)} beats, voiced {voiced.mean():.0%}"
    except Exception as e:
        return name, f"FAILED {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in LABELS.glob("*.csv") if (STEMS / p.stem / "vocals.mp3").exists())
    print(len(names), "tracks with labels and a vocals stem", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, status in ex.map(run, names):
            if status != "skip":
                print(status, "|", name[:50], flush=True)
    print("FEATURES_DONE")
