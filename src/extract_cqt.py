"""Beat-synchronous vocal spectrogram patches for the CNN model (EECE 490 chapters 2 and 7).

For each labelled track: constant-Q transform of the Demucs vocals stem, 24 bins per octave
(quarter tones, like the hand-made histogram) over 5 octaves from C2 (65 Hz) to ~2 kHz, so
bin 0 is a C and every 24 bins is one octave. Each beat is cut into 8 equal sub-steps, so a
beat becomes a 120 x 8 image: pitch on one axis, time inside the beat on the other. This keeps
what the histogram throws away: which notes are held, note order, harmonics and register.

Saved to data/cqt/<track>.npy, shape (beats, 120, 8), float16, values in [0, 1]
(log magnitude, 0 = 80 dB below the track's loudest bin). Rows match data/features.

Usage: python src/extract_cqt.py [--jobs 5]
"""
import argparse
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STEMS, FEAT, OUT = ROOT / "data" / "stems" / "htdemucs", ROOT / "data" / "features", ROOT / "data" / "cqt"
SR, HOP, BINS, SUB = 22050, 256, 120, 8
nf = lambda t: unicodedata.normalize("NFC", t)


def run(feat_path):
    feat_path = Path(feat_path)
    name = feat_path.stem
    out = OUT / (name + ".npy")
    if out.exists():
        return name, "skip"
    stems = {nf(p.name): p for p in STEMS.iterdir()}
    d = stems.get(nf(name))
    if d is None or not (d / "vocals.mp3").exists():
        return name, "no stem"
    y = librosa.load(d / "vocals.mp3", sr=SR)[0]
    X = cqt_beats(y, np.load(feat_path)["beat_times"].astype(float))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(out, X)
    return name, f"ok {len(X)} beats"


def cqt_beats(y, bt):
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C2"), n_bins=BINS,
                           bins_per_octave=24, tuning=0.0))            # A440, same reference as the histogram
    L = np.clip((librosa.amplitude_to_db(C, ref=np.max) + 80) / 80, 0, 1)
    t_end = len(y) / SR
    edges = np.append(bt, min(t_end, bt[-1] + (bt[-1] - bt[-2]) if len(bt) > 1 else t_end))
    frames = librosa.frames_to_time(np.arange(L.shape[1]), sr=SR, hop_length=HOP)
    X = np.zeros((len(bt), BINS, SUB), np.float16)
    for b in range(len(bt)):
        sub = np.linspace(edges[b], edges[b + 1], SUB + 1)
        idx = np.searchsorted(frames, sub)
        for s in range(SUB):
            a, e = idx[s], max(idx[s + 1], idx[s] + 1)
            if a < L.shape[1]:
                X[b, :, s] = L[:, a:e].mean(1)
    return X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    files = sorted(FEAT.glob("*.npz"))
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, s in ex.map(run, files):
            print(f"{name[:40]:40s} {s}", flush=True)
    print("CQT_DONE")
