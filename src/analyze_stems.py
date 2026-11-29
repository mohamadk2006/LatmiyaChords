"""Chord check on Demucs stems (run after `demucs -n htdemucs`).

For each track folder (vocals/drums/bass/other), reports:
  - loudness share of each stem
  - triad-template fit of the "other" stem (pads/keys) per half-bar
    (calibrated on test.wav: real chord pads scored 0.83, full mixes ~0.65)
  - how many distinct notes the pads play per segment
  - chord sequence from pads and root sequence from bass

Usage: python src/analyze_stems.py data/stems/htdemucs/<track> [...]
       --bpm N   use a known tempo instead of beat tracking
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import librosa
import numpy as np

SR, HOP = 22050, 512
PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
TRIADS = []
for r in range(12):
    for q, iv in (("", (0, 4, 7)), ("m", (0, 3, 7))):
        t = np.zeros(12)
        t[[(r + k) % 12 for k in iv]] = 1
        TRIADS.append((PCS[r] + q, t / np.sqrt(3)))


def load_stem(d, name):
    for ext in (".wav", ".mp3", ".flac"):
        p = Path(d) / f"{name}{ext}"
        if p.exists():
            return librosa.load(p, sr=SR)[0]
    raise FileNotFoundError(f"{d}/{name}.*")


def segments(drums, n_samples, bpm, name=None):
    saved = Path(__file__).resolve().parent.parent / "data" / "beats" / f"{name}.json"
    if not bpm and name and saved.exists():      # beats from src/beats.py
        b = json.loads(saved.read_text())
        fr = librosa.time_to_frames(np.array(b["beats"]), sr=SR, hop_length=HOP)
        return fr[::2], b["tempo"]
    if bpm:
        step = 2 * 60 / bpm
        times = np.arange(0, n_samples / SR, step)
        return librosa.time_to_frames(times, sr=SR, hop_length=HOP), bpm
    tempo, beats = librosa.beat.beat_track(y=drums, sr=SR, hop_length=HOP)
    return beats[::2], float(np.atleast_1d(tempo)[0])  # half-bar = 2 beats


def analyse(y, seg):
    ch = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    cb = librosa.util.sync(ch, seg, aggregate=np.mean)
    e = librosa.util.sync(librosa.feature.rms(y=y, hop_length=HOP), seg, aggregate=np.mean)[0]
    keep = e > 0.2 * np.percentile(e, 95)
    fits, labels, roots = [], [], []
    for i in range(cb.shape[1]):
        x = cb[:, i]
        s, n = max((x @ t / (np.linalg.norm(x) + 1e-9), n) for n, t in TRIADS)
        fits.append(s)
        labels.append(n if keep[i] else "·")
        roots.append(PCS[int(np.argmax(x))] if keep[i] else "·")
    fits = np.array(fits)[keep] if keep.any() else np.array([0.0])
    active = (cb / (cb.max(0, keepdims=True) + 1e-9) > 0.6).sum(0)[keep] if keep.any() else np.array([0])
    return fits.mean(), active.mean(), keep.mean(), labels, roots


def run(d, bpm=None):
    st = {n: load_stem(d, n) for n in ("vocals", "drums", "bass", "other")}
    rms = {n: float(np.sqrt(np.mean(v**2))) for n, v in st.items()}
    tot = sum(rms.values())
    seg, tempo = segments(st["drums"], len(st["other"]), bpm, Path(d).name)
    fit, act, cover, labels, _ = analyse(st["other"], seg)
    _, _, bcover, _, broots = analyse(st["bass"], seg)
    played = [l for l in labels if l != "·"]
    changes = np.mean([a != b for a, b in zip(played, played[1:])]) if len(played) > 1 else 0
    top = Counter(played).most_common(5)
    btop = Counter(r for r in broots if r != "·").most_common(4)
    print(f"\n=== {Path(d).name}")
    print("Stem loudness: " + ", ".join(f"{n} {rms[n]/tot:.0%}" for n in rms) + f" | tempo {tempo:.0f}")
    print(f"PADS  fit {fit:.2f} | notes/segment {act:.1f} | active {cover:.0%} of segments | chord changes {changes:.0%}")
    print("      top chords: " + ", ".join(f"{c} {k/len(played):.0%}" for c, k in top) if played else "      (silent)")
    print("      sample: " + " ".join(labels[40:72]))
    print(f"BASS  active {bcover:.0%} | top roots: " + ", ".join(f"{c} {k}" for c, k in btop))
    print("      sample: " + " ".join(broots[40:72]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--bpm", type=float)
    a = ap.parse_args()
    for d in a.dirs:
        run(d, a.bpm)
