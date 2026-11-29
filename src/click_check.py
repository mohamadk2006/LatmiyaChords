"""Make a short clip of a track with a click on every detected beat, to check beats by ear.

Usage: python src/click_check.py "<track name prefix>" [--start 300] [--dur 40]
Output: outputs/beat_check/<track>_click.wav   (run src/beats.py --all first)
"""
import argparse
import json
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
nf = lambda t: unicodedata.normalize("NFC", t)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--start", type=float, default=300)
    ap.add_argument("--dur", type=float, default=40)
    a = ap.parse_args()
    raw = next(p for p in sorted((ROOT / "data" / "raw").iterdir()) if nf(p.name).startswith(nf(a.name)))
    b = json.loads(next(p for p in (ROOT / "data" / "beats").iterdir() if nf(p.stem) == nf(raw.stem)).read_text())
    y, sr = librosa.load(raw, sr=22050, offset=a.start, duration=a.dur)
    beats = np.array(b["beats"]) - a.start
    beats = beats[(beats >= 0) & (beats < a.dur)]
    click = librosa.clicks(times=beats, sr=sr, length=len(y), click_freq=1500, click_duration=0.05)
    out = ROOT / "outputs" / "beat_check" / (raw.stem[:40].strip() + "_click.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, 0.7 * y / (np.abs(y).max() + 1e-9) + 0.5 * click, sr)
    print(out.name, "| tempo", b["tempo"], "| beats in clip", len(beats))
