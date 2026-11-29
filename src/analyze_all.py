"""Run both analyses on every separated track and save the text output.

For each folder in data/stems/htdemucs/ that has finished stems:
  - src/analyze_track.py on the original file in data/raw/   (pitch, tonic, quarter tones)
  - src/analyze_stems.py on the stems                          (pads chord fit, bass)
Output goes to outputs/analysis/<track>.txt. Tracks already analysed are skipped.

Usage: python src/analyze_all.py [--jobs 3]
"""
import argparse
import subprocess
import unicodedata
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEMS = ROOT / "data" / "stems" / "htdemucs"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "analysis"
STEMS_ONLY = False
NOISE = ("warn", "Warning", "return super", "stft(", "D = ")


def clean(text):
    return "\n".join(l for l in text.splitlines() if l.strip() and not any(n in l for n in NOISE))


def raw_file(name):
    for ext in (".mp3", ".m4a", ".wav", ".flac", ".opus"):
        p = RAW / (name + ext)
        if p.exists():
            return p
    return None


def run_one(d):
    name = d.name
    out = OUT / (name + ".txt")
    if out.exists() and "BASS" in out.read_text(errors="ignore"):
        if not STEMS_ONLY:
            return name, "skip"
        head = out.read_text(errors="ignore").split("===")[0].rstrip("\n")
        r = subprocess.run([sys.executable, str(ROOT / "src" / "analyze_stems.py"), str(d)],
                           capture_output=True, text=True, timeout=3600)
        tail = clean(r.stdout + "\n" + r.stderr)
        if "BASS" not in tail:
            return name, "FAILED"
        out.write_text(head + "\n" + tail + "\n")
        return name, "ok"
    parts = []
    raw = raw_file(name)
    try:
        if raw is not None:
            r = subprocess.run([sys.executable, str(ROOT / "src" / "analyze_track.py"), str(raw)],
                               capture_output=True, text=True, timeout=3600)
            parts.append(clean(r.stdout + "\n" + r.stderr))
        else:
            parts.append("File: (original not found in data/raw)")
        r = subprocess.run([sys.executable, str(ROOT / "src" / "analyze_stems.py"), str(d)],
                           capture_output=True, text=True, timeout=3600)
        parts.append(clean(r.stdout + "\n" + r.stderr))
    except Exception as e:  # keep going on any single-track failure
        parts.append(f"ERROR: {e}")
    out.write_text("\n".join(parts) + "\n")
    return name, "ok" if "BASS" in parts[-1] else "FAILED"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", help="analyse only the track folder with this exact name")
    ap.add_argument("--stems-only", action="store_true", help="redo only the stems part (after new beats)")
    a = ap.parse_args()
    STEMS_ONLY = a.stems_only
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in STEMS.iterdir() if (d / "other.mp3").exists())
    if a.only:
        nf = lambda t: unicodedata.normalize("NFC", t)
        dirs = [d for d in dirs if nf(d.name) == nf(a.only)]
    print(f"{len(dirs)} separated tracks", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, status in ex.map(run_one, dirs):
            print(status, name, flush=True)
    print("ANALYSIS_DONE", flush=True)
