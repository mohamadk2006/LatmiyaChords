"""Print (NUL-separated) the files in data/raw/ that still need separating."""
import os
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nf = lambda t: unicodedata.normalize("NFC", t)
skip = set()
if (ROOT / "data" / "no_chords.txt").exists():
    skip = {l.strip() for l in (ROOT / "data" / "no_chords.txt").open(encoding="utf-8") if l.strip()}
if (ROOT / "data" / "failed.txt").exists():   # 26 Nov: Demucs failed on GPU and CPU: do not retry forever
    skip |= {nf(l.strip()) for l in (ROOT / "data" / "failed.txt").open(encoding="utf-8") if l.strip()}
done = {nf(d.name) for d in (ROOT / "data" / "stems" / "htdemucs").iterdir() if (d / "other.mp3").exists()}
cl = ROOT / "data" / "stems_tmp" / "claims"     # 27 Nov: being separated right now (maybe by the other Mac)
if cl.exists():
    skip |= {nf(d.name) for d in cl.iterdir() if not d.name.startswith("._")}
for p in sorted((ROOT / "data" / "raw").iterdir()):
    if p.name.startswith("._"):                    # macOS metadata files on the exFAT drive
        continue
    if p.suffix.lower() not in (".mp3", ".m4a", ".wav", ".flac", ".opus"):
        continue
    if nf(p.stem) in done or nf(p.stem) in skip or time.time() - p.stat().st_mtime < 120:
        continue
    sys.stdout.write(str(p) + "\0")
