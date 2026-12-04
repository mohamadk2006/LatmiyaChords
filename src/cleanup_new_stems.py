"""Free disk space after a processing batch (agreed with the user), for NEW tracks only
(raw files downloaded after the first batch, cutoff CUT below; the original 194 are never touched):
  - chord-free tracks (make_split.py rule: pads_share <= 0.04 and pads_chord_fit < 0.65): the whole
    stem folder is deleted and the name is added to data/no_chords.txt (pending.py then skips it)
  - every other new track: only drums.mp3 is deleted, once data/beats/<track>.json and the
    survey (outputs/analysis/<track>.txt with BASS) exist; vocals/other/bass are kept
Usage: python src/cleanup_new_stems.py [--dry]
"""
import csv, shutil, sys, unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEMS = ROOT / "data" / "stems" / "htdemucs"
nf = lambda t: unicodedata.normalize("NFC", t)
CUT = datetime(2026, 11, 25).timestamp()
dry = "--dry" in sys.argv

new = {nf(p.stem) for p in (ROOT / "data" / "raw").iterdir() if p.stat().st_mtime >= CUT}
rows = {nf(r["file"].rsplit(".", 1)[0]): r for r in csv.DictReader((ROOT / "data" / "dataset.csv").open(encoding="utf-8"))}
nochords = ROOT / "data" / "no_chords.txt"
listed = {l.strip() for l in nochords.read_text(encoding="utf-8").splitlines() if l.strip()}
freed, dropped, drums = 0, [], 0
for d in sorted(STEMS.iterdir()):
    name = nf(d.name)
    if name not in new or name not in rows:
        continue
    r = rows[name]
    if not (ROOT / "data" / "beats" / f"{d.name}.json").exists():
        continue
    an = ROOT / "outputs" / "analysis" / f"{d.name}.txt"
    if not (an.exists() and "BASS" in an.read_text(errors="ignore")):
        continue
    try:
        chord_free = float(r["pads_share"]) <= 0.04 and float(r["pads_chord_fit"]) < 0.65
    except ValueError:
        continue
    if chord_free:
        size = sum(f.stat().st_size for f in d.iterdir())
        dropped.append(name); freed += size
        if not dry:
            shutil.rmtree(d)
            if name not in listed:
                with nochords.open("a", encoding="utf-8") as f:
                    f.write(name + "\n")
    elif (d / "drums.mp3").exists():
        freed += (d / "drums.mp3").stat().st_size; drums += 1
        if not dry:
            (d / "drums.mp3").unlink()
print(f"{'would free' if dry else 'freed'} {freed / 1e9:.2f} GB: {len(dropped)} chord-free tracks removed, {drums} drums stems removed")
for n in dropped:
    print("  chord-free:", n[:70])
