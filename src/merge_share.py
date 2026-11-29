"""Bring a Studio / Mini share back into this MacBook's project (27 Nov, 3-machine plan).

From the machine's kit folder (e.g. /Volumes/NK SSD Pro/LatmiyaKit/mini or a network copy of ~/LatmiyaKit/studio):
  - per-song results: data/beats, data/labels, data/features, outputs/analysis (only files we do not have yet)
  - bars: entries of its data/bars.json that we do not have yet
  - stems: data/stems/htdemucs/<song> -> the drive (data/stems), unless --no-stems
(If this MacBook's make_bars runs at the same moment, its bars entries may be lost; the next round re-adds them.)
Then releases that machine's claims on the drive: finished songs are now in data/stems; songs it did not
finish go back to the queue of this MacBook. Last, rebuilds data/dataset.csv.
Usage: python src/merge_share.py <kit machine folder> [--no-stems] [--dry]
"""
import json
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nf = lambda t: unicodedata.normalize("NFC", t)
src = Path(sys.argv[1]); no_stems = "--no-stems" in sys.argv; dry = "--dry" in sys.argv
who = (src / "data" / "machine.conf").read_text().split("NAME=")[1].split()[0].strip('"')

copied = {}
for d in ("data/beats", "data/labels", "data/features", "outputs/analysis"):
    have = {nf(p.name) for p in (ROOT / d).iterdir()}
    new = [p for p in (src / d).iterdir() if not p.name.startswith("._") and nf(p.name) not in have]
    if d == "outputs/analysis":   # 27 Nov: skip failed analyses (no results inside); this MacBook redoes them
        new = [p for p in new if "Duration analysed" in p.read_text(errors="ignore")]
    copied[d] = len(new)
    if not dry:
        for p in new:
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, ROOT / d / p.name)
bars = json.loads((ROOT / "data" / "bars.json").read_text())
theirs = json.loads((src / "data" / "bars.json").read_text())
add = {k: v for k, v in theirs.items() if nf(k) not in {nf(x) for x in bars}}
copied["bars"] = len(add)
if not dry and add:
    bars.update(add)
    (ROOT / "data" / "bars.json").write_text(json.dumps(bars))

done = [p for p in (src / "data" / "stems" / "htdemucs").iterdir()
        if not p.name.startswith("._") and (p / "other.mp3").exists()]
copied["stems"] = 0
if not no_stems and not dry:
    for p in done:
        dst = ROOT / "data" / "stems" / "htdemucs" / p.name
        if not (dst / "other.mp3").exists():
            subprocess.run(["rsync", "-r", "--exclude", "._*", f"{p}/", f"{dst}.part/"], check=True)
            (Path(f"{dst}.part")).rename(dst)        # appears in one step, like separate_one.sh
            copied["stems"] += 1
released = 0
finished = {nf(p.name) for p in done}
claims = ROOT / "data" / "stems_tmp" / "claims"
for c in claims.iterdir():
    h = c / "host"
    if h.exists() and h.read_text().strip() == who:
        if no_stems and nf(c.name) in finished:   # stems stay on that machine: keep the claim, or the
            continue                              # MacBook would separate the song again
        if not dry:
            shutil.rmtree(c)
        released += 1
print(f"{who}: copied {copied}, released {released} claims ({len(done)} songs finished there)")
if not dry:
    subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "src/build_dataset.py")], check=True)
    print("dataset rebuilt:", sum(1 for _ in (ROOT / "data" / "features").iterdir()), "songs with features")
