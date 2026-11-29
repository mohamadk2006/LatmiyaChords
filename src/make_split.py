"""Freeze the train / validation / test split, by reciter (no reciter appears on two sides).

Only tracks with chords are included. Written once to data/split.json; training and
evaluation read it and never choose their own tracks.

Usage: python src/make_split.py          (refuses to overwrite an existing split)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST = ["Qahtan Al-Budairi", "Khudair Abbas", "Muslim Al-Waeli", "Sayyed Salam Al-Husseini", "Murtadha Harb", "own production"]
VAL = ["Mustafa Al-Sudani", "Mohammad Baqir Al-Khaqani"]

if __name__ == "__main__":
    out = ROOT / "data" / "split.json"
    if out.exists() and "--force" not in sys.argv:
        sys.exit("data/split.json already exists; it is frozen on purpose (use --force to rebuild)")
    split = {"train": [], "val": [], "test": []}
    hours = {"train": 0.0, "val": 0.0, "test": 0.0}
    for r in csv.DictReader((ROOT / "data" / "dataset.csv").open(encoding="utf-8")):
        no_chords = float(r["pads_share"]) <= 0.04 and float(r["pads_chord_fit"]) < 0.65
        if no_chords or float(r["pads_chord_fit"]) < 0.68:
            continue
        side = "test" if r["reciter"] in TEST else "val" if r["reciter"] in VAL else "train"
        split[side].append({"track": r["file"].rsplit(".", 1)[0], "reciter": r["reciter"]})
        hours[side] += float(r["duration_min"]) / 60
    out.write_text(json.dumps(split, ensure_ascii=False, indent=1))
    for k in split:
        recs = sorted({t["reciter"] for t in split[k]})
        print(f"{k:5s} {len(split[k]):3d} tracks {hours[k]:5.1f} h | {len(recs)} reciters: {', '.join(recs)}")
