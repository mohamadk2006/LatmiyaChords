"""Link the project's data folders to the external drive (1 Dec).

The audio, the Demucs stems and the per-song data are too large (and the audio is copyrighted) for GitHub, so they
live on the external drive under LatmiyaChords/:
  raw/, stems/                     songs and Demucs stems (stems/htdemucs/<song>/{vocals,other,bass,drums}.mp3)
  project_data/                    beats, labels (+ v3, consensus), label_scores, features, bars.json
This script makes data/<name> point to them, so every script in src/ finds them where it expects.
Read-only use is enough for analysis: write your own outputs inside the repo (outputs/, data/), not on the drive.

Usage: python src/link_data.py "/Volumes/<drive name>/LatmiyaChords"        (macOS)
       python src/link_data.py "E:\\LatmiyaChords"                         (Windows: needs Developer Mode or an
                                                                            administrator shell for symlinks)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINKS = {"raw": "raw", "stems": "stems", "beats": "project_data/beats", "labels": "project_data/labels",
         "labels_v3": "project_data/labels_v3", "labels_consensus": "project_data/labels_consensus",
         "label_scores": "project_data/label_scores", "features": "project_data/features",
         "bars.json": "project_data/bars.json"}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    drive = Path(sys.argv[1]).expanduser()
    missing = [s for s in LINKS.values() if not (drive / s).exists()]
    if missing:
        sys.exit(f"Not found on the drive under {drive}: {', '.join(missing)}")
    for name, src in LINKS.items():
        dst = ROOT / "data" / name
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            print(f"skip data/{name}: a real file or folder is already there (move it away to link the drive)")
            continue
        os.symlink(drive / src, dst, target_is_directory=(drive / src).is_dir())
        print(f"data/{name} -> {drive / src}")
    n = sum(1 for _ in (ROOT / "data" / "stems" / "htdemucs").iterdir())
    print(f"OK: {n} songs with stems, {len(list((ROOT / 'data' / 'labels').glob('*.csv')))} label files")


if __name__ == "__main__":
    main()
