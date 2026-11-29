"""Delete the internal backup copies once the external copy is verified (26 Nov, approved by the user).
Every file under data/raw_internal and data/stems_internal must exist under the external drive's
raw/ and stems/ with the same size in bytes; otherwise nothing is deleted.
Usage: python src/verify_and_free.py [--dry]
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = Path("/Volumes/عاشوراء/LatmiyaChords")
dry = "--dry" in sys.argv
pairs = [(ROOT / "data" / "raw_internal", EXT / "raw"), (ROOT / "data" / "stems_internal", EXT / "stems")]
total, bad = 0, []
for src, dst in pairs:
    if not src.exists():
        print("missing", src); sys.exit(1)
    n = 0
    for f in src.rglob("*"):
        if f.is_file():
            g = dst / f.relative_to(src)
            if not g.is_file() or g.stat().st_size != f.stat().st_size:
                bad.append(str(f.relative_to(ROOT)))
            n += 1; total += f.stat().st_size
    print(f"{src.name}: {n} files checked")
if bad:
    print(f"NOT DELETED: {len(bad)} files missing or different on the drive, e.g.", bad[:3]); sys.exit(1)
print(f"all files verified ({total / 1e9:.1f} GB)")
if not dry:
    for src, _ in pairs:
        shutil.rmtree(src)
    print("DELETED internal copies")
