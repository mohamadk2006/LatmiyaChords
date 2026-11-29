"""Split waiting songs between the Mac Studio and the Mac mini (27 Nov, 3-machine plan).

Takes the songs still waiting for separation (src/pending.py), leaves the first KEEP for this MacBook,
and deals the rest out in the pattern studio, studio, mini (the Studio is about twice as fast), up to
N_STUDIO / N_MINI songs. Each chosen song is claimed on the drive (data/stems_tmp/claims/<song>/host =
studio or mini) so this MacBook skips it. Writes data/shares/<machine>.txt (one file path per line).
Usage: python src/make_shares.py [N_STUDIO=2200] [N_MINI=1100] [KEEP=150]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
args = [int(a) for a in sys.argv[1:]] + [2200, 1100, 150][len(sys.argv) - 1:]
n_s, n_m, keep = args[:3]
out = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "src/pending.py")], capture_output=True, text=True).stdout
pend = [x for x in out.split("\0") if x][keep:]
share = {"studio": [], "mini": []}
for i, f in enumerate(pend):
    who = "mini" if i % 3 == 2 else "studio"
    if len(share[who]) < (n_s if who == "studio" else n_m):
        share[who].append(f)
(ROOT / "data" / "shares").mkdir(exist_ok=True)
claims = ROOT / "data" / "stems_tmp" / "claims"
claims.mkdir(parents=True, exist_ok=True)
for who, files in share.items():
    (ROOT / "data" / "shares" / f"{who}.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    for f in files:
        c = claims / Path(f).stem
        c.mkdir(exist_ok=True)
        (c / "host").write_text(who + "\n")
    print(f"{who}: {len(files)} songs, {sum(Path(f).stat().st_size for f in files) / 1e9:.1f} GB of audio")
print(f"left for this MacBook: {keep} now + the songs still downloading")
