#!/bin/bash
# Mac Studio (28 Nov): copy the kit (Python + this share) from the SSD to ~/LatmiyaKit2, then start separating there.
cd "$(dirname "$0")/.." || exit 1
D="$HOME/LatmiyaKit2"; m="$(basename "$(dirname "$0")")"
free=$(df -g "$HOME" | tail -1 | awk '{print $4}'); echo "free on this Mac: ${free} GB (needs about 80 GB)"
[ "$free" -lt 80 ] && { echo "NOT ENOUGH SPACE"; read -r; exit 1; }
# -t keeps file times: freshly copied songs looked "still downloading" and were skipped (28 Nov)
mkdir -p "$D"; echo "copying (a few minutes, no progress shown)..."
rsync -rt --exclude "._*" python torch_home "$m" "$D/" || { echo "COPY FAILED"; read -r; exit 1; }
find "$D/python" -name "*.nb[ic]" -delete
chmod -R u+x "$D/python/bin" "$D/python/lib/python3.14/site-packages/imageio_ffmpeg/binaries" "$D/$m/.venv/bin" "$D/$m/src" "$D/$m"/*.command
echo "copied. You can unplug the SSD now. Starting from $D/$m"
exec "$D/$m/SEPARATE.command"
