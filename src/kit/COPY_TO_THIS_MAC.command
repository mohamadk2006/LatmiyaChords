#!/bin/bash
# Mac Studio: double-click to copy the kit (Python + this share) from the SSD to this Mac's own disk
# (~/LatmiyaKit), then start there. About 30 GB, a few minutes over USB.
cd "$(dirname "$0")/.." || exit 1
D="$HOME/LatmiyaKit"; m="$(basename "$(dirname "$0")")"
free=$(df -g "$HOME" | tail -1 | awk '{print $4}'); echo "free on this Mac: ${free} GB (needs about 160 GB)"
[ "$free" -lt 160 ] && { echo "NOT ENOUGH SPACE"; read -r; exit 1; }
mkdir -p "$D"
rsync -rt --exclude "._*" python torch_home "$m" "$D/" || { echo "COPY FAILED"; read -r; exit 1; }
chmod -R u+x "$D/python/bin" "$D/python/lib/python3.14/site-packages/imageio_ffmpeg/binaries" "$D/$m/.venv/bin" "$D/$m/src" "$D/$m"/*.command
echo "copied. Starting from $D/$m"
exec "$D/$m/START.command"
