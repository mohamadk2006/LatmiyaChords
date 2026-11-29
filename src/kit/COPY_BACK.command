#!/bin/bash
# After separating (28 Nov): plug in the SSD, double-click this (in ~/LatmiyaKit2/<folder>) to copy the stems to it.
cd "$(dirname "$0")" || exit 1
m="$(basename "$PWD")"; T="/Volumes/NK SSD Pro/LatmiyaKit/$m/data/"
[ -d "$T" ] || { echo "SSD not found: plug in NK SSD Pro"; read -r; exit 1; }
echo "copying $(ls data/stems/htdemucs | wc -l | tr -d ' ') songs of stems to the SSD (about 15 min, no progress shown)..."
rsync -r --exclude "._*" data/stems "$T" && echo "COPY_OK: eject the SSD and bring it to the MacBook" || echo "COPY FAILED"
read -r -p "Press Return to close"
