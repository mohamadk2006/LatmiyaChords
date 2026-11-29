#!/bin/bash
# Set the project up on another Apple-silicon Mac (27 Nov: moving the processing to the Mac Studio).
# Before running: install Python 3.14 from python.org (same as the MacBook), copy the project folder over
# (or just the worker kit from the drive, LatmiyaChords/worker_kit, if this Mac only separates).
# Creates .venv from requirements.txt, links ffmpeg, checks the GPU and the external drive.
# Usage: src/setup_new_mac.sh
cd "$(dirname "$0")/.." || exit 1
PY=/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14
[ -x "$PY" ] || { echo "Python 3.14 not found: install it from https://www.python.org/downloads/ first"; exit 1; }
rm -rf .venv
"$PY" -m venv .venv || exit 1
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt || { echo "pip install failed"; exit 1; }
ff=$(ls .venv/lib/python3.14/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64* | head -1)
ln -sf "$PWD/$ff" .venv/bin/ffmpeg
mkdir -p data/stems_wav outputs/logs
EXT="/Volumes/عاشوراء/LatmiyaChords"         # audio and stems live on the drive (plugged in or shared)
for d in raw stems stems_tmp; do [ -e "data/$d" ] || ln -s "$EXT/$d" "data/$d"; done
.venv/bin/python -c "import torch, demucs; print('torch', torch.__version__, '| GPU (MPS):', torch.backends.mps.is_available())"
.venv/bin/ffmpeg -version | head -1
if [ -d "/Volumes/عاشوراء/LatmiyaChords" ]; then
  echo "drive OK: $(ls /Volumes/عاشوراء/LatmiyaChords/raw | grep -c '\.mp3$') songs, $(ls /Volumes/عاشوراء/LatmiyaChords/stems/htdemucs | wc -l | tr -d ' ') separated"
else
  echo "external drive عاشوراء not connected"
fi
echo "SETUP_DONE. Next: src/bench_sep.sh 4 8   (time 8 songs, 4 at a time); then: caffeinate -is src/worker.sh 4"
