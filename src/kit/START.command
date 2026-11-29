#!/bin/bash
# Double-click to start (27 Nov, 3-machine plan). Separates and analyses this machine's share of songs
# (data/raw) with the same scripts as the MacBook. Safe to close and start again: finished songs are skipped.
# Settings: data/machine.conf (P = separations at a time, JOBS = analysis processes).
cd "$(dirname "$0")" || exit 1
source data/machine.conf
echo "LatmiyaChords kit: $NAME | $(ls data/raw | grep -c '\.mp3$') songs in the share, $(ls data/stems/htdemucs | wc -l | tr -d ' ') separated so far"
[ -x ../python/bin/python3.14 ] || { echo "the python folder must sit next to this folder"; read -r; exit 1; }
.venv/bin/python -c "import torch; assert torch.backends.mps.is_available(), 'no GPU'; print('GPU ok')" || { read -r; exit 1; }
left=$(( $(ls data/raw | grep -c '\.mp3$') - $(ls data/stems/htdemucs | wc -l) ))
need=$(( left * 60 / 1000 + 35 )); free=$(df -g . | tail -1 | awk '{print $4}')
echo "free here: ${free} GB, needed: about ${need} GB"
[ "$free" -lt "$need" ] && { echo "NOT ENOUGH SPACE: free some space or move this folder to a bigger disk"; read -r; exit 1; }
echo "started $(date +%T). Leave this window open. Progress: outputs/logs/fast_process.log"
EXT="$PWD/data" JOBS="$JOBS" caffeinate -is src/fast_process.sh 30 "$P" 5 2>&1 | tee -a outputs/logs/fast_process.log
echo "FINISHED $(date +%T): $(ls data/features | wc -l | tr -d ' ') songs with features" | tee outputs/logs/finished.txt
read -r -p "Press Return to close"
