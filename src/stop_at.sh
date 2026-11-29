#!/bin/bash
# Clean stop of the overnight run at a set time (26 Nov: the user leaves at 9:00).
# At HH:MM: stop downloads and separations, finish the analysis of every song already separated,
# remove half-finished files (partial downloads, unfinished stem folders), write a summary.
# Everything resumes later with: src/overnight_big.sh  (downloaded.txt and the skip logic remember what is done)
# Usage: src/stop_at.sh 08:40   (or: src/stop_at.sh now; on the worker Mac: src/stop_at.sh now worker)
cd "$(dirname "$0")/.." || exit 1
at="${1:-08:40}"
[ "$at" = now ] || until [ "$(date +%H:%M)" = "$at" ]; do sleep 20; done
echo "stopping at $(date +%T)"
pkill -f "src/overnight_big.sh"; pkill -f "src/download_parts.sh"; pkill -f "src/download_new.sh"; pkill -f "yt-dlp"
pkill -f "src/fast_process.sh"; pkill -f "src/worker.sh"; pkill -f "xargs -0 -P"; pkill -f "src/separate_one.sh"; pkill -f "demucs -n htdemucs"
sleep 5
pkill -f "src/beats.py|src/analyze_all.py|src/label_chords.py|src/extract_features.py|src/make_bars.py"
sleep 3
h=$(hostname -s)                                  # unfinished separations of THIS machine only
rm -rf data/stems_tmp/htdemucs/* "data/stems_tmp/$h" data/stems_wav/htdemucs/*
for c in data/stems_tmp/claims/*/host; do [ -f "$c" ] && [ "$(cat "$c")" = "$h" ] && rm -rf "$(dirname "$c")"; done
find data/raw/ -maxdepth 1 \( -name "*.part" -o -name "*.webm" -o -name "*.ytdl" -o -name "*.m4a" -o -name "._*" \) -delete
# worker machine (src/worker.sh, the drive is shared from the other Mac): no analysis here
if [ "$2" = worker ]; then echo "STOP_DONE (worker) $(date +%T)"; exit 0; fi
echo "finishing analysis of separated songs $(date +%T)"
.venv/bin/python src/beats.py --all --jobs 8 >/dev/null 2>&1
.venv/bin/python src/analyze_all.py --jobs 8 >/dev/null 2>&1
.venv/bin/python src/label_chords.py --all --new-only --jobs 8 >/dev/null 2>&1
.venv/bin/python src/extract_features.py --jobs 8 >/dev/null 2>&1
.venv/bin/python src/make_bars.py --new-only 2>&1 | tail -1
.venv/bin/python src/build_dataset.py >/dev/null
n_raw=$(ls data/raw | grep -c "\.mp3$"); n_st=$(ls data/stems/htdemucs | wc -l | tr -d ' '); n_f=$(ls data/features | wc -l | tr -d ' ')
cat > outputs/logs/morning_summary.txt <<S
Stopped at $at, finished $(date +%T).
mp3 files on the drive: $n_raw (400 before tonight)
separated songs: $n_st (333 before tonight)
songs with features (training-ready): $n_f (332 before tonight)
failed separations: $(cat data/failed.txt 2>/dev/null | wc -l | tr -d ' ')
download errors in the last part: $(grep -c ERROR outputs/logs/download_new.log 2>/dev/null)
last download part: $(grep "=== part" outputs/logs/download_parts.log | tail -1)
free: internal $(df -h . | tail -1 | awk '{print $4}'), external $(df -h /Volumes/عاشوراء | tail -1 | awk '{print $4}')
Safe to unplug the drive. Resume: src/overnight_big.sh (start processing) — downloads continue from where they stopped.
S
cat outputs/logs/morning_summary.txt
echo "STOP_DONE $(date +%T)"
