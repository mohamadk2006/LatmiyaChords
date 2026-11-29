#!/bin/bash
# Second machine on the shared drive (27 Nov): separate only. The machine with the drive plugged in
# runs src/overnight_big.sh (downloads + separation + analysis); this one only adds GPU separations.
# Its stems land in the shared data/stems, and the main machine analyses them in its next round.
# Needs the shared drive mounted at /Volumes/عاشوراء (Finder > Network > the other Mac > عاشوراء).
# Usage: src/worker.sh [P=2] [B=10]      stop with: src/stop_at.sh now worker
cd "$(dirname "$0")/.." || exit 1
P=${1:-2}; B=${2:-10}
EXT="/Volumes/عاشوراء/LatmiyaChords"
[ -d "$EXT/raw" ] || { echo "shared drive not mounted at /Volumes/عاشوراء"; exit 1; }
idle=0
while [ -d "$EXT/raw" ]; do
  n=$(.venv/bin/python src/pending.py | tr -cd '\0' | wc -c | tr -d ' ')
  if [ "$n" -eq 0 ]; then idle=$((idle + 1)); [ $idle -ge 30 ] && break; sleep 60; continue; fi
  idle=0
  echo "=== $(date +%T): $n pending, taking $(( n < B ? n : B ))"
  .venv/bin/python src/pending.py | .venv/bin/python -c "import sys; d=[x for x in sys.stdin.read().split(chr(0)) if x][:$B]; sys.stdout.write(chr(0).join(d) + chr(0))" \
    | xargs -0 -P "$P" -n 1 src/separate_one.sh | grep -cE "^DONE" | sed 's/^/  separated: /'
done
echo "WORKER_DONE $(date +%T)"
