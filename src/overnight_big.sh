#!/bin/bash
# Overnight run (26 Nov, asked by the user): download all parts AND process them at the same time.
# 1. starts src/download_parts.sh 1 29 (one part after another) right away
# 2. waits for the stems copy to the external drive to finish, checks it, points data/stems there
# 3. runs src/fast_process.sh, which separates and analyses songs as they arrive
# Parallel separations: P=4 src/overnight_big.sh (default 2, the MacBook). Wrapped in caffeinate so the Mac does not sleep. Logs: outputs/logs/download_parts.log, fast_process.log
cd "$(dirname "$0")/.." || exit 1
EXT="/Volumes/عاشوراء/LatmiyaChords"
src/download_parts.sh 1 29 > outputs/logs/download_parts.log 2>&1 &
dl=$!
echo "downloads started $(date +%T)"
while pgrep -f "rsync -rt data/stems" >/dev/null; do sleep 30; done
a=$(ls data/stems/htdemucs | wc -l); b=$(ls "$EXT/stems/htdemucs" | wc -l)
echo "stems copy finished $(date +%T): $a internal, $b external"
if [ ! -L data/stems ]; then
  if [ "$a" -ne "$b" ]; then
    rsync -rt data/stems "$EXT/"                       # copy was interrupted: finish it
    b=$(ls "$EXT/stems/htdemucs" | wc -l)
  fi
  [ "$a" -eq "$b" ] || { echo "stems copy incomplete ($a vs $b): not switching, processing not started"; wait $dl; exit 1; }
  mv data/stems data/stems_internal && ln -s "$EXT/stems" data/stems
fi
mkdir -p "$EXT/stems_tmp"; [ -e data/stems_tmp ] || ln -s "$EXT/stems_tmp" data/stems_tmp
echo "processing started $(date +%T)"
src/fast_process.sh 30 "${P:-2}" 30 > outputs/logs/fast_process.log 2>&1
echo "processing ended $(date +%T): $(tail -1 outputs/logs/fast_process.log)"
wait $dl
echo "OVERNIGHT_DONE $(date +%T)"
