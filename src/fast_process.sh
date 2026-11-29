#!/bin/bash
# Fast processing of the big download (26 Nov). Audio and stems live on the external drive
# (data/raw, data/stems, data/stems_tmp are links to /Volumes/عاشوراء/LatmiyaChords).
#   - Demucs separates batches of B songs, P at a time (GPU).
#   - While the next batch separates, the previous batch is finished in the background:
#     beats -> survey -> chord labels -> vocal features -> bars -> dataset.csv.
#   - Nothing is deleted. It keeps waiting for new downloads while yt-dlp is running, and stops
#     after IDLE minutes with nothing to do, or when either disk gets low.
# Usage: src/fast_process.sh [B=30] [P=2] [IDLE=15]    (safe to stop and rerun)
cd "$(dirname "$0")/.." || exit 1
B=${1:-30}; P=${2:-2}; IDLE=${3:-15}
EXT="${EXT:-/Volumes/عاشوراء/LatmiyaChords}"   # 27 Nov: on the Studio/Mini kits EXT is their own data folder
J=${JOBS:-4}                                     # analysis processes (27 Nov: more on the Studio/Mini)
post() {
  .venv/bin/python src/beats.py --all --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/analyze_all.py --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/label_chords.py --all --new-only --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/extract_features.py --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/make_bars.py --new-only 2>&1 | tail -1
  .venv/bin/python src/build_dataset.py >/dev/null
  echo "  post done $(date +%T): $(ls data/features | wc -l | tr -d ' ') songs with features"
}
idle=0; postpid=""
while true; do
  [ -d "$EXT" ] || { echo "external drive not mounted: stopping"; break; }
  int_gb=$(df -g . | tail -1 | awk '{print $4}'); ext_gb=$(df -g "$EXT" | tail -1 | awk '{print $4}')
  [ "$int_gb" -lt 3 ] && { echo "internal disk: only ${int_gb} GB free, stopping"; break; }
  [ "$ext_gb" -lt 30 ] && { echo "external drive: only ${ext_gb} GB free, stopping"; break; }
  n=$(.venv/bin/python src/pending.py | tr -cd '\0' | wc -c | tr -d ' ')
  if [ "$n" -eq 0 ]; then
    if pgrep -f "yt-dlp" >/dev/null; then idle=0; else idle=$((idle + 1)); fi
    [ "$idle" -ge "$IDLE" ] && break
    sleep 60; continue
  fi
  idle=0
  echo "=== $(date +%T): separating $(( n < B ? n : B )) of $n pending | free: internal ${int_gb} GB, external ${ext_gb} GB"
  .venv/bin/python src/pending.py | .venv/bin/python -c "import sys; d=[x for x in sys.stdin.read().split(chr(0)) if x][:$B]; sys.stdout.write(chr(0).join(d) + chr(0))" \
    | xargs -0 -P "$P" -n 1 src/separate_one.sh | grep -E "^FAILED"
  # 27 Nov: never let separation wait for analysis; start a new analysis round only when the last one ended
  if [ -z "$postpid" ] || ! kill -0 "$postpid" 2>/dev/null; then post & postpid=$!; fi
done
[ -n "$postpid" ] && wait "$postpid"
post
echo "FAST_DONE $(date +%T): $(ls data/features | wc -l | tr -d ' ') songs with features"
