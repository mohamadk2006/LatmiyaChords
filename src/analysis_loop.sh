#!/bin/bash
# Analysis only, at full power (28 Nov): the remaining separation runs on the Mac Studio; this MacBook only
# analyses the separated songs on the drive: beats -> chord labels -> features -> bars -> survey -> dataset
# (labels and features first: they do not need the survey, so training-ready songs appear sooner).
# Repeats; when a round finds nothing new it waits 10 minutes (stems merged from the Studio get picked up).
# Usage: JOBS=10 src/analysis_loop.sh        stop: pkill -f analysis_loop.sh (finished songs are kept)
cd "$(dirname "$0")/.." || exit 1
J=${JOBS:-10}
while true; do
  [ -d "/Volumes/عاشوراء/LatmiyaChords" ] || { echo "drive not mounted: stopping"; break; }
  a=$(ls outputs/analysis | wc -l); f=$(ls data/features | wc -l)
  echo "=== $(date +%T): round starts | surveyed $a, with features $f, separated $(ls data/stems/htdemucs | wc -l)"
  .venv/bin/python src/beats.py --all --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/label_chords.py --all --new-only --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/extract_features.py --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/make_bars.py --new-only 2>&1 | tail -1
  .venv/bin/python src/analyze_all.py --jobs "$J" >/dev/null 2>&1
  .venv/bin/python src/build_dataset.py >/dev/null 2>&1 || echo "  build_dataset failed"
  a2=$(ls outputs/analysis | wc -l); f2=$(ls data/features | wc -l)
  echo "  round done $(date +%T): surveyed $a2 (+$((a2 - a))), with features $f2 (+$((f2 - f)))"
  [ "$a2" -eq "$a" ] && [ "$f2" -eq "$f" ] && sleep 600
done
