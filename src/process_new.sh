#!/bin/bash
# Process the new downloads in batches so the disk does not fill (25 Nov):
# separate (Demucs) -> beats -> survey -> chord labels -> dataset row -> free space -> next batch,
# then vocal features for every labelled track. Safe to stop and rerun (each step skips done tracks).
cd "$(dirname "$0")/.." || exit 1
B=${1:-40}; MAX=${2:-999}; P=${3:-2}; k=0   # P = Demucs runs at once (3 pushed 7.5 GB into swap)
while [ $k -lt $MAX ]; do
  k=$((k + 1))
  n=$(.venv/bin/python src/pending.py | tr -cd '\0' | wc -c)
  [ "$n" -eq 0 ] && break
  free_gb=$(df -g . | tail -1 | awk '{print $4}')
  [ "$free_gb" -lt 3 ] && { echo "only ${free_gb} GB free: stopping before the disk fills"; break; }
  echo "=== batch: $(( n < B ? n : B )) of $n pending, $(df -h . | tail -1 | awk '{print $4}') free, $(date +%T)"
  .venv/bin/python src/pending.py | .venv/bin/python -c "import sys; d=[x for x in sys.stdin.read().split(chr(0)) if x][:$B]; sys.stdout.write(chr(0).join(d) + chr(0))" | xargs -0 -P "$P" -n 1 src/separate_one.sh | grep -c DONE
  .venv/bin/python src/beats.py --all --jobs 5 >/dev/null 2>&1
  .venv/bin/python src/analyze_all.py --jobs 5 2>&1 | grep -vc "skip"
  .venv/bin/python src/label_chords.py --all --new-only --jobs 5 >/dev/null 2>&1
  .venv/bin/python src/build_dataset.py >/dev/null
  .venv/bin/python src/cleanup_new_stems.py
  m=$(.venv/bin/python src/pending.py | tr -cd '\0' | wc -c)
  [ "$m" -ge "$n" ] && { echo "no progress in this batch (separation failing?), stopping"; break; }
done
.venv/bin/python src/extract_features.py --jobs 5 2>&1 | tail -2
.venv/bin/python src/build_dataset.py >/dev/null
echo "PROCESS_DONE $(df -h . | tail -1 | awk '{print $4}') free"
