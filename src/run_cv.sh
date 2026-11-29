#!/bin/bash
# Cross-validation by reciter (29 Nov): train gcev3's recipe (gce, 3 seeds) on each fold of data/cv/.
# Seeds of one fold run in parallel; folds one after another. Resumable: finished fold/seed models are skipped.
# Usage: src/run_cv.sh [tag prefix=cv723] [folds="0 1 2 3 4"]
cd "$(dirname "$0")/.."
P=${1:-cv723}; FOLDS=${2:-"0 1 2 3 4"}
for k in $FOLDS; do
  for s in 0 1 2; do
    [ -f "models/exp/night_${P}_f${k}_s${s}.pt" ] && continue
    SPLIT="cv/fold${k}.json" .venv/bin/python src/night.py gce --seeds "$s" --threads 3 --tag "${P}_f${k}" \
      > "outputs/logs/${P}_f${k}_s${s}.log" 2>&1 &
  done
  wait
  echo "$(date '+%H:%M') fold $k done"; cat outputs/logs/${P}_f${k}_s*.log | grep seed
done
echo CV_DONE
