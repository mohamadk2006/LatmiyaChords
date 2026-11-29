#!/bin/bash
# Same as pipeline.sh but separates several tracks at once.  Usage: src/pipeline_fast.sh [workers=3]
cd "$(dirname "$0")/.." || exit 1
W=${1:-3}
.venv/bin/python src/pending.py | xargs -0 -P "$W" -n 1 src/separate_one.sh
.venv/bin/python src/beats.py --all --jobs 5 2>/dev/null | grep -c . > /dev/null
.venv/bin/python src/analyze_all.py --jobs 5 2>&1 | grep -v "^skip"
.venv/bin/python src/label_chords.py --all --new-only --jobs 5 2>/dev/null | grep -v "skip$" | cut -c1-60
.venv/bin/python src/build_dataset.py > /dev/null
echo PIPELINE_DONE
