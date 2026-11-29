#!/bin/bash
# Full pipeline for whatever is new in data/raw/: separate -> beats -> analysis -> chord labels -> dataset.csv
cd "$(dirname "$0")/.." || exit 1
src/separate.sh 2>&1
.venv/bin/python src/beats.py --all 2>/dev/null | grep -c . > /dev/null
.venv/bin/python src/analyze_all.py --jobs 3 2>&1 | grep -v "^skip"
.venv/bin/python src/label_chords.py --all --new-only 2>/dev/null | grep -v "skip$"
.venv/bin/python src/build_dataset.py > /dev/null
echo PIPELINE_DONE
