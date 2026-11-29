#!/bin/bash
# Separate every new file in data/raw/, one at a time. (src/pipeline_fast.sh does several at once.)
# Skips files that already have stems and tracks listed in data/no_chords.txt.
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python src/pending.py | xargs -0 -n 1 src/separate_one.sh
echo ALL_SEPARATED
