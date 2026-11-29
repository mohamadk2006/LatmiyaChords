#!/bin/bash
# Download parts of data/links_more one after another (26 Nov), into data/raw (on the external drive).
# data/downloaded.txt remembers what is done, so it can be stopped and run again.
# Usage: src/download_parts.sh [first=1] [last=29]
cd "$(dirname "$0")/.." || exit 1
first=${1:-1}; last=${2:-29}
for i in $(seq -f "%02g" "$first" "$last"); do
  f="data/links_more/part$i.txt"; [ -f "$f" ] || continue
  echo "=== part $i ($(date +%T))"
  LIST="$f" src/download_new.sh | tail -1
done
echo "ALL_PARTS_DONE"
