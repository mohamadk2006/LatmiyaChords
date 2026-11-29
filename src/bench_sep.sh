#!/bin/bash
# Time Demucs separation on this machine: N pending songs, P at a time. The songs are really
# separated (kept in data/stems), so nothing is wasted. Try P = 2, 4, 6 and keep the fastest s/song.
# Usage: src/bench_sep.sh P N      e.g. src/bench_sep.sh 4 8
cd "$(dirname "$0")/.." || exit 1
P=${1:-4}; N=${2:-8}
t0=$(date +%s)
.venv/bin/python src/pending.py | .venv/bin/python -c "import sys; d=[x for x in sys.stdin.read().split(chr(0)) if x][:$N]; sys.stdout.write(chr(0).join(d) + chr(0))" \
  | xargs -0 -P "$P" -n 1 src/separate_one.sh | grep -cE "^DONE" > /tmp/bench_n
n=$(cat /tmp/bench_n); dt=$(( $(date +%s) - t0 ))
echo "P=$P: $n songs in ${dt}s -> $(( n > 0 ? dt / n : 0 )) s/song (MacBook M5: about 32 s/song with P=2)"
