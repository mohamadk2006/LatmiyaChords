#!/bin/bash
# Separation only (28 Nov). Runs in the background and writes to outputs/logs/sep.log, so Terminal never freezes;
# this window only shows a progress count every minute. Safe to close and start again: done songs are skipped.
cd "$(dirname "$0")" || exit 1
source data/machine.conf
total=$(ls data/raw | grep -c '\.mp3$')
rm -rf data/stems_tmp/claims data/stems_tmp/"$(hostname -s)"
: > outputs/logs/sep.log
nohup bash -c '.venv/bin/python src/pending.py | caffeinate -is xargs -0 -P "$1" -n 1 src/separate_one.sh >> outputs/logs/sep.log 2>&1; echo SEP_DONE >> outputs/logs/sep.log' _ "$P" >/dev/null 2>&1 &
echo "separating $total songs, $P at a time. Leave this window open (or close it: the work continues)."
while ! grep -q SEP_DONE outputs/logs/sep.log 2>/dev/null; do
  echo "$(date +%H:%M)  separated: $(ls data/stems/htdemucs | wc -l | tr -d ' ') of $total   free: $(df -h . | tail -1 | awk '{print $4}')"
  sleep 60
done
echo "FINISHED $(date +%H:%M): $(ls data/stems/htdemucs | wc -l | tr -d ' ') of $total separated. Next: COPY_BACK.command"
