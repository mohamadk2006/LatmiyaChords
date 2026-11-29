#!/bin/bash
# Overnight job: wait for a running separation (PID given as $1), separate
# anything new, then analyse every separated track.
# Usage: caffeinate -i -s src/overnight.sh [PID_OF_RUNNING_SEPARATION]
cd "$(dirname "$0")/.." || exit 1
mkdir -p outputs/logs
log() { echo "$1 $(date '+%F %T')" >> outputs/logs/overnight.log; }
log "OVERNIGHT_START waiting_on=${1:-none}"
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
log FIRST_PASS_FINISHED
for pass in 2 3; do
  src/separate.sh >> outputs/logs/separate.log 2>&1
  log "PASS_${pass}_FINISHED"
done
.venv/bin/python src/analyze_all.py --jobs 3 > outputs/logs/analyze_all.log 2>&1
log OVERNIGHT_DONE
