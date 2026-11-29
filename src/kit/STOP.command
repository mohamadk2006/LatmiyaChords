#!/bin/bash
# Double-click to stop cleanly: stops separation, finishes the analysis of separated songs. START resumes.
cd "$(dirname "$0")" || exit 1
src/stop_at.sh now
read -r -p "Stopped. Press Return to close"
