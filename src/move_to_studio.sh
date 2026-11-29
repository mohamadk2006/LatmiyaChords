#!/bin/bash
# Move the work to the Mac Studio (27 Nov). On the MacBook: stop cleanly, then copy the project
# (code, features, labels, models; not .venv, which is rebuilt) onto the external drive.
# Audio and stems are already on the drive. The MacBook copy stays as it is (nothing is deleted).
# Usage: src/move_to_studio.sh
cd "$(dirname "$0")/.." || exit 1
EXT="/Volumes/عاشوراء/LatmiyaChords"
src/stop_at.sh now || exit 1
rsync -rlt --delete --exclude ".venv" --exclude "data/stems_wav" --exclude "._*" ./ "$EXT/project/" || { echo "COPY FAILED"; exit 1; }
a=$(ls data/features | wc -l); b=$(ls "$EXT/project/data/features" | wc -l)
[ "$a" -eq "$b" ] && echo "MOVE_READY: project copied ($b songs with features). Eject the drive, plug it into the Mac Studio." || echo "COPY CHECK FAILED ($a vs $b)"
