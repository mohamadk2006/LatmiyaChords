#!/bin/bash
# Install the LatmiyaChords (Maqam2Chords) VST3 plugin for Cubase on this Mac, without building it.
#
# The plugin records the vocal in Cubase, then runs the model through this repository's Python helper
# (src/plugin_helper.py with .venv), so it needs this folder to stay where it is.
#   1. creates .venv and installs requirements.txt (skipped if .venv already works; about 5 minutes the first time)
#   2. copies the ready-made plugin (plugin/dist, Apple silicon + Intel, macOS 12 or newer) to
#      ~/Library/Audio/Plug-Ins/VST3/ and removes the "downloaded from the internet" quarantine flag
#      (the plugin is signed ad hoc, not by an Apple developer account)
#   3. tells the plugin where this repository is (~/Library/Application Support/LatmiyaChords/project_dir.txt)
#   4. checks the model on the example vocal (expected: 10/16 bars exact, 16/16 among the 3 shown)
# Usage, from the repository folder:   bash plugin/install_mac.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== 1/4 Python environment"
if .venv/bin/python -c "import torch, librosa, numba" 2>/dev/null; then
    echo "   .venv already works"
else
    PY=""
    for v in python3.14 python3.13 python3.12; do command -v $v >/dev/null && { PY=$v; break; }; done
    [ -z "$PY" ] && { echo "Need Python 3.12 or newer (https://www.python.org/downloads/)"; exit 1; }
    $PY -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r requirements.txt
fi

echo "== 2/4 Plugin"
DEST="$HOME/Library/Audio/Plug-Ins/VST3"
mkdir -p "$DEST"
rm -rf "$DEST/LatmiyaChords.vst3"
ditto -x -k plugin/dist/LatmiyaChords-macOS-universal.vst3.zip "$DEST"
xattr -dr com.apple.quarantine "$DEST/LatmiyaChords.vst3" 2>/dev/null || true
echo "   installed $DEST/LatmiyaChords.vst3"

echo "== 3/4 Link the plugin to this folder"
CFG="$HOME/Library/Application Support/LatmiyaChords"
mkdir -p "$CFG"
printf '%s\n' "$ROOT" > "$CFG/project_dir.txt"
echo "   $CFG/project_dir.txt -> $ROOT"

echo "== 4/4 Model check on the example vocal (the plugin's own analysis code)"
OUT="$(mktemp -t latmiya_check).json"
.venv/bin/python src/demo.py demo/example_vocal.wav --bpm 90 --out "$OUT" > /dev/null
.venv/bin/python - "$OUT" <<'PY'
import json, sys
got = json.load(open(sys.argv[1]))["bars"]
true = json.load(open("demo/example_chords.json"))["chords"]
exact = sum(b["chord"] == t for b, t in zip(got, true))
shown = sum(t in [b["chord"]] + b["alternatives"] for b, t in zip(got, true))
print(f"   example vocal: {exact}/{len(true)} bars exact, {shown}/{len(true)} among the 3 shown (expected 10/16 and 16/16)")
sys.exit(0 if (exact, shown) == (10, 16) else 1)
PY

cat <<'EOF'

Done. In Cubase: Studio > VST Plug-in Manager > rescan, then insert LatmiyaChords (folder EECE490) on the
vocal track and follow "Test the plugin in Cubase" in README.md.
EOF
