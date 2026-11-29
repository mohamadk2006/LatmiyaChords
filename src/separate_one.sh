#!/bin/bash
# Separate one file with Demucs (GPU first, CPU as fallback).
# 26 Nov (speed): Demucs writes WAV to the internal SSD (data/stems_wav), then the 4 stems are encoded to
# mp3 (LAME 192 kbps, same encoder and bitrate as before) in parallel with ffmpeg. Demucs' own mp3 writer
# encoded the stems one by one and took ~75% of the time (3-min clip: 40 s -> 13 s). Bonus: Demucs' mp3s
# were 1105 samples (25 ms) late; these are aligned with the audio (SNR vs the WAV 29-30 dB).
# Finished folders are moved into data/stems/htdemucs in one step, so the analysis steps running at the
# same time never see a half-written folder. A song that fails is written to data/failed.txt.
# 27 Nov (two Macs on one shared drive): a song is claimed first with mkdir in data/stems_tmp/claims
# (atomic, also over the network), so two machines never separate the same song. Each machine keeps
# its half-written folders in data/stems_tmp/<host>/ so a clean stop on one never touches the other's.
cd "$(dirname "$0")/.." || exit 1
f="$1"; name=$(basename "${f%.*}"); host=$(hostname -s)
mkdir -p data/stems_tmp/claims
mkdir "data/stems_tmp/claims/$name" 2>/dev/null || { echo "SKIP $name (claimed)"; exit 0; }
echo "$host" > "data/stems_tmp/claims/$name/host"
# finished meanwhile by the other machine (its list was made before): nothing to do
[ -s "data/stems/htdemucs/$name/other.mp3" ] && { rm -rf "data/stems_tmp/claims/$name"; echo "SKIP $name (done)"; exit 0; }
echo "SEPARATING $name $(date +%T)"
wav="data/stems_wav"; tmp="data/stems_tmp/$host"; mkdir -p "$wav" "$tmp/htdemucs" data/stems/htdemucs
ok=0
.venv/bin/demucs -n htdemucs -d mps -o "$wav" "$f" >/dev/null 2>&1 && ok=1
[ $ok = 0 ] && .venv/bin/demucs -n htdemucs -d cpu -o "$wav" "$f" >/dev/null 2>&1 && ok=1
src_dir="$wav/htdemucs/$name"; out="$tmp/htdemucs/$name"
if [ $ok = 1 ] && [ -f "$src_dir/other.wav" ]; then
  mkdir -p "$out"
  for st in vocals drums bass other; do
    .venv/bin/ffmpeg -y -loglevel error -i "$src_dir/$st.wav" -codec:a libmp3lame -b:a 192k -compression_level 2 "$out/$st.mp3" &
  done
  wait
  rm -rf "$src_dir"
fi
if [ $ok = 1 ] && [ -s "$out/other.mp3" ] && [ -s "$out/vocals.mp3" ] && [ -s "$out/bass.mp3" ] && [ -s "$out/drums.mp3" ]; then
  rm -rf "data/stems/htdemucs/$name"
  mv "$out" "data/stems/htdemucs/$name"
  echo "DONE $name $(date +%T)"
else
  rm -rf "$out" "$src_dir"
  echo "$name" >> data/failed.txt
  echo "FAILED $name"
fi
rm -rf "data/stems_tmp/claims/$name"     # done or failed: the stems folder / failed.txt now say so
