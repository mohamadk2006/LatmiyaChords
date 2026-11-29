#!/bin/bash
# Download the candidate latmiyat in data/links_new.txt (25 Nov: 206 links, 23 new reciters).
# Same settings as the earlier downloads: mp3, into data/raw/, titles as file names, and
# data/downloaded.txt remembers what is done, so the script can be stopped and run again.
# Usage: src/download_new.sh            # download only
#        src/download_new.sh --process  # then separate (Demucs), beats, survey, chord labels
#        LIST=data/links_more/part01.txt src/download_new.sh   # 26 Nov: one part of the big link list
cd "$(dirname "$0")/.." || exit 1
mkdir -p outputs/logs
LIST="${LIST:-data/links_new.txt}"
before=$(ls data/raw | wc -l)
.venv/bin/yt-dlp -x --audio-format mp3 --audio-quality 5 --ffmpeg-location .venv/bin \
  --download-archive data/downloaded.txt -P data/raw -o "%(title)s.%(ext)s" --no-playlist \
  --ignore-errors --sleep-interval 2 --max-sleep-interval 6 \
  -a "$LIST" 2>&1 | tee outputs/logs/download_new.log | grep -E "Destination: .*mp3|ERROR" 
after=$(ls data/raw | wc -l)
echo "DOWNLOAD_DONE: $((after - before)) new files in data/raw ($(grep -c ERROR outputs/logs/download_new.log) errors, see outputs/logs/download_new.log)"
if [ "$1" = "--process" ]; then
  src/pipeline_fast.sh 3
fi
