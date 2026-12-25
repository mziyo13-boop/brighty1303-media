#!/bin/bash
# Render the whole film.   render.sh [work folder] [shots...]      needs g++, ffmpeg, python3 (numpy, scikit-image)
# Finished shots are kept, so running it again continues where it stopped.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=${1:-out}; mkdir -p "$work"; shift || true
W=${W:-1280}; H=${H:-720}; len=(9 8 7 8 9 9 10); shots=(${@:-0 1 2 3 4 5 6})
g++ -O3 -march=native -ffast-math -fopenmp -o "$work/ocean" "$here/ocean.cpp"
cd "$work"
[ -s boat.bin ] || python3 "$here/boat.py" boat.bin
[ -s sky.bin ] || ./ocean sky sky.bin
for s in "${shots[@]}"; do
  [ -s shot$s.mp4 ] && continue
  LOG=1 ./ocean shot $s 0 $((len[s] * 24 - 1)) $W $H 4 sky.bin boat.bin 2> shot$s.log |
    ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s ${W}x$H -r 24 -i - -c:v libx264 -preset medium -crf 10 -pix_fmt yuv444p part.mp4
  mv part.mp4 shot$s.mp4; echo "shot $s done $(date +%T)"
done
for s in 0 1 2 3 4 5 6; do [ -s shot$s.mp4 ] || exit 0; done
for s in 0 1 2 3 4 5 6; do echo "file shot$s.mp4"; done > list.txt
cat shot[0-6].log | awk '/drops/{print $2}' > bow.txt
python3 "$here/sound.py" bow.txt sound.wav
ffmpeg -y -loglevel error -f concat -i list.txt -i sound.wav \
  -vf "scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -c:v libx264 -preset slow -crf 23 -maxrate 14M -bufsize 28M -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -af "loudnorm=I=-16:TP=-1.5" -c:a aac -b:a 192k -ar 48000 -shortest -movflags +faststart film.mp4
echo "$work/film.mp4"
