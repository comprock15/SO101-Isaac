#!/usr/bin/env bash
set -euo pipefail

episode_dir="${1:-/mnt/hdd_01/new_data/khoruzhaia_vi/lerobot-workspace/logs/smolvla_89ep_010000/episode_0000}"
front="$episode_dir/front.mp4"
wrist="$episode_dir/left_wrist.mp4"
output="${2:-$episode_dir/combined.mp4}"

for input in "$front" "$wrist"; do
  if [[ ! -r "$input" ]]; then
    echo "Cannot read input video: $input" >&2
    exit 1
  fi
done

if [[ -e "$output" ]]; then
  echo "Output already exists; choose another path: $output" >&2
  exit 1
fi

ffmpeg -hide_banner -loglevel warning \
  -i "$front" \
  -i "$wrist" \
  -filter_complex \
    '[0:v]scale=-2:720:force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v0];[1:v]scale=-2:720:force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v1];[v0][v1]hstack=inputs=2[v]' \
  -map '[v]' -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p \
  -movflags +faststart -n "$output"

echo "Created: $output"
