#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

ffmpeg -hide_banner -n \
    -ss 00:03:00 -i "$script_dir/12-17.mp4" -t 60 \
    -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p \
    -c:a aac -movflags +faststart \
    "$script_dir/12-17_0300-0400.mp4"
