#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

ffmpeg -hide_banner -n \
    -ss 00:07:30 -i "$script_dir/test_video.mp4" -t 30 \
    -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p \
    -c:a aac -movflags +faststart \
    "$script_dir/test_video_0730-0800.mp4"
