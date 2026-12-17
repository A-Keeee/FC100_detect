#!/usr/bin/env bash
# Match the Ubuntu cv2 module used by the reference window detector.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build="$root/.build/jetson"
module="$build/_jetson_layout$(/usr/bin/python3-config --extension-suffix)"
if [[ -s "$module" && "$module" -nt "$root/jetson_layout.cpp" && "$module" -nt "${BASH_SOURCE[0]}" ]]; then
    exit 0
fi
mkdir -p "$build"
tmp=$(mktemp -d "$build/.layout.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
version=$(dpkg-query -W -f='${Version}' libopencv-core4.5d)
headers="$build/opencv-$version"
if [[ ! -d "$headers" ]]; then
    echo "准备匹配系统 cv2 的 OpenCV $version 头文件…" >&2
    for package in libopencv-core-dev libopencv-imgproc-dev; do
        info=$(apt-cache show "$package=$version")
        file=$(awk '/^Filename:/ {print $2;exit}' <<<"$info")
        sha=$(awk '/^SHA256:/ {print $2;exit}' <<<"$info")
        curl --fail --silent --show-error --location --retry 2 \
            "https://mirrors.ustc.edu.cn/ubuntu-ports/$file" -o "$tmp/pkg.deb"
        echo "$sha  $tmp/pkg.deb" | sha256sum --check --status
        dpkg-deb -x "$tmp/pkg.deb" "$tmp/headers"
    done
    mv -T "$tmp/headers/usr/include/opencv4" "$headers" || test -d "$headers"
fi
echo "编译 Jetson 窗口检测扩展…" >&2
g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden -fopenmp -ffp-contract=off \
    -I/usr/include/python3.10 -I"$headers" "$root/jetson_layout.cpp" \
    -l:libopencv_imgproc.so.4.5d -l:libopencv_core.so.4.5d -o "$tmp/extension"
mv -f "$tmp/extension" "$module"
