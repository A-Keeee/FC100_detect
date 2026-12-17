#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base=${FC100_JETSON_ROOT:-/usr/local/opt/uav-ard-mav}
sdk="$base/sdk/usr"
opencv="${FC100_OPENCV_PREFIX:-$base/opencv-cuda}"
build="$root/.build/jetson"
module="$build/_jetson_obb$(/usr/bin/python3-config --extension-suffix)"
if [[ -s "$module" && "$module" -nt "$root/jetson_obb.cpp" && "$module" -nt "${BASH_SOURCE[0]}" ]]; then
    exit 0
fi

mkdir -p "$build"
tmp=$(mktemp "$build/.module.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
echo "编译 Jetson TensorRT / OpenCV CUDA 扩展…" >&2
g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden -Wno-deprecated-declarations \
    -I/usr/include/python3.10 -I"$sdk/include/aarch64-linux-gnu" \
    -I"$sdk/local/cuda-12.6/targets/aarch64-linux/include" -I/usr/local/cuda/include \
    -I"$opencv/include/opencv4" "$root/jetson_obb.cpp" \
    -L"$opencv/lib" -Wl,-rpath,"$opencv/lib" -lopencv_cudawarping -lopencv_cudaarithm -lopencv_core \
    -L/usr/local/cuda/lib64 -lcudart -l:libnvinfer.so.10 -o "$tmp"
mv -f "$tmp" "$module"
