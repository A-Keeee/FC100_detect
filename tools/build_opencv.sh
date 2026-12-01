#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.build"
prefix="${FC100_OPENCV_PREFIX:-$work/opencv-install}"
python_bin=$(python -c 'import sys; print(sys.executable)')
arch="${FC100_CUDA_ARCH:-$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0))')}"
cuda_home="${FC100_CUDA_HOME:-/usr/local/cuda}"
jobs="${FC100_BUILD_JOBS:-4}"
tag=4.13.0

mkdir -p "$work"
for repo in opencv opencv_contrib; do
    if [[ ! -d "$work/$repo/.git" ]]; then
        git clone --depth 1 --branch "$tag" "https://github.com/opencv/$repo.git" "$work/$repo"
    fi
    if [[ $(git -C "$work/$repo" describe --tags --exact-match) != "$tag" ]]; then
        printf 'Unexpected OpenCV source version in %s\n' "$work/$repo" >&2
        exit 1
    fi
done

cmake -S "$work/opencv" -B "$work/opencv-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DOPENCV_EXTRA_MODULES_PATH="$work/opencv_contrib/modules" \
    -DBUILD_LIST=calib3d,core,imgproc,imgcodecs,videoio,highgui,cudev,cudaarithm,cudaimgproc,cudawarping,python3 \
    -DBUILD_opencv_python3=ON -DPYTHON3_EXECUTABLE="$python_bin" \
    -DOPENCV_PYTHON3_INSTALL_PATH="$prefix/python" \
    -DWITH_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR="$cuda_home" \
    -DCUDA_ARCH_BIN="$arch" -DCUDA_ARCH_PTX= \
    -DWITH_CUBLAS=OFF -DWITH_CUFFT=OFF -DWITH_CUDNN=OFF \
    -DWITH_FFMPEG=ON -DWITH_V4L=ON -DWITH_GSTREAMER=OFF \
    -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_ADE=OFF \
    -DWITH_VTK=OFF -DBUILD_JAVA=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF

# OpenCV 4.13 的生成规则未把模块配置文件列为依赖。
bindings="$work/opencv-build/modules/python_bindings_generator"
if [[ "$bindings/gen_python_config.json" -nt "$bindings/pyopencv_generated_include.h" ]]; then
    cmake -E rm -f "$bindings/pyopencv_generated_include.h"
fi
cmake --build "$work/opencv-build" --parallel "$jobs"
cmake --install "$work/opencv-build"
