#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ "${FC100_BACKEND:-}" == jetson || ( -z "${FC100_BACKEND:-}" && -f /etc/nv_tegra_release ) ]]; then
    bash "$root/tools/build_jetson.sh"
    if [[ "${FC100_FAST_LAYOUT:-1}" == 1 ]]; then
        if ! bash "$root/tools/build_layout.sh"; then
            echo '窗口扩展构建失败，使用 Python 窗口检测。' >&2
            export FC100_FAST_LAYOUT=0
        fi
    fi
    export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
    export FC100_BACKEND=jetson
    export PYTHONPATH="$root/.build/jetson:$root${PYTHONPATH:+:$PYTHONPATH}"
    exec /usr/bin/python3 -B "$@"
fi

prefix="${FC100_OPENCV_PREFIX:-$root/.build/opencv-install}"
if [[ ! -d "$prefix/python/cv2" ]]; then
    printf 'CUDA OpenCV not found under %s. Run tools/build_opencv.sh or set FC100_OPENCV_PREFIX.\n' "$prefix" >&2
    exit 1
fi

export PYTHONPATH="$prefix/python:$root${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export YOLO_AUTOINSTALL=False

cxx_runtime="${FC100_CXX_RUNTIME:-}"
if [[ -z "$cxx_runtime" && -f "$prefix/libstdcxx.path" ]]; then
    read -r cxx_runtime < "$prefix/libstdcxx.path"
fi
if [[ -n "$cxx_runtime" ]]; then
    if [[ ! -f "$cxx_runtime" ]]; then
        printf 'C++ runtime library not found: %s\n' "$cxx_runtime" >&2
        exit 1
    fi
    export LD_PRELOAD="$cxx_runtime${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec python "$@"
