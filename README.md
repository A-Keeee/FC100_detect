# FC100 风机机舱与大窗定位 · Jetson Orin NX

程序用 TensorRT 检测机舱顶面的旋转框（OBB），再根据小窗布局定位大窗。加载相机配置后，可用 PnP 计算大窗及目标中心的三维坐标。本机使用系统 Python 和 C++ 扩展，无需 Conda、PyTorch、Ultralytics 或 TensorRT Python 绑定。

## 1. 快速运行

在 Jetson 的桌面终端执行。下文所有命令均从项目根目录运行。

```bash
cd /home/nvidia/fyk/nacelle_obb_trt_pnp1
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 12-17.mp4 --pnp-config camera_pnp_1080p.yaml
```

- **首次启动**会编译扩展并按需构建 FP16 引擎。本机首次构建引擎约 11 分钟，后续自动复用缓存。另开终端可用 `tail -f .build/jetson/trtexec.log` 查看构建进度。
- **预览窗口**中，红框表示机舱，黄色四边形表示大窗，绿色 X 表示目标中心。左上角显示坐标或方向提示，右上角显示近一秒实际处理的 FPS。按 **Q** 或 **Esc** 退出，终端会打印检出数和各阶段耗时。
- **测试素材** `12-17.mp4` 是本机的 1920×1080、30 FPS、60 秒录像，未纳入 Git。新克隆的项目可先用第 4 节的随附样图测试。
- **无桌面环境**使用第 3 节的 `--no-display` 命令。查看全部参数可执行 `./run.sh predict.py --help`。

## 2. 环境依赖与首次部署

### 本机已验证的环境

| 组件 | 版本或位置 | 用途 |
| --- | --- | --- |
| Jetson Orin NX | Ubuntu 22.04.5 arm64、L4T R36.5.2、GPU sm87 | `run.sh` 根据 `/etc/nv_tegra_release` 自动选择 Jetson 后端 |
| 系统 Python | `/usr/bin/python3` 3.10.12、NumPy 1.26.4、PyYAML 5.4.1 | 运行入口、数组处理、标定文件读取 |
| 系统 OpenCV | `python3-opencv` 4.5.4、`libopencv-core4.5d`、`libopencv-imgproc4.5d` | 视频解码、GTK 预览、CPU 窗口搜索、PnP |
| CUDA 与 TensorRT | CUDA 12.6、TensorRT 10.3.0.30、`libnvinfer.so.10` | GPU 推理及 ONNX 转换 |
| C++ OpenCV | 4.11.0，包含 `cudawarping`、`cudaarithm` | GPU 缩放、补边、归一化和通道转换 |
| 编译与下载工具 | Bash、G++ 11（C++17、OpenMP）、`python3-dev`、`pybind11-dev`、curl、APT、dpkg | 构建两个 Python 扩展并校验头文件包 |
| 可选 FFmpeg | 需要带 `libx264` 和 AAC 编码器的 `ffmpeg` 命令 | 仅导出标注 MP4 时需要。本机未安装此命令，OpenCV 仍可读取 MP4 |

在同版本 Ubuntu 上缺少基础依赖时，按需安装。已配置好的本机可直接跳过。

```bash
sudo apt-get update
sudo apt-get install -y g++ python3-dev pybind11-dev python3-numpy python3-yaml \
  python3-opencv libopencv-core4.5d libopencv-imgproc4.5d curl ca-certificates
```

### Jetson 专用库

上述 APT 命令只安装基础工具。新设备还需准备匹配系统的 NVIDIA CUDA、TensorRT 运行库和下列 SDK 目录。项目不包含这套 SDK。默认根目录为 `/usr/local/opt/uav-ard-mav`。如果安装在其他位置，先执行 `export FC100_JETSON_ROOT=/实际安装目录`，保留下列相对结构。单独指定 CUDA OpenCV 时，可设置 `FC100_OPENCV_PREFIX`。

```bash
base="${FC100_JETSON_ROOT:-/usr/local/opt/uav-ard-mav}"
opencv="${FC100_OPENCV_PREFIX:-$base/opencv-cuda}"
ls "$base/sdk/usr/include/aarch64-linux-gnu/NvInferRuntime.h" \
   "$base/sdk/usr/local/cuda-12.6/targets/aarch64-linux/include/crt/host_defines.h" \
   "$base/sdk/usr/src/tensorrt/bin/trtexec" \
   "$opencv/include/opencv4/opencv2/cudawarping.hpp" \
   "$opencv/lib/libopencv_cudawarping.so" "$opencv/lib/libopencv_cudaarithm.so" \
   /usr/local/cuda/lib64/libcudart.so /usr/lib/aarch64-linux-gnu/libnvinfer.so.10
```

**启动时的构建流程**

1. `tools/build_jetson.sh` 编译 `_jetson_obb`，链接 TensorRT 10 和 CUDA OpenCV 4.11。系统 Python 的 `cv2` 可以没有 CUDA。保持默认 `--layout-backend cpu`，机舱检测仍使用 GPU。
2. `tools/build_layout.sh` 编译 `_jetson_layout`。第一次需要访问 Ubuntu 镜像并读取本机 APT 索引。脚本核对 SHA256 后将与系统 OpenCV 4.5.4 匹配的头文件解压到 `.build/jetson/`，不替换系统库。构建失败时会提示并回退到 Python 窗口搜索，帧率会降低。
3. `jetson_backend.py` 通过 SHA256 识别项目随附的跨平台引擎。**保留 `models/nacelle_roof_fp16.engine` 和同名 `.onnx` 两个文件**。程序使用本机 `trtexec` 从 ONNX 构建 FP16 引擎，按 ONNX 内容、TensorRT 版本和 GPU 架构缓存到 `.build/jetson/`，不会覆盖原始模型。
4. 其他 `.engine` 会直接加载。需与设备兼容，且是单类 OBB 模型，FP32 输入 `images [1,3,960,960]`，FP32 输出 `output0 [1,6,18900]`，不含 NMS。日常运行无需执行 `export_engine.py` 或重新编译 OpenCV。

## 3. 运行模式

### 无窗口回放和 JSONL 日志

```bash
mkdir -p runs
out=$(mktemp -d runs/replay-XXXXXX)
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 12-17.mp4 --pnp-config camera_pnp_1080p.yaml \
  --no-display --guidance --jsonl "$out/frames.jsonl"
wc -l "$out/frames.jsonl"
head -n 1 "$out/frames.jsonl"
```

实时模式按源帧率取最新帧，允许跳帧。JSONL 每行对应一个已处理帧，`frame_id` 从 0 开始，可能不连续。`--guidance` 将引导模式和质量检查后的结果一起写入日志。省略该选项且不启用 UDP 时，日志保存原始检测和 PnP 结果。程序拒绝覆盖已存在的输出文件。

### 摄像头与视频流

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine --input 0
```

可将 `0` 替换为 `/dev/video0` 或实际 RTSP 地址。确认相机分辨率、焦距、畸变、安装方向、光心偏移和大窗实测尺寸后，再加入匹配的 `--pnp-config`。用 **Ctrl+C** 停止无窗口取流。

### 逐帧导出标注视频（可选）

先用 `command -v ffmpeg` 检查，缺少时可执行 `sudo apt-get install ffmpeg`。此模式只接受本地录像，按原帧率输出，不能和 `--guidance-udp` 同用。

```bash
mkdir -p runs
out=$(mktemp -d runs/export-XXXXXX)
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 12-17.mp4 --pnp-config camera_pnp_1080p.yaml --guidance \
  --output-video "$out/annotated.mp4" --jsonl "$out/frames.jsonl"
wc -l "$out/frames.jsonl"
```

对完整的 `12-17.mp4`，预期输出 1800 帧和 1800 行记录。只检查检测结果、无需编码时，可直接运行下面的全帧测试。

## 4. 测试与验收

### 4.1 检查环境和两个 C++ 扩展

```bash
./run.sh - <<'PY'
import sys, cv2, numpy, yaml
import _jetson_obb, _jetson_layout
print(sys.executable, sys.version.split()[0])
print("OpenCV", cv2.__version__, "NumPy", numpy.__version__, "PyYAML", yaml.__version__)
print("TensorRT", _jetson_obb.trt_version, "GPU", _jetson_obb.select_device(0))
print(_jetson_layout.__file__)
PY
```

本机预期看到 `/usr/bin/python3`、`TensorRT 10.3.0.30 GPU sm87` 和位于 `.build/jetson/` 的窗口扩展。此处打印的 OpenCV 4.5.4 是 Python 版本，实际 GPU 预处理版本在推理结束时显示。

### 4.2 自动化测试与样图

```bash
./run.sh -m unittest -v test_guidance test_jetson_backend test_fast_layout
```

本机正常启用两个扩展时应显示 `Ran 16 tests` 和 `OK`，无跳过项。测试包含真实 TensorRT 样图推理、灰度重试、轮廓一致性、帧与结果配对、异常退出、FPS 和引导切换。

```bash
mkdir -p runs
out=$(mktemp -d runs/image-XXXXXX)
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input examples/test2.png --output-dir "$out" --jsonl "$out/result.jsonl"
ls "$out"
cat "$out/result.jsonl"
```

检查 `test2.png.annotated.png` 的红色机舱框和黄色大窗。样图机舱置信度应高于 0.8，大窗中心应接近原图像素 `[293.37, 160.01]`，允许各轴误差 2 像素。样图尺寸与 1080p 标定不同，此测试不加载 PnP 配置。

### 4.3 全帧检测与 PnP 测试

下面使用同步接口读取全部帧，无需桌面或 FFmpeg 命令。接入其他视频源时也可复用此写法，每个推理线程复用一个 `FrameDetector`，输入为 `H×W×3` 的 `uint8` BGR 图像。用 `./run.sh 你的脚本.py` 启动，保证扩展可导入。

```bash
./run.sh - <<'PY'
import cv2
from predict import FrameDetector

detector = FrameDetector("models/nacelle_roof_fp16.engine",
                         pnp_config="camera_pnp_1080p.yaml")
cap = cv2.VideoCapture("12-17.mp4")
assert cap.isOpened(), "无法打开 12-17.mp4"
frames = roofs = windows = poses = 0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (1080, 1920, 3), frame.shape
        result = detector.detect(frame)
        frames += 1
        roofs += result["nacelle"] is not None
        windows += result["detection"] is not None
        poses += result["pnp"]["status"] == "ok"
finally:
    cap.release()
print("总帧数、机舱、大窗、PnP", frames, roofs, windows, poses)
assert frames == 1800, "请检查录像版本或解码是否提前结束"
PY
```

本机参考值为 **1800、1793、1395、1395**。这是原始 PnP 解算成功数。预览模式还要检查帧龄和重投影误差，并可能跳帧，统计口径不同。

## 5. 性能与配置

默认使用低延迟模式。解码、GPU 推理和 CPU 窗口搜索并行运行，各阶段只保留一个待取结果。窗口搜索先匹配 4 小窗和 1 大窗，再尝试近排 2 小窗和 1 大窗。不同灰度阈值并行处理，按原顺序合并；低对比度重试只增算 195 和 215 两档。没有机舱框时在全图搜索 2+1。CUDA 缩放次数可能高于最终显示帧数。

| 在启动命令前设置 | 作用 |
| --- | --- |
| `FC100_ASYNC_DISPLAY=1` | 重叠窗口检测与显示，提高吞吐量，可能增加显示延迟 |
| `FC100_LAYOUT_THREADS=4` | 将并行阈值处理限制为 4 个线程，默认 8 个 |
| `FC100_FAST_LAYOUT=0` | 跳过窗口扩展编译，使用 Python 候选提取 |
| `FC100_PIPELINE=0` | 关闭 GPU 推理与窗口检测的重叠，用于性能对照 |

```bash
FC100_ASYNC_DISPLAY=1 ./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 12-17.mp4 --pnp-config camera_pnp_1080p.yaml
```


## 6. 标定、输出与引导接口

### 选择标定文件

| 配置 | 大窗边长 | 用途 |
| --- | ---: | --- |
| `camera_pnp_1080p.yaml` | 0.12 m | 本次 `12-17.mp4` 地面缩比测试，无畸变模型 |
| `camera_pnp.yaml` | 0.50 m | 实物尺寸配置，使用前核对相机及目标参数 |
| `camera_pnp_test_1to10.yaml` | 0.05 m | 1:10 靶标配置 |

三份配置的图像尺寸均为 1920×1080，内参、畸变、安装偏移和标靶尺寸并不完全相同。当前配置假设镜头垂直朝下、图像上沿朝机头。`nacelle_region` 配合 `region_center_source: windows` 时，大窗和近排两小窗确定矩形中心。程序用大窗四角解算深度，将矩形中心视线投到同一深度平面。相机倾斜时等深近似会产生偏差。

### 读取 JSONL

| 字段 | 含义 |
| --- | --- |
| `frame_id`、`image_size_wh`、`roi_xywh` | 源帧号、图像宽高和原图搜索区域 |
| `nacelle` | 机舱四角 `corners_xy` 和置信度 `confidence`，未检出时为 `null` |
| `status`、`reason`、`detection` | 大窗检测状态、原因和结果。成功时包含布局、按顺时针排列的原图角点、大窗中心 `center_xy` 和目标中心 `rectangle_center_xy` |
| `pnp.status`、`pnp.reason` | 仅当原始解算状态为 `ok` 时读取坐标。尺寸不匹配时检查 `image_size_mismatch` |
| `pnp.xyz_body_frd_m`、`pnp.window_xyz_body_frd_m` | 绿色 TARGET 和黄色 HATCH 的机体坐标，原点为机体几何中心，分量依次为前、右、下，单位米，已计入安装偏移 |
| `pnp.xyz_camera_m`、`pnp.window_reprojection_rmse_px` | 目标相机坐标按图像右、图像下、镜头前排列，单位米。三窗模式用大窗重投影误差评价解算，单位像素 |
| `timing_ms` | 预处理、推理、后处理、布局、PnP 和整帧检测耗时。显示延迟另见终端统计 |

### 引导与本机 UDP 回环测试（可选）

`--guidance` 记录引导结果。`--guidance-udp HOST:PORT` 同时启用引导和实时发送，每个数据报是一条 UTF-8 JSON。默认预览命令不发送 UDP。以下测试只使用本机空闲端口。

终端 A 先启动接收器，按 Ctrl+C 可中止。

```bash
/usr/bin/python3 -u - <<'PY'
import json, socket
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
    receiver.bind(("127.0.0.1", 14561))
    while True:
        p = json.loads(receiver.recv(4096))
        print(p["seq"], p["stream_ok"], p["guidance_mode"], p["motion_hint_fr"],
              p["pnp_ok"], p["xyz_body_frd_m"], p["pnp_reason"])
        if p["pnp_reason"] == "stream_stopped":
            break
PY
```

终端 B 在项目根目录启动回放。

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 12-17.mp4 --pnp-config camera_pnp_1080p.yaml \
  --no-display --guidance-udp 127.0.0.1:14561
```

| `guidance_mode` | 触发条件与验收要点 |
| --- | --- |
| `pnp` | 当帧检出窗口，目标坐标有限、向下分量为正、大窗重投影 RMSE ≤ 8 px，且帧有效。立即输出 `pnp_ok=true`、`xyz_body_frd_m`、`xyz_camera_m` 和 `rmse_px` |
| `direction_only` | 当帧无有效 PnP，最近 10 个源帧号内窗口检出少于 3 次，且机舱框可用。`motion_hint_fr` 为无量纲的 [前, 右] 方向，进入机舱框短边 50% 的居中半径后为 [0, 0] |
| `unavailable` | 当前参考不可用，方向和 XYZ 均为空。近期已检出至少 3 次窗但当帧 PnP 不可用时，`pnp_reason` 为 `awaiting_current_window_pnp` |

正常包包含 `schema=1`、`seq`、`mono_ms`、`stream_ok`、`frame_w`、`frame_h`、`roof_detected`、`roof_conf` 和 `window_detected`。近期统计包含当前帧，跳过的帧不增加命中数。时间戳是发送端单调时钟毫秒值。接收端用本机单调时钟判断收包超时。

帧龄超过 500 ms 或正常结束时，发布端可用原序号和时间发送 `stream_ok=false` 撤销包。验收时确认同序号撤销立即生效，旧序号撤销不影响新帧，超时或不可用时清空缓存。进程重启后源帧号重新计数。UDP 可能丢包，接收端应独立检查超时。

## 7. 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 缺少 `_jetson_obb` 或找不到 SDK 头文件 | 从项目根目录用 `./run.sh` 启动，按第 2 节检查 SDK 和 CUDA OpenCV 路径。检查 `bash tools/build_jetson.sh` 输出 |
| 提示回退 Python 或测试出现跳过项 | 检查 `FC100_FAST_LAYOUT`、镜像网络和 `apt-cache policy libopencv-core-dev libopencv-imgproc-dev`，执行 `bash tools/build_layout.sh` 排查 |
| 报引擎平台不匹配或构建失败 | 检查配套模型文件、启动时打印的实际加载路径和 `.build/jetson/trtexec.log`。自定义引擎须在兼容设备上构建 |
| 提示缺少 Python CUDA 算子 | 本机用默认 `--layout-backend cpu`。显式选择 `cuda` 还需要带 CUDA 图像算子的 Python OpenCV |
| 无图形会话、打开视频失败 | SSH 使用 `--no-display`，确认录像实际存在。相机检查设备权限和占用情况。网络流检查 URL 和连接 |
| 输出文件已存在 | 使用新的目录或文件名。示例的 `mktemp -d` 每次创建独立目录 |
