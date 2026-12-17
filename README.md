# FC100 风机机舱 OBB 与大窗定位

程序接收 BGR 图像。OpenCV CUDA 将图像按比例缩放，补边到 `960×960` 后交给 TensorRT。单类 YOLO11-OBB 模型定位机舱顶面，置信度阈值默认是 `0.25`，可通过 `--conf` 调整。程序将置信度最高的旋转框外接矩形向四周扩展 10%，裁出原图 ROI。

机舱 ROI 内优先匹配 4 小窗 + 1 大窗，再尝试靠近大窗的 2 小窗 + 1 大窗。原有灰度分割用 35–175 的八档阈值。如果机舱 ROI 内没有通过窗布局和四角检查的结果，再加入 195、215 两档以识别较亮的窗。没有可用机舱框时，在全图使用原有阈值搜索 2+1。各路径沿用布局评分、歧义判定和原图四角拟合。

OpenCV CUDA 负责 OBB 输入缩放。默认配置下，补边、窗口布局搜索、标注和当前的 FFmpeg 解码／编码在 CPU 侧执行。输出均为原图像素坐标。

## 交接文件

| 文件 | 用途 |
| --- | --- |
| `predict.py` | 图片、视频、相机流入口，提供 `FrameDetector` |
| `layout.py`、`video_input.py` | 4+1、2+1 布局与最新帧取流 |
| `window_pnp.py`、`camera_pnp.yaml` | 机舱指定区域和大窗的三维定位、相机标定参数 |
| `export_engine.py` | 从 `models/best.pt` 导出目标设备的 TensorRT 引擎及 ONNX |
| `tools/build_opencv.sh`、`run.sh` | 编译并加载本项目专用的 OpenCV CUDA |
| `models/`、`examples/test2.png` | 原始权重、导出模型与用于自检的样图 |

复制代码、`models/best.pt`、`.onnx` 和样图即可交接。`.build/` 是设备上的 OpenCV 编译结果，`runs/` 是本机验证输出。`.engine` 要在运行它的设备上重新生成，更新 TensorRT、切换平台或 GPU 后重新构建。 [NVIDIA TensorRT 引擎兼容性](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html)

## 准备运行环境

在目录内执行下列命令。本机使用 `conda activate yolo`，在其他 NVIDIA 设备上使用能导入该设备 CUDA 版 PyTorch、TensorRT Python 绑定和 ONNX 的 Python 环境。PyTorch 与 torchvision 应使用同一设备软件栈下的配套版本。Jetson 可使用随板端系统安装的 TensorRT Python 绑定，Python 环境须能访问它。安装 TensorRT 时以该设备和系统提供的包为准。

```bash
conda activate yolo  # 本机
python -c 'import sys,torch,torchvision,tensorrt,onnx; print(sys.executable); print(torch.__version__, torch.version.cuda, tensorrt.__version__, onnx.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
nvcc --version
ffmpeg -version
```

本机安装 TensorRT 的命令如下。Ultralytics 使用 `8.4.6`，ONNX 使用 `1.19.1`。新建环境时，先按目标设备配置 CUDA 版 PyTorch、torchvision 和 TensorRT，再补齐 Ultralytics、ONNX 和 NumPy。确认 `python` 和 `python -m pip` 指向同一环境。

```bash
# Linux x86_64 本机使用的 TensorRT 包
python -m pip install 'tensorrt-cu12==10.3.0'

# 已装好目标设备兼容的 PyTorch、torchvision 和 TensorRT 后，补齐模型工具
python -m pip install 'ultralytics==8.4.6' 'onnx==1.19.1'
```

板端 TensorRT 通过系统 Python 安装时，可用 `python3 -m venv --system-site-packages .venv` 创建可访问系统包的环境，再执行 `source .venv/bin/activate`。

编译 OpenCV 需要 Git、CMake、Ninja、C++ 编译器、CUDA Toolkit、Python/NumPy 头文件和 FFmpeg 开发库。使用系统包管理器准备 FFmpeg、`pkg-config`、`libavcodec-dev`、`libavformat-dev`、`libavutil-dev` 和 `libswscale-dev`。本机已具备这些依赖。

```bash
pkg-config --modversion libavcodec libavformat libavutil libswscale
./tools/build_opencv.sh
```

构建脚本编译同版本的 OpenCV 和 opencv_contrib 4.13.0，并基于当前 CUDA 设备选择计算能力。`FC100_BUILD_JOBS=2` 可降低并行编译内存，`FC100_CUDA_HOME` 可指定 Toolkit 路径，`FC100_CUDA_ARCH` 可显式指定计算能力，例如 RTX 3060 的 `8.6`。`run.sh` 会从 `.build/opencv-install` 加载编译结果。已有符合要求的同布局安装目录时，用 `FC100_OPENCV_PREFIX` 指定它。 [OpenCV 构建选项](https://docs.opencv.org/4.13.0/db/d05/tutorial_config_reference.html)

下面的自检会执行一次真实 CUDA 缩放，并显示当前导入的 Python 绑定位置。期望输出为至少一个 CUDA 设备、`FFMPEG: YES`，以及尺寸 `(48, 64, 3)`。

```bash
./run.sh - <<'PY'
import cv2
import numpy as np
import tensorrt

print(cv2.__version__, cv2.__file__, tensorrt.__version__)
print('CUDA devices', cv2.cuda.getCudaEnabledDeviceCount())
print(next(line.strip() for line in cv2.getBuildInformation().splitlines() if 'FFMPEG:' in line))
gpu = cv2.cuda_GpuMat()
gpu.upload(np.full((24, 32, 3), 100, dtype=np.uint8))
scaled = cv2.cuda.resize(gpu, (64, 48), interpolation=cv2.INTER_LINEAR).download()
assert scaled.shape == (48, 64, 3) and (scaled == 100).all()
print(scaled.shape)
PY
```

## 生成本机引擎并运行

引擎默认优先采用 FP16。导出会同时生成同名的 FP32 ONNX，形状固定为 `1×3×960×960`。推理入口读取 Ultralytics 写入的引擎元数据，请用交接脚本从 `best.pt` 构建。精度对照可指定 `--precision fp32` 并使用新的输出文件名。

```bash
./run.sh export_engine.py --weights models/best.pt \
  --output runs/device/nacelle_roof.engine --precision fp16

./run.sh predict.py --weights runs/device/nacelle_roof.engine \
  --input examples/test2.png --output-dir runs/device/images \
  --jsonl runs/device/image.jsonl
```

样图应出现红色机舱框和黄色大窗四角。图片目录也可传给 `--input`。各输出路径使用新文件名，方便保留已有结果。

本地视频在指定 `--output-video` 时逐帧导出标注 MP4，按源帧率保存。以下路径使用项目旁的 `test1.mp4`，复制到目标设备后可换成任意可读的视频文件。

```bash
./run.sh predict.py --weights runs/device/nacelle_roof.engine \
  --input '../风机机舱/test1.mp4' --output-video runs/device/test1_annotated.mp4 \
  --jsonl runs/device/video.jsonl
```

相机可传数字索引、`/dev/video0` 或 OpenCV FFmpeg 支持的 URL。实时取流在推理繁忙时覆盖旧帧，`frame_id` 跳号属于正常行为。本地录像只做实时播放时省略 `--output-video`，同样按源帧率取最新帧。无图形界面时加 `--no-display`，用 `Ctrl+C` 停止。

```bash
./run.sh predict.py --weights runs/device/nacelle_roof.engine \
  --input 0 --no-display --jsonl runs/device/camera.jsonl

./run.sh predict.py --weights runs/device/nacelle_roof.engine \
  --input 'rtsp://192.0.2.10:554/stream' --no-display --jsonl runs/device/rtsp.jsonl
```

RTSP 地址为示例。现场若已有 SDK 或取流程序，可在其推理线程复用一个 `FrameDetector`。传入 `uint8`、`H×W×3` 的 BGR 数组。BGR 帧在 `detect` 返回前需保持有效。带队列的接入可参考 `video_input.py` 的单帧缓冲方式。

```python
from predict import FrameDetector

detector = FrameDetector('runs/device/nacelle_roof.engine')


def process_bgr_frame(frame_bgr):
    return detector.detect(frame_bgr)
```

用 `./run.sh /path/to/your_program.py` 启动接入程序。`run.sh` 会将交接目录和 CUDA 版 OpenCV 加入该进程的加载路径。

### 窗口候选搜索的 CUDA 选项

`--layout-backend cuda` 用 OpenCV CUDA 计算搜索区域的灰度、饱和度和阈值掩码。轮廓提取、布局匹配和原图角点的稳健拟合由 CPU 执行。此选项需要 `cudaimgproc` 和 `cudaarithm`，已包含在 `tools/build_opencv.sh` 中。已有早期编译版本时，运行该脚本更新。Python 接口可传 `FrameDetector(..., layout_backend='cuda')`。

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input examples/test2.png --layout-backend cuda \
  --output-dir runs/cuda_layout_demo
```

本机在同一个 OBB ROI 上交替计时。`test2.png` 的 ROI 为 `257×117`，布局阶段中位数为 CPU `4.25 ms`、CUDA `4.49 ms`。18 张留出帧的机舱 ROI 中位数为 CPU `7.28 ms`、CUDA `7.72 ms`。两个后端在 22 张留出帧上的命中、检出状态和大窗角点一致。默认使用耗时较低的 CPU 后端。

### 三窗矩形中心的三维坐标

加入 `--pnp-config camera_pnp.yaml` 启用三维定位。大窗与近排两小窗的中心构成矩形的三个顶点。用近似直角确定对角关系，绿色 X 的交点位于大窗中心与对角小窗中心的中点。大窗四角通过 `solvePnP` 给出大窗中心的相机深度。相机光轴近似垂直于顶面时，将 X 交点的视线投到经过大窗中心的等深平面，得到目标的三维坐标。

`target.square_side_m` 在实物配置中为 `0.50 m`，在 1:10 配置中为 `0.05 m`。两份配置使用 `target.mode: nacelle_region` 和 `target.region_center_source: windows`。将 `target.mode` 设为 `window` 可直接输出大窗中心坐标。已有 OBB 区域定位配置可继续用 `roof_obb` 来源及其机舱尺寸、区域比例字段。

在本机启动 `down.mp4` 的 1:10 回放。

```bash
cd /home/ake/SJTU/FC100/nacelle_obb_trt_pnp
source /home/ake/anaconda3/etc/profile.d/conda.sh
conda activate yolo
export FC100_CXX_RUNTIME=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input down.mp4 --pnp-config camera_pnp_test_1to10.yaml
```

无桌面会话时，加 `--no-display --jsonl "runs/down_$(date +%Y%m%d_%H%M%S).jsonl"` 保存已处理帧的坐标。需要逐帧导出标注视频时，加 `--output-video "runs/down_$(date +%Y%m%d_%H%M%S).mp4"`。实物输入使用 `--pnp-config camera_pnp.yaml`，并将 `--input` 改为相应的视频路径或 RTSP 地址。

标注图及实时预览用绿色 X 显示矩形中心，同时在 `BODY FRD (m)` 下显示黄色 `HATCH` 和绿色 `TARGET` 两行 XYZ。图片模式在终端打印两组 PnP 坐标，视频可加 `--jsonl runs/新文件名.jsonl` 逐帧保存。Python 接口通过 `FrameDetector(..., pnp_config='camera_pnp.yaml').detect(frame)['pnp']` 读取。

- `pnp.xyz_camera_m` 的三个分量依次为图像右、图像下、镜头前，原点在相机光心，单位为米。
- 区域模式的 `pnp.xyz_body_frd_m` 和 `pnp.window_xyz_body_frd_m` 分别是 X 交点和大窗的机体坐标。两组坐标均以机体几何中心为原点，按前、右、下的顺序排列，单位为米。当前安装外参下，相机坐标 `[Xc, Yc, Zc]` 转换为 `[0.29015 - Yc, Xc, 0.25078 + Zc]`。
- `pnp.target_center_xy` 给出 X 交点在原图上的像素坐标，三窗匹配成功时即可绘制。三窗模式下 `pnp.reprojection_rmse_px` 为 `null`，大窗的相机坐标和重投影误差由 `pnp.window_xyz_camera_m` 与 `pnp.window_reprojection_rmse_px` 提供。X 交点与大窗中心共用相机 Z 深度。

当前配置对应 `1920×1080` 原图。只有 `pnp.status == 'ok'` 时读取目标三维坐标。输入尺寸不符或大窗未能提供有效深度时，查看 `pnp.reason`。相机倾角越大，等深近似的偏差可能越大。更换相机或画面模式时，使用对应的标定与安装外参。 [OpenCV 相机投影模型](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)

### 方向参考与窗 PnP 输出

飞控侧可查阅报文字段、切换示例和收包验收步骤。[方向参考与 PnP 对接说明](guidance_integration.md)

使用三窗矩形中心标定时，视频预览和标注 MP4 会显示方向参考或当帧窗位姿。方向参考的黄色箭头从相机主点指向机舱框中心，主点周围的圆表示居中范围。左上角显示方向分量 `F`、`R`，以及当前偏差 `OFFSET` 和居中阈值 `LIMIT`，两者的单位都是原图像素。进入居中范围后，圈变绿并显示 `CENTERED`。当帧窗 PnP 有效时，立即显示绿色 X 和 XYZ。

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 20-12.mp4 --pnp-config camera_pnp_test_1to10.yaml
```

上面的命令使用缩比配置演示方向参考。用 `--jsonl` 保存逐帧检测结果，同时加 `--guidance` 可在 JSONL 中查看与预览一致的方向和 PnP 输出。实时发送用 `--guidance-udp HOST:PORT`，该选项也会启用 JSONL 的方向和 PnP 输出。每个 UDP 包为一条 JSON，飞控接收端默认使用 `127.0.0.1:14560`。使用与分辨率、变焦和安装朝向匹配的相机标定，并保持光轴朝下、画面上沿与机头朝向对齐。

- **当帧 PnP 有效。** 立即发布当帧的 `xyz_body_frd_m`，同时设置 `guidance_mode=pnp` 和 `pnp_ok=true`。单帧通过矩形中心坐标、正向下分量和大窗重投影 RMSE ≤ 8 px 的检查，就满足发布条件。
- **当帧 PnP 无效，最近 10 帧至少 3 帧检出窗。** 暂停方向箭头，预览显示 `Window confirmed, waiting for PnP`。输出为 `guidance_mode=unavailable`，方向和 XYZ 都为空。
- **当帧 PnP 无效，最近 10 帧检出少于 3 帧。** 有可用机舱框时输出 `guidance_mode=direction_only`。 `motion_hint_fr` 为机头参考系下无量纲的 `[前, 右]` 单位向量，居中半径为机舱框短边的 50%。框中心进入居中范围时输出 `[0, 0]`。飞控侧决定速度和是否运动。

最近 10 帧按源视频序号计算并包含当前帧。例如当前帧号为 100，统计 91 到 100 帧内的 `window_detected=true`。跳过的帧不增加检出数，重复和乱序帧直接丢弃。实时画面超过 500 ms 未更新或视频结束时，清空统计并发送 `stream_ok=false`。

回放实物视频并逐帧保存结果。缩比靶标 `down.mp4` 改用 `camera_pnp_test_1to10.yaml`。

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 20-12.mp4 --pnp-config camera_pnp.yaml --guidance --no-display \
  --output-video "runs/20-12-guidance-$(date +%Y%m%d_%H%M%S).mp4" \
  --jsonl "runs/20-12-guidance-$(date +%Y%m%d_%H%M%S).jsonl"
```

向同机接收端发布相机画面。若用于本地回环验收，可把 `--input 0` 换成录像路径，按录像帧率取帧。

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 0 --pnp-config camera_pnp.yaml --no-display --guidance-udp 127.0.0.1:14560
```

## 输出约定

- `frame_id` 从 0 开始，`image_size_wh` 是输入画面的宽、高。`method` 为 `layout`。
- `nacelle.corners_xy` 是机舱 OBB 的四角，`nacelle.confidence` 是模型置信度。`roi_xywh` 是搜索范围，全图搜索时为 `[0, 0, 宽, 高]`。
- `detection.layout_mode` 为 `4+1` 或 `2+1`。`detection.corners_xy` 是大窗四角，从 `x+y` 最小的角点起按图像坐标顺时针排列。`rectangle_small_centers_xy` 依次记录直角所在的小窗和大窗对角的小窗，`rectangle_center_xy` 记录 X 交点。窗口坐标均使用原图像素。
- `status` 表示大窗的检测状态。缺机舱框时 `nacelle` 为 `null`。布局或角点未通过时 `detection` 为 `null`，可查 `reason`，全图搜索失败的原因可查 `window_search_reason`。布局尺度重试成功时会记录 `window_retry_max_side`。使用放宽的灰度阈值找到窗时会记录 `window_gray_max=215`。
- `timing_ms` 中 `preprocess`、`inference` 和 `postprocess` 是 OBB 各阶段耗时，`total` 包含布局和角点拟合。进程结束时另报整次运行用时，包含模型加载和文件读写。

## 常见问题

- **找不到 `cv2.cuda.resize`。** 用上面的自检确认 `cv2.__file__` 指向 CUDA 编译目录，并核对 OpenCV 与 contrib 的版本。默认 PyPI OpenCV 的 `cv2.cuda` 命名空间可能存在，实际 CUDA 算子仍需单独编译。
- **导入时提示 `GLIBCXX_3.4.30`。** 本机 Conda 的 C++ 运行库较旧。按启动示例设置 `FC100_CXX_RUNTIME` 后，用 `run.sh` 加载配套的系统库。OpenCV 安装目录有 `libstdcxx.path` 时，`run.sh` 也可从该文件读取库路径。
- **引擎加载失败。** 确认生成和运行引擎使用同一套 TensorRT 与 GPU，使用 `export_engine.py` 重新生成。出现构建内存不足时可将 `--workspace` 调低并重新构建。
- **取流没有图像。** 用 FFmpeg 或 OpenCV 单独试读 URL。USB 相机检查设备节点、访问权限和占用情况。网络输入断开或读超时后程序会退出并报告原因。
- **预览不可用。** 若 OpenCV 构建信息显示 `GUI: NONE`，程序会使用 `ffplay` 打开预览窗口。无桌面会话可加 `--no-display`。

## 本机验收记录

本机为 Ubuntu 22.04、RTX 3060、NVIDIA 驱动 580.178.04。`yolo` 环境使用 Python 3.10.18、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、Ultralytics 8.4.6 和 TensorRT 10.3.0。OpenCV 4.13.0 使用 CUDA Toolkit 13.0 编译，启用了 FFmpeg。已执行 CUDA 缩放自检、ONNX 形状检查和 TensorRT 引擎加载。

- **图片。** `test2.png` 实际执行 1 次 CUDA 缩放，机舱置信度 `0.875790`，大窗中心 `[293.37, 160.01]`。标注图和 JSONL 位于 `runs/local_validation/`。
- **留出集。** 原 PyTorch 脚本和 FP16 TensorRT 路径均在 22 张留出帧中命中 18 个机舱、17 个大窗，均为零误报。匹配阈值为机舱旋转 IoU ≥ 0.50、大窗边界框 IoU ≥ 0.35。机舱命中框的 IoU 中位数从原脚本的 `0.9123` 变为 `0.9074`。两份逐帧报告为 `reference.json` 和 `regression_fp16.json`。
- **视频。** `test1.mp4` 逐帧导出耗时 `35.80 s`，包含模型加载、读写和编码。经 FFprobe 解码计数确认输出 `2560×1440`、30 fps、40 秒，共 1,200 帧。检测器自动报告 917 帧机舱、857 帧大窗。逐帧 JSONL 统计的预处理中位数 `6.51 ms`，TensorRT 推理中位数 `2.47 ms`，整帧检测含布局中位数 `19.29 ms`，P95 `23.98 ms`。
- **回环流。** 用 FFmpeg 将录像发送到本机 UDP 地址，接收端处理 336 帧。帧号范围 0–361，期间跳过 26 帧，发送端停止后按预期报读流超时并退出。

本机可复用 `models/nacelle_roof_fp16.engine`。现场交接验收时，在目标机重复运行 CUDA 自检、构建引擎、验证随附图片，再确认实际相机的格式、取流与退出行为。以上测试覆盖本机文件及网络回环，实际相机和 Orin NX 实机结果由现场验收记录。
