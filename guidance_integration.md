# FC100 方向参考与 PnP 对接说明

视觉端在当前帧窗 PnP 有效时立即发布绿 X 的米制 XYZ。当前帧没有有效 PnP，且最近 10 帧的窗检出数少于 3 帧时，可根据机舱框发布机头参考系下的水平单位方向。飞控侧根据任务条件决定速度、下降和悬停。

## 1. 运行视觉发布端

先激活视觉运行环境并准备本机 TensorRT 引擎。部署时填写飞控接收端实际的 IPv4 地址和端口。同机接收示例使用 `127.0.0.1:14560`。[运行环境与引擎准备](README.md)

```bash
cd ~/SJTU/FC100/nacelle_obb_trt_pnp
source ~/anaconda3/etc/profile.d/conda.sh
conda activate yolo
export FC100_CXX_RUNTIME=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input 0 --pnp-config camera_pnp.yaml --no-display \
  --guidance-udp 127.0.0.1:14560 \
  --jsonl "runs/guidance-live-$(date +%Y%m%d_%H%M%S).jsonl"
```

- `--input` 可换成 RTSP 地址，或者用 `20-12.mp4` 做按源帧率的回放。真实 0.50 m 大窗使用 `camera_pnp.yaml`，`down.mp4` 的缩比靶标使用 `camera_pnp_test_1to10.yaml`。
- 云台应保持朝下，图像上沿朝机头。实际分辨率、焦距和安装外参应与所选配置一致。云台及飞行姿态有效性由控制侧根据自身遥测检查。
- 使用三窗矩形中心标定时，视频预览和导出的标注 MP4 会显示可用的方向箭头或当帧绿色 X 和 XYZ。仅做逐帧离线验收时，用 `--guidance --output-video 输出路径.mp4 --jsonl 输出路径.jsonl` 代替 `--guidance-udp`。其中 `--guidance` 使 JSONL 也记录方向/PnP 切换。文件路径使用新名称。实时处理可跳过积压帧，逐帧导出会处理录像中的全部帧。

## 2. UDP 报文

每个数据报包含一条 UTF-8 JSON，字段沿用现有视觉数据格式，增加 `guidance_mode` 和 `motion_hint_fr`。以下展示每种模式的关键字段。

**方向模式。** 此例表示目标偏右。机舱框中心与相机主点的像素直线距离不超过机舱框短边的 50% 时，方向为 `[0,0]`，表示已经进入居中范围。例如短边为 100 px 时，居中范围是以相机主点为圆心、半径 50 px 的圆。预览和标注视频会画出该圆，并以 `OFFSET`、`LIMIT` 显示偏差和阈值。

```json
{"schema":1,"seq":101,"mono_ms":32031,"stream_ok":true,"roof_detected":true,"window_detected":false,"guidance_mode":"direction_only","motion_hint_fr":[0.0,1.0],"pnp_ok":false,"pnp_reason":"window_not_detected","xyz_body_frd_m":null,"xyz_camera_m":null,"rmse_px":null}
```

**PnP 模式。** 此例表示绿 X 在机体几何中心前方 0.30 m、左侧 0.10 m、下方 8.00 m。

```json
{"schema":1,"seq":104,"mono_ms":32131,"stream_ok":true,"roof_detected":true,"window_detected":true,"guidance_mode":"pnp","motion_hint_fr":null,"pnp_ok":true,"pnp_reason":"ok","xyz_body_frd_m":[0.30,-0.10,8.00],"xyz_camera_m":[-0.10,-0.00985,7.74922],"rmse_px":0.43}
```

**暂停方向，等待当帧 PnP。** 最近 10 帧至少 3 帧检出窗，当前帧 PnP 无效时，`stream_ok` 仍为 `true`，方向和 XYZ 均为空。本例中第 105 帧没有检出窗，近期窗检出数仍达到 3 帧。

```json
{"schema":1,"seq":105,"mono_ms":32164,"stream_ok":true,"roof_detected":true,"window_detected":false,"guidance_mode":"unavailable","motion_hint_fr":null,"pnp_ok":false,"pnp_reason":"awaiting_current_window_pnp","xyz_body_frd_m":null,"xyz_camera_m":null,"rmse_px":null}
```

**画面过期。** 撤销包使用该帧的原序号与时间，`stream_ok=false`。

```json
{"schema":1,"seq":105,"mono_ms":32164,"stream_ok":false,"roof_detected":false,"window_detected":false,"guidance_mode":"unavailable","motion_hint_fr":null,"pnp_ok":false,"pnp_reason":"frame_stale","xyz_body_frd_m":null,"xyz_camera_m":null,"rmse_px":null}
```

- `seq` 是视觉帧序号，从 0 开始。实时取流若跳帧，序号会出现间隔。进程重启后重新计数。
- `mono_ms` 是发布端从视频输入取出该帧的单调时钟值，单位毫秒。撤销包沿用被撤销帧的时间及序号。接收端用本机单调时钟计算收包超时。
- `motion_hint_fr` 的两个分量依次为向前、向右，正值分别朝机头和机体右侧。这是无量纲的二维方向，可直接交给控制侧自行决定速度。
- `xyz_body_frd_m` 的三个分量依次为前、右、下，单位米，原点为机体几何中心。视觉端已计入相机安装偏移。控制侧如需出绳口对准，在其现有坐标链路中扣除出绳口相对机体中心的偏移。
- `window_detected` 表示当帧找到了窗口布局及窗角。近期窗检出达到 3 帧而当前帧 PnP 不可用时，`pnp_reason=awaiting_current_window_pnp`。 `rmse_px` 是已发布位姿对应的大窗重投影误差。
- 正常视频帧同时带有 `frame_w`、`frame_h` 和 `roof_conf`。风机机舱框用于计算方向和裁剪窗口搜索区域，尺度由窗 PnP 提供。

## 3. 切换与接收处理

1. **有效 PnP 逐帧发布。** 当前帧具备窗口布局与四角、有限的矩形中心坐标、正向下分量和大窗重投影 RMSE ≤ 8 px 时，立即发布当帧 XYZ。即使这是最近 10 帧中的第 1 次检出，也会立即发布。
2. **窗检出数决定何时恢复方向。** 当前帧 PnP 无效时，按包含当前帧的最近 10 个源帧号统计 `window_detected`。例如第 91、95、100 帧检出窗，第 100 帧 PnP 无效时就暂停方向。到第 101 帧，如果没有新窗检出，第 91 帧移出统计，命中数降为 2。有可用机舱框时恢复方向。跳过的帧不增加检出数，重复和乱序帧直接丢弃，画面过期时清空统计。
3. **接收端选择当前参考。** 先检查 `stream_ok` 和本机收包时间，再按 `guidance_mode` 使用方向或 XYZ。`unavailable` 或超时应清空两类参考。收到与当前帧同序号的 `stream_ok=false` 时立即撤销该帧，收到更早帧的撤销包时丢弃。建议 500 ms 未收到有效新包即清空缓存，流断开后可重新建立序号基线。
4. **飞控位姿复核。** 控制侧如保留独立的位姿复核，接管时点由其自身条件决定。

## 4. 本机回环验收

在测试机先打开一个空闲端口监听，避免与现有进程共用端口。

```bash
python3 -u - <<'PY'
import json
import socket

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
    receiver.bind(('127.0.0.1', 14561))
    while True:
        packet = json.loads(receiver.recv(4096))
        print(packet['seq'], packet['stream_ok'], packet['guidance_mode'],
              packet['window_detected'], packet.get('motion_hint_fr'), packet['pnp_ok'],
              packet.get('xyz_body_frd_m'), packet['pnp_reason'])
PY
```

另开终端运行下面的命令，按源帧率回放缩比靶标录像并保存切换记录。可将 `--input down.mp4` 改为 `--input 20-12.mp4`，检查目标较小时的方向参考。

```bash
./run.sh predict.py --weights models/nacelle_roof_fp16.engine \
  --input down.mp4 --pnp-config camera_pnp_test_1to10.yaml --no-display \
  --guidance-udp 127.0.0.1:14561 \
  --jsonl "runs/guidance-loopback-$(date +%Y%m%d_%H%M%S).jsonl"
```

验收时观察首个有效 PnP 帧是否立即输出 XYZ。丢窗后，近期检出仍达到 3 帧时应暂停方向，降到 3 帧以下且机舱框可用时应恢复方向。退出时应收到 `stream_ok=false` 撤销包。用同次运行的 JSONL 核对 `seq`、`window_detected`、`guidance_mode` 和 `pnp_ok`。
