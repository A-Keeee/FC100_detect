"""Load the project OBB engine on Jetson without PyTorch or Python TensorRT."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.build' / 'jetson'
# Only substitute the known incompatible plan shipped with the project.
BUNDLED_PLAN = 'e13c5496704663cf9574b655495e47c94492f8b85526f39759992794d439dd26'


def local_engine(graph, version, arch, device):
    digest = hashlib.sha256(graph.read_bytes()).hexdigest()[:16]
    target = CACHE / f'{graph.stem}-{digest}-trt{version}-{arch}.engine'
    if target.is_file() and target.stat().st_size:
        return target

    base = Path(os.environ.get('FC100_JETSON_ROOT', '/usr/local/opt/uav-ard-mav'))
    trtexec = base / 'sdk/usr/src/tensorrt/bin/trtexec'
    CACHE.mkdir(parents=True, exist_ok=True)
    log = CACHE / 'trtexec.log'
    print(f'首次构建本机 FP16 引擎，可能需要十几分钟。构建日志 {log}', flush=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        staged = Path(temp) / target.name
        command = [str(trtexec), f'--onnx={graph}', f'--device={device}', '--fp16',
                   '--memPoolSize=workspace:2048', f'--saveEngine={staged}', '--warmUp=100', '--duration=1']
        with log.open('w') as output:
            proc = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
        if proc.returncode or not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError(f'TensorRT 构建失败，详见 {log}')
        staged.replace(target)
    return target


def plan_bytes(data):
    # trtexec produces raw plans, Ultralytics prepends length-prefixed JSON.
    length = int.from_bytes(data[:4], 'little')
    if 0 < length < len(data) - 4 and data[4:5] == b'{':
        meta = json.loads(data[4:4 + length])
        if (meta.get('task') != 'obb' or meta.get('names') != {'0': 'nacelle_roof'}
                or meta.get('imgsz') != [960, 960] or meta.get('args', {}).get('nms')):
            raise ValueError('需要本项目导出的单类 960×960 nacelle_roof OBB 模型')
        return data[4 + length:]
    return data


def load_locator(weights, device, confidence):
    import _jetson_obb as native

    path = Path(weights).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != '.engine':
        raise ValueError(f'请选择 .engine 文件：{path}')
    if not device.isdecimal():
        raise ValueError(f'不可用的 CUDA 设备编号：{device}')
    arch = native.select_device(int(device))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == BUNDLED_PLAN:
        path = local_engine(path.with_suffix('.onnx'), native.trt_version, arch, device)
        data = path.read_bytes()
    print(f'Jetson TensorRT {native.trt_version} ({arch}) 加载 {path}', flush=True)
    return native.RoofLocator(plan_bytes(data), confidence)
