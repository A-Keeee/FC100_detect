#!/usr/bin/env python3
"""为当前 NVIDIA GPU 导出 FC100 OBB TensorRT 引擎及 ONNX。"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path


def export(weights: Path, output: Path, precision: str, workspace: float):
    import onnx
    import tensorrt
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError('当前 Python 的 PyTorch 未发现可用的 CUDA GPU')
    if not weights.is_file() or weights.suffix.lower() != '.pt':
        raise ValueError(f'请选择本项目训练得到的 .pt 权重：{weights}')

    graph = output.with_suffix('.onnx')
    for target in (output, graph):
        if target.exists():
            raise FileExistsError(f'请选择尚不存在的输出文件名：{target}')
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f'构建环境 {torch.cuda.get_device_name(0)}，TensorRT {tensorrt.__version__}，{precision}', flush=True)

    with tempfile.TemporaryDirectory(prefix='.fc100-engine-', dir=output.parent) as directory:
        staged = Path(directory) / 'nacelle_roof.pt'
        shutil.copyfile(weights, staged)
        model = YOLO(str(staged))
        if model.task != 'obb' or model.names != {0: 'nacelle_roof'}:
            raise ValueError('请选择本项目训练得到的单类 nacelle_roof OBB 权重')

        engine = Path(model.export(format='engine', imgsz=960, batch=1, device=0,
                                   half=precision == 'fp16', dynamic=False, nms=False,
                                   simplify=False, opset=17, workspace=workspace))
        staged_graph = staged.with_suffix('.onnx')
        onnx.checker.check_model(str(staged_graph))
        os.link(staged_graph, graph)
        try:
            os.link(engine, output)
        except OSError:
            graph.unlink()
            raise

    print(f'引擎 {output}\nONNX {graph}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parent / 'models' / 'best.pt')
    parser.add_argument('--output', type=Path, required=True, help='新的 .engine 文件')
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--workspace', type=float, default=2., help='TensorRT 工作空间上限，单位 GiB')
    args = parser.parse_args()
    if args.output.suffix != '.engine' or not 0 < args.workspace < float('inf'):
        parser.error('output 须为 .engine，workspace 须为有限正数')
    try:
        export(args.weights.expanduser().resolve(), args.output.expanduser().resolve(),
               args.precision, args.workspace)
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        print(f'导出失败：{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
