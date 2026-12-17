#!/usr/bin/env python3
"""先定位风机机舱顶面，再在原图 ROI 内定位尾部大开口。"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import deque
from contextlib import closing, nullcontext
from pathlib import Path
from time import monotonic, perf_counter

import cv2
import numpy as np

import layout
import video_input
from guidance import Guidance


PROJECT = Path(__file__).resolve().parent
IMGSZ = 960
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def load_hatch(max_side=1600, *, backend='cpu'):
    if backend not in ('cpu', 'cuda'):
        raise ValueError(f'无效的布局后端：{backend}')
    cuda_pixels = layout.CudaCandidatePixels() if backend == 'cuda' else None
    factory = None
    if backend == 'cpu' and os.environ.get('FC100_BACKEND') == 'jetson' and os.getenv('FC100_FAST_LAYOUT', '1') == '1':
        try:
            from _jetson_layout import Search
            factory = Search
            threads = int(os.getenv('FC100_LAYOUT_THREADS', '8'))
        except ImportError as error:
            print(f'窗口扩展不可用，回退 Python 实现：{error}', file=sys.stderr)

    def detect(image, *, frame_shape=None, partial_only=False):
        search = layout.FrameSearch(factory, threads) if factory is not None else None
        retry_side = None
        if frame_shape is not None:
            # ROI 搜索失败时可用全图的采样比例重试，角点仍在原始像素中拟合。
            roi_side = max(image.shape[:2])
            frame_scale = min(1., max_side / max(frame_shape))
            comparable_side = max(32, round(roi_side * frame_scale))
            if comparable_side < min(roi_side, max_side):
                retry_side = comparable_side
        result, _, _ = layout.detect(image, max_side, cuda_pixels=cuda_pixels, retry_max_side=retry_side,
                                     partial_only=partial_only, search=search)
        if frame_shape is not None and result['detection'] is None:
            # 远距离窗的灰度可能被亮屋面抬高，只在已有机舱框内放宽灰度分割。
            retry, _, _ = layout.detect(image, max_side, cuda_pixels=cuda_pixels, retry_max_side=retry_side,
                                        partial_only=partial_only, gray_thresholds=layout.LOW_CONTRAST_THRESHOLDS,
                                        search=search)
            if retry['detection'] is not None:
                return {**retry, 'window_gray_max': layout.LOW_CONTRAST_THRESHOLDS[-1]}
        return result

    return detect


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'无法读取图片：{path}')
    return image


class RoofLocator:
    def __init__(self, weights, device='0', confidence=.25):
        import tensorrt  # 在 Ultralytics 加载引擎前检查依赖。
        import torch
        from ultralytics import YOLO
        from ultralytics.models.yolo.obb.predict import OBBPredictor

        weights = Path(weights).expanduser().resolve()
        if not weights.is_file() or weights.suffix.lower() != '.engine':
            raise ValueError(f'请选择由 export_engine.py 构建的本机 .engine 文件：{weights}')
        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch 未发现可用的 CUDA 设备')
        if cv2.cuda.getCudaEnabledDeviceCount() < 1 or not hasattr(cv2.cuda, 'resize'):
            raise RuntimeError(f'当前 OpenCV 缺少 CUDA resize：{cv2.__file__}。请用 ./run.sh 启动')
        if not device.isdecimal() or int(device) >= torch.cuda.device_count():
            raise ValueError(f'不可用的 CUDA 设备编号：{device}')
        torch_device = torch.device('cuda', int(device))
        torch.cuda.set_device(torch_device)

        class CudaOBBPredictor(OBBPredictor):
            def setup_model(self, model, verbose=True):
                super().setup_model(model, verbose)
                if (not self.model.engine or self.model.dynamic
                        or self.model.names != {0: 'nacelle_roof'}
                        or tuple(self.model.bindings['images'].shape) != (1, 3, IMGSZ, IMGSZ)):
                    raise ValueError('请选择本项目导出的单类 nacelle_roof、960×960 TensorRT 引擎')
                cv2.cuda.setDevice(self.device.index)
                self.gpu_input = cv2.cuda_GpuMat()
                self.gpu_scaled = cv2.cuda_GpuMat()
                self.cuda_resizes = 0

            def pre_transform(self, images):
                transformed = []
                for image in images:
                    height, width = image.shape[:2]
                    ratio = min(IMGSZ / height, IMGSZ / width)
                    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
                    if (width, height) != size:
                        self.gpu_input.upload(image)
                        self.gpu_scaled = cv2.cuda.resize(
                            self.gpu_input, size, dst=self.gpu_scaled, interpolation=cv2.INTER_LINEAR)
                        image = self.gpu_scaled.download()
                        self.cuda_resizes += 1
                    dw, dh = IMGSZ - size[0], IMGSZ - size[1]
                    left, top = dw // 2, dh // 2
                    transformed.append(cv2.copyMakeBorder(
                        image, top, dh - top, left, dw - left,
                        cv2.BORDER_CONSTANT, value=(114, 114, 114)))
                return transformed

        self.model = YOLO(str(weights), task='obb')
        self.options = dict(imgsz=IMGSZ, device=torch_device, conf=confidence, classes=[0], rect=False,
                            max_det=1, verbose=False, save=False, predictor=CudaOBBPredictor)
        self.last_speed = {}
        self.tensorrt_version = tensorrt.__version__
        self.opencv_version = cv2.__version__

    @property
    def cuda_resizes(self):
        return getattr(self.model.predictor, 'cuda_resizes', 0)

    def __call__(self, image):
        prediction = self.model.predict(image, **self.options)[0]
        self.last_speed = prediction.speed
        obb = prediction.obb
        if obb is None or len(obb) == 0:
            return None
        index = int(obb.conf.argmax().item())
        return obb.xyxyxyxy[index].cpu().numpy(), float(obb.conf[index].item())


def roi_bounds(points, image_shape, padding):
    height, width = image_shape[:2]
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return None
    lower, upper = points.min(axis=0), points.max(axis=0)
    extent = upper - lower
    if np.any(extent < 2) or abs(cv2.contourArea(points.astype(np.float32))) < 4:
        return None
    limit = [width, height]
    x1, y1 = np.clip(np.floor(lower - extent * padding), 0, limit).astype(int).tolist()
    x2, y2 = np.clip(np.ceil(upper + extent * padding) + 1, 0, limit).astype(int).tolist()
    if min(x2 - x1, y2 - y1) < 2:
        return None
    return x1, y1, x2, y2


def detect_frame(image, locate_roof, detect_hatch, padding=.10):
    """返回机舱框、ROI 和窗口结果，所有位置均为原图像素。"""
    return detect_from_roof(image, locate_roof(image), detect_hatch, padding)


def detect_from_roof(image, roof, detect_hatch, padding):
    result = {'status': 'not_detected', 'reason': 'nacelle_not_detected',
              'nacelle': None, 'roi_xywh': None, 'detection': None}
    bounds = None
    if roof is not None:
        points, confidence = roof
        points = np.asarray(points, dtype=np.float64)
        bounds = roi_bounds(points, image.shape, padding)
        if bounds is None:
            result['reason'] = 'invalid_nacelle_roi'
        else:
            result['nacelle'] = {'corners_xy': points.round(2).tolist(), 'confidence': round(confidence, 6)}
    if bounds is None:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = 0, 0, width, height
        hatch = detect_hatch(image, partial_only=True)
    else:
        x1, y1, x2, y2 = bounds
        hatch = detect_hatch(image[y1:y2, x1:x2], frame_shape=image.shape[:2])
    result['roi_xywh'] = [x1, y1, x2 - x1, y2 - y1]
    result['status'] = hatch['status']
    if bounds is not None or hatch['status'] == 'detected':
        result['reason'] = hatch.get('reason', 'ok')
    else:
        result['window_search_reason'] = hatch['reason']
    if 'search_max_side' in hatch:
        result['window_retry_max_side'] = hatch['search_max_side']
    if 'window_gray_max' in hatch:
        result['window_gray_max'] = hatch['window_gray_max']
    if hatch['detection'] is None:
        return result

    detection = hatch['detection'].copy()
    origin = np.array([x1, y1])
    for field in ('corners_xy', 'center_xy', 'support_window_boxes',
                  'rectangle_small_centers_xy', 'rectangle_center_xy'):
        if field in detection:
            detection[field] = (np.asarray(detection[field]) + origin).round(2).tolist()
    x, y, width, height = detection['bbox_xywh']
    detection['bbox_xywh'] = [x + x1, y + y1, width, height]
    result['detection'] = detection
    return result


class FrameDetector:
    """在同一个推理线程内复用，输入原始 H×W×3 uint8 BGR 图像。"""

    def __init__(self, weights, *, device='0', confidence=.25, roi_padding=.10, max_side=1600,
                 layout_backend='cpu', pnp_config=None):
        self.pnp = None
        if pnp_config is not None:
            from window_pnp import TargetPnP

            self.pnp = TargetPnP(pnp_config)
        self.jetson = os.environ.get('FC100_BACKEND') == 'jetson'
        if self.jetson:
            from jetson_backend import load_locator
            self.locate = load_locator(weights, device, confidence)
        else:
            self.locate = RoofLocator(weights, device, confidence)
        self.hatch = load_hatch(max_side, backend=layout_backend)
        self.roi_padding = roi_padding
        self.last_timing_ms = {}

    def detect(self, frame_bgr):
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8
                or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or not frame_bgr.size):
            raise ValueError('输入须为非空 H×W×3 uint8 BGR 图像')
        result, self.last_timing_ms = self.finish(frame_bgr, self.predict_roof(frame_bgr))
        return result

    def predict_roof(self, frame_bgr):
        start = perf_counter()
        roof = self.locate(frame_bgr)
        return roof, self.locate.last_speed.copy(), (perf_counter() - start) * 1000

    def finish(self, frame_bgr, prediction):
        roof, timings, roof_ms = prediction
        start = perf_counter()
        result = detect_from_roof(frame_bgr, roof, self.hatch, self.roi_padding)
        layout_done = perf_counter()
        if self.pnp is not None:
            window = result['detection']
            window_corners = window['corners_xy'] if window is not None else None
            image_size = frame_bgr.shape[1::-1]
            if self.pnp.target_mode == 'nacelle_region':
                roof = result['nacelle']
                corners = roof['corners_xy'] if roof is not None else None
                center = window['rectangle_center_xy'] if window is not None else None
                result['pnp'] = self.pnp.estimate(corners, image_size, window_corners_xy=window_corners,
                                                  target_center_xy=center)
            else:
                result['pnp'] = self.pnp.estimate(window_corners, image_size)
        end = perf_counter()
        timing_ms = {name: round(value, 3) for name, value in timings.items()}
        timing_ms.update(layout=round((layout_done - start) * 1000, 3),
                         pnp=round((end - layout_done) * 1000, 3),
                         total=round(roof_ms + (end - start) * 1000, 3))
        return result, timing_ms


def format_xyz(xyz):
    x, y, z = xyz
    return f'X {x:+.2f}   Y {y:+.2f}   Z {z:+.2f}'


class ProcessingFPS:
    """按最近约一秒实际完成的帧数计速，跳过的源帧不计入。"""

    def __init__(self):
        self.times = deque([perf_counter()])

    def tick(self):
        now = perf_counter()
        self.times.append(now)
        while len(self.times) > 2 and self.times[1] <= now - 1:
            self.times.popleft()
        elapsed = now - self.times[0]
        return (len(self.times) - 1) / elapsed if elapsed > 0 else 0.


def annotate(image, result, *, principal_point=None, fps=None, inplace=False):
    overlay = image if inplace else image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 650))
    guidance_mode = result.get('guidance_mode')
    direction_color = (0, 230, 255)
    centering = None
    if result['nacelle']:
        points = np.rint(result['nacelle']['corners_xy']).astype(np.int32)
        cv2.polylines(overlay, [points], True, (0, 0, 255), thickness, cv2.LINE_AA)
        if guidance_mode == 'direction_only' and principal_point is not None:
            centering = Guidance.centering_geometry(result['nacelle'], principal_point)
        if centering is not None:
            center, offset_px, limit_px = centering
            origin = tuple(np.rint(principal_point).astype(int))
            target = tuple(np.rint(center).astype(int))
            if offset_px > limit_px:
                tip = min(.35, 10 * thickness / max(1., math.dist(origin, target)))
                for color, weight in (((22, 22, 22), thickness + 4), (direction_color, thickness)):
                    cv2.arrowedLine(overlay, origin, target, color, weight, cv2.LINE_AA, tipLength=tip)
                cv2.circle(overlay, target, thickness + 2, direction_color, cv2.FILLED, cv2.LINE_AA)
            else:
                direction_color = (80, 235, 90)
            radius = max(1, round(limit_px))
            cv2.circle(overlay, origin, radius, (22, 22, 22), thickness + 3, cv2.LINE_AA)
            cv2.circle(overlay, origin, radius, direction_color, thickness, cv2.LINE_AA)
            cv2.drawMarker(overlay, origin, direction_color, cv2.MARKER_CROSS,
                           7 * thickness, thickness, cv2.LINE_AA)
    if result['detection']:
        points = np.rint(result['detection']['corners_xy']).astype(np.int32)
        cv2.polylines(overlay, [points], True, (0, 230, 255), max(1, thickness - 1), cv2.LINE_AA)
        for point in points:
            cv2.circle(overlay, tuple(point), thickness, (0, 230, 255), -1, cv2.LINE_AA)
    pnp = result.get('pnp')
    height, width = overlay.shape[:2]
    scale = max(.35, min(width / 1400, height / 770))
    font = cv2.FONT_HERSHEY_SIMPLEX
    weight = max(1, round(scale * 2))
    padding = max(4, round(scale * 10))
    line_height = round(scale * 34)
    if pnp is not None:
        rectangle_target = pnp.get('target_center_source') == 'windows'
        center = pnp.get('target_center_xy')
        if center is not None and guidance_mode in (None, 'pnp'):
            point = tuple(round(value) for value in center)
            marker = cv2.MARKER_TILTED_CROSS if rectangle_target else cv2.MARKER_CROSS
            cv2.drawMarker(overlay, point, (0, 255, 0), marker, 8 * thickness, thickness, cv2.LINE_AA)
        rows = [('BODY FRD (m)', (245, 245, 245))]
        hatch_xyz = pnp.get('window_xyz_body_frd_m')
        target_xyz = pnp['xyz_body_frd_m']
        if hatch_xyz is not None:
            rows.append((f'HATCH   {format_xyz(hatch_xyz)}', (0, 230, 255)))
        if target_xyz is not None:
            if pnp.get('target') == 'nacelle_region':
                label = 'TARGET' if rectangle_target else 'CROSS'
                rows.append((f'{label}   {format_xyz(target_xyz)}', (0, 255, 0)))
            else:
                rows.append((format_xyz(target_xyz), (245, 245, 245)))
        elif guidance_mode == 'direction_only':
            forward, right = result['motion_hint_fr']
            label = f'DIRECTION   F {forward:+.2f}   R {right:+.2f}' if forward or right else 'CENTERED'
            rows = [(label, direction_color)]
            if centering is not None:
                rows.append((f'OFFSET {offset_px:.1f} px   LIMIT {limit_px:.1f} px', (245, 245, 245)))
        else:
            detail = {'window_not_detected': 'Window not detected',
                      'awaiting_current_window_pnp': 'Window confirmed, waiting for PnP',
                      'frame_stale': 'Frame stale',
                      'rectangle_center_unavailable': 'Window rectangle unavailable',
                      'nacelle_not_detected': 'Nacelle not detected',
                      'nacelle_at_image_boundary': 'Nacelle at image boundary',
                      'tail_direction_unavailable': 'Tail direction unavailable',
                      'image_size_mismatch': 'Calibration size mismatch'}.get(pnp['reason'], 'PnP unavailable')
            rows.append((detail, (245, 245, 245)))
        text_width = max(cv2.getTextSize(line, font, scale, weight)[0][0] for line, _ in rows)
        cv2.rectangle(overlay, (padding, padding), (3 * padding + text_width, 3 * padding + len(rows) * line_height),
                      (26, 24, 22), cv2.FILLED)
        for row, (line, color) in enumerate(rows, start=1):
            cv2.putText(overlay, line, (2 * padding, 2 * padding + row * line_height),
                        font, scale, color, weight, cv2.LINE_AA)
    if fps is not None:
        label = f'FPS: {fps:.1f}'
        text_width = cv2.getTextSize(label, font, scale, weight)[0][0]
        x = width - 2 * padding - text_width
        cv2.rectangle(overlay, (x - padding, padding), (width - padding, 3 * padding + line_height),
                      (26, 24, 22), cv2.FILLED)
        cv2.putText(overlay, label, (x, padding + line_height), font, scale,
                    (0, 255, 0), weight, cv2.LINE_AA)
    return overlay


def record_frame(frame_id, frame, detector, log, image_name=None, *, guidance=None,
                 captured_at=None, publish=None, realtime=False, log_guidance=True, completed=None):
    if completed is None:
        result = detector.detect(frame)
    else:
        result, detector.last_timing_ms = completed
    image_size = frame.shape[1::-1]
    record = {'frame_id': frame_id, 'image_size_wh': list(image_size),
              'method': 'layout', **result, 'timing_ms': detector.last_timing_ms}
    if image_name is not None:
        record['source_image'] = image_name
    display_record = record
    if guidance is not None:
        packet = guidance.update(frame_id, captured_at, monotonic() if realtime else captured_at,
                                 result, image_size)
        if packet is None:
            return None
        display_record = {**record, **packet}
        if not packet['pnp_ok']:
            pnp = dict(result['pnp'], status='unavailable', reason=packet['pnp_reason'])
            for field in ('xyz_body_frd_m', 'xyz_camera_m', 'window_xyz_body_frd_m',
                          'window_xyz_camera_m', 'reprojection_rmse_px', 'window_reprojection_rmse_px'):
                if field in pnp:
                    pnp[field] = None
            display_record['pnp'] = pnp
        if publish is not None:
            publish(packet)
    if log is not None:
        log.write(json.dumps(display_record if log_guidance else record,
                             ensure_ascii=False, allow_nan=False) + '\n')
    return display_record


def run_images(images, detector, args, log):
    if args.output_dir is None:
        runs = PROJECT / 'runs'
        runs.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='predict-', dir=runs))
    else:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(images):
        frame = read_image(path)
        result = record_frame(index, frame, detector, log, str(path))
        ok, encoded = cv2.imencode('.png', annotate(frame, result))
        if not ok:
            raise RuntimeError(f'无法编码结果：{path}')
        target = output / f'{path.name}.annotated.png'
        with target.open('xb') as file:
            file.write(encoded.tobytes())
        print(f'{target}  机舱={result["nacelle"] is not None}  窗口={result["status"]}')
        if 'pnp' in result:
            print(json.dumps({'pnp': result['pnp']}, ensure_ascii=False, allow_nan=False))


def run_stream(source, live, detector, args, log, *, guidance=None, publish=None):
    count = roofs = windows = poses = 0
    stale = 0
    timings = deque(maxlen=10000)
    preview = None if args.no_display else video_input.Preview()
    rate = ProcessingFPS()
    principal_point = guidance.calibration.K[:2, 2] if guidance is not None else None
    start = perf_counter()
    try:
        pipeline = detector.jetson and os.getenv('FC100_PIPELINE', '1') == '1'
        if pipeline:
            stream = video_input.latest_detections(source, live, detector.predict_roof, detector.finish,
                                                   async_display=os.getenv('FC100_ASYNC_DISPLAY') == '1')
        else:
            stream = video_input.latest_frames(source, live=live, with_timestamp=True)
        with closing(stream) as frames:
            for entry in frames:
                if entry is not None:
                    frame_id, frame, captured_at = entry[:3]
                    result = record_frame(frame_id, frame, detector, log, guidance=guidance,
                                          captured_at=captured_at, publish=publish, realtime=True,
                                          completed=entry[3] if pipeline else None,
                                          log_guidance=args.guidance or publish is not None)
                    if result is None:
                        continue
                    count += 1
                    roofs += result['nacelle'] is not None
                    windows += result['status'] == 'detected'
                    poses += result.get('pnp_ok', result.get('pnp', {}).get('status') == 'ok')
                    stale += result.get('pnp_reason') == 'frame_stale'
                    ready = monotonic()
                    if preview is not None:
                        # VideoCapture.read() gives this stage its own frame after detection.
                        preview.show(annotate(frame, result, principal_point=principal_point,
                                              fps=rate.tick(), inplace=True))
                elif guidance is not None:
                    expired = guidance.expire(monotonic())
                    if expired is not None:
                        if publish is not None:
                            publish(expired)
                        if preview is not None:
                            blank = np.zeros_like(frame)
                            cv2.putText(blank, 'Frame stale', (25, 55), cv2.FONT_HERSHEY_SIMPLEX,
                                        1., (245, 245, 245), 2, cv2.LINE_AA)
                            preview.show(blank)
                stopped = preview is not None and preview.should_stop()
                if entry is not None:
                    end = monotonic()
                    ms = detector.last_timing_ms
                    timings.append((ms['inference'], ms['layout'], ms['pnp'], ms['total'],
                                    (end - ready) * 1000, (end - captured_at) * 1000))
                if stopped:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if guidance is not None and publish is not None:
            expired = guidance.expire(monotonic(), force=True)
            if expired is not None:
                publish(expired)
        if preview is not None:
            preview.close()
    elapsed = perf_counter() - start
    pnp_summary = f'，有效 PnP {poses} 帧' if detector.pnp is not None else ''
    print(f'处理 {count} 帧，机舱检出 {roofs} 帧，窗口检出 {windows} 帧{pnp_summary}')
    if timings:
        print(f'播放 {elapsed:.2f} 秒，实际处理 {count / elapsed:.2f} FPS，过期 {stale} 帧')
        labels = ('推理', '窗口', 'PnP', '整帧检测', '预览', '采集至显示')
        stats = np.asarray(timings)
        print(f'最近 {len(stats)} 帧平均/P95 (ms)：' + '，'.join(
            f'{name} {avg:.2f}/{p95:.2f}' for name, avg, p95 in
            zip(labels, stats.mean(axis=0), np.percentile(stats, 95, axis=0))))


def export_video(source, target, detector, log, *, guidance=None, log_guidance=True):
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('保存 MP4 需要 FFmpeg')
    if target.exists():
        raise FileExistsError(f'输出视频已存在：{target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(source)
    count = roofs = windows = 0
    principal_point = guidance.calibration.K[:2, 2] if guidance is not None else None
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f'没有读到视频帧：{source}')
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 30
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        expected = f'/{round(total)}' if math.isfinite(total) and total > 0 else ''
        with tempfile.TemporaryDirectory(prefix='.fc100-video-', dir=target.parent) as directory:
            interim = Path(directory) / target.name
            command = [
                ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-video_size', f'{width}x{height}',
                '-framerate', f'{fps:.12g}', '-i', 'pipe:0', '-i', source,
                '-map', '0:v:0', '-map', '1:a:0?', '-c:a', 'aac',
                '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p',
                '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '19',
                '-movflags', '+faststart', str(interim),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                assert encoder.stdin is not None
                with encoder.stdin as pipe:
                    rate = ProcessingFPS()
                    while ok and frame is not None:
                        if frame.shape[:2] != (height, width):
                            raise RuntimeError('输入视频中途改变了分辨率')
                        result = record_frame(count, frame, detector, log, guidance=guidance,
                                              captured_at=count / fps, log_guidance=log_guidance)
                        overlay = annotate(frame, result, principal_point=principal_point, fps=rate.tick())
                        pipe.write(memoryview(overlay).cast('B'))
                        count += 1
                        roofs += result['nacelle'] is not None
                        windows += result['status'] == 'detected'
                        if count % 300 == 0:
                            print(f'已处理 {count}{expected} 帧', flush=True)
                        ok, frame = capture.read()
                if encoder.wait() != 0:
                    raise RuntimeError('FFmpeg 视频编码失败')
            # 完整编码后才发布文件，且不覆盖已经存在的结果。
            os.link(interim, target)
    finally:
        capture.release()
    print(f'已保存 {target}，共 {count} 帧，机舱检出 {roofs} 帧，窗口检出 {windows} 帧')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='本机生成的 TensorRT .engine')
    parser.add_argument('--input', required=True, help='图片、图片目录、视频、摄像头编号或视频流 URL')
    parser.add_argument('--device', default='0')
    parser.add_argument('--conf', type=float, default=.25, help='YOLO 机舱顶面检测置信度阈值（默认 0.25）')
    parser.add_argument('--roi-padding', type=float, default=.10)
    parser.add_argument('--max-side', type=int, default=1600, help='窗口算法候选搜索最长边')
    parser.add_argument('--layout-backend', choices=('cpu', 'cuda'), default='cpu',
                        help='窗口候选图像运算的后端，轮廓和几何拟合使用 CPU')
    parser.add_argument('--pnp-config', type=Path, help='读取相机与目标配置，启用三维定位')
    parser.add_argument('--guidance', action='store_true', help='视频逐帧输出有效窗 PnP，按最近 10 帧检出情况提供方向参考')
    parser.add_argument('--guidance-udp', metavar='HOST:PORT',
                        help='实时发送方向/PnP JSON，启用 --guidance')
    parser.add_argument('--output-dir', type=Path, help='标注图片输出目录')
    parser.add_argument('--output-video', type=Path, help='逐帧处理本地录像并保存标注 MP4')
    parser.add_argument('--jsonl', type=Path, help='每个已处理帧的结果，文件须尚不存在')
    parser.add_argument('--no-display', action='store_true', help='关闭视频预览')
    args = parser.parse_args()
    if args.max_side < 512:
        parser.error('max-side 须至少为 512')
    if not 0 < args.conf <= 1 or not 0 <= args.roi_padding <= 1:
        parser.error('conf 须在 (0, 1]，roi-padding 须在 [0, 1]')

    images, live, source = [], True, args.input
    if source.isdecimal():
        source = int(source)
    elif '://' not in source:
        path = Path(source).expanduser().resolve()
        if path.is_dir():
            images = [p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if not images:
                parser.error(f'目录内没有支持的图片：{path}')
        elif path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images = [path]
        elif path.is_char_device() or path.is_file():
            source, live = str(path), path.is_char_device()
        else:
            parser.error(f'找不到输入：{path}')
    output_video = args.output_video.expanduser().resolve() if args.output_video is not None else None
    guidance_enabled = args.guidance or args.guidance_udp is not None
    if guidance_enabled and (images or args.pnp_config is None):
        parser.error('方向引导需要视频输入和 --pnp-config')
    if args.guidance_udp is not None:
        host, _, port = args.guidance_udp.rpartition(':')
        if output_video is not None or not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
            parser.error('--guidance-udp 需要 IPv4 HOST:PORT 和实时处理模式')
    if output_video is not None:
        if images or live:
            parser.error('--output-video 用于本地视频文件')
        if output_video.suffix.lower() != '.mp4' or output_video.exists():
            parser.error('--output-video 须指定尚不存在的 MP4 路径')
    if not images:
        if args.output_dir is not None:
            parser.error('--output-dir 用于图片，视频可使用 --output-video')
        if output_video is None and not args.no_display and sys.platform.startswith('linux') and not (
            os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
        ):
            parser.error('当前没有图形会话，请使用 --no-display')

    try:
        start = perf_counter()
        detector = FrameDetector(args.weights, device=args.device, confidence=args.conf,
                                 roi_padding=args.roi_padding, max_side=args.max_side,
                                 layout_backend=args.layout_backend, pnp_config=args.pnp_config)
        show_guidance = (not images and (not args.no_display or output_video is not None)
                         and Guidance.supports(detector.pnp))
        guidance = Guidance(detector.pnp) if guidance_enabled or show_guidance else None
        if args.jsonl is not None:
            path = args.jsonl.expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                log_context = path.open('x', encoding='utf-8', buffering=1)
            except FileExistsError as error:
                raise FileExistsError(f'JSONL 已存在，请给 --jsonl 指定新文件名：{path}') from error
        else:
            log_context = nullcontext()
        with log_context as log:
            if images:
                run_images(images, detector, args, log)
            elif output_video is not None:
                export_video(source, output_video, detector, log, guidance=guidance, log_guidance=args.guidance)
            elif args.guidance_udp is not None:
                destination = (socket.gethostbyname(host), int(port))
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                    sender.setblocking(False)

                    def publish(packet):
                        try:
                            sender.sendto(json.dumps(packet, allow_nan=False).encode(), destination)
                        except BlockingIOError:
                            pass  # 实时输出保留下一帧，不为旧包排队。

                    run_stream(source, live, detector, args, log, guidance=guidance, publish=publish)
            else:
                run_stream(source, live, detector, args, log, guidance=guidance)
        print(f'OpenCV {detector.locate.opencv_version} CUDA resize {detector.locate.cuda_resizes} 次，'
              f'TensorRT {detector.locate.tensorrt_version}，布局后端 {args.layout_backend}，'
              f'总耗时 {perf_counter() - start:.2f} 秒')
    except (OSError, ImportError, RuntimeError, ValueError, cv2.error) as error:
        print(f'运行失败：{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
