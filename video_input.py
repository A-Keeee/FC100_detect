#!/usr/bin/env python3
"""从视频源读取图像，实时模式只保留最新帧。"""
from __future__ import annotations

import math
import shutil
import subprocess
from contextlib import closing, suppress
from threading import Condition, Event, Thread
from time import monotonic

import cv2


WINDOW = 'FC100 Hatch Stream'


def read_frames(source: int | str, live: bool, stop: Event, *, with_timestamp=False):
    capture = cv2.VideoCapture()
    try:
        if isinstance(source, str) and '://' in source:
            params = []
            for name in ('CAP_PROP_OPEN_TIMEOUT_MSEC', 'CAP_PROP_READ_TIMEOUT_MSEC'):
                if hasattr(cv2, name):
                    params.extend((getattr(cv2, name), 5000))
            opened = capture.open(source, cv2.CAP_FFMPEG, params)
        else:
            opened = capture.open(source)
        if not opened:
            raise RuntimeError('无法打开视频输入，请检查路径、设备或网络连接')

        frame_interval = None
        playback_start = None
        if not live:
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_interval = 1 / (fps if math.isfinite(fps) and fps > 0 else 30)

        frame_id = 0
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok or frame is None or not frame.size:
                if stop.is_set():
                    return
                if frame_id == 0:
                    raise RuntimeError('输入没有可解码的视频帧')
                if live:
                    raise RuntimeError('视频流已停止或无法继续读取')
                return
            if frame_interval is not None:
                # 录像按源帧率供帧，避免一次性读到片尾覆盖中间画面。
                if playback_start is None:
                    playback_start = monotonic()
                deadline = playback_start + frame_id * frame_interval
                if stop.wait(deadline - monotonic()):
                    return
            yield (frame_id, frame, monotonic()) if with_timestamp else (frame_id, frame)
            frame_id += 1
    finally:
        capture.release()


def latest_frames(source: int | str, *, live: bool, with_timestamp=False):
    """持续读取输入，只保留最新一帧供检测使用。"""
    return _latest(lambda stop: read_frames(source, live, stop, with_timestamp=with_timestamp),
                   join_timeout=1)


def latest_predictions(source, live, predict):
    """推理只读最新帧。帧号、图像、采集时间和机舱结果一起交给窗口检测。"""
    def infer(stop):
        with closing(latest_frames(source, live=live, with_timestamp=True)) as frames:
            for entry in frames:
                if stop.is_set():
                    return
                if entry is not None:
                    yield (*entry, predict(entry[1]))

    # 退出时等待当前推理完成，避免 TensorRT 上下文仍在使用时被释放。
    return _latest(infer, join_timeout=None)


def latest_detections(source, live, predict, finish, *, async_display=False):
    """默认主线程完成窗口识别和显示。可选择将窗口识别与显示重叠。"""
    def detect(stop):
        with closing(latest_predictions(source, live, predict)) as predictions:
            for entry in predictions:
                if stop.is_set():
                    return
                if entry is not None:
                    seq, frame, timestamp, roof = entry
                    yield seq, frame, timestamp, finish(frame, roof)
                elif not async_display:
                    yield None

    return _latest(detect, join_timeout=None) if async_display else detect(Event())


def _latest(producer, *, join_timeout):
    """单槽缓冲，消费者变慢时覆盖未取走的旧数据。"""
    changed = Condition()
    stop = Event()
    latest = None
    finished = False
    failure = None

    def capture_frames():
        nonlocal latest, finished, failure
        try:
            with closing(producer(stop)) as frames:
                for entry in frames:
                    with changed:
                        latest = entry
                        changed.notify()
        except Exception as exc:
            failure = exc
        finally:
            with changed:
                finished = True
                changed.notify()

    worker = Thread(target=capture_frames, daemon=True)
    worker.start()
    previous_id = -1
    try:
        while True:
            with changed:
                changed.wait_for(lambda: finished or (latest is not None and latest[0] != previous_id),
                                 timeout=0.05)
                if latest is not None and latest[0] != previous_id:
                    entry = latest
                    previous_id = entry[0]
                elif finished:
                    if failure is not None:
                        raise failure
                    return
                else:
                    entry = None  # 没有新帧时仍然处理窗口事件。
            yield entry
    finally:
        stop.set()
        # 由读取线程释放设备，避免 VideoCapture.read() 与 release() 并发。
        worker.join(timeout=join_timeout)


class Preview:
    """预览已标注的画面，缺少 OpenCV 图形后端时使用 FFplay。"""

    def __init__(self):
        self.ffplay = None
        self.window_open = False
        self.player = None
        self.size = None
        if hasattr(cv2, 'currentUIFramework'):
            has_gui = bool(cv2.currentUIFramework())
        else:
            # OpenCV 4.5 on Jetson has GTK but lacks currentUIFramework().
            gui = next((line.split(':', 1)[1].strip() for line in cv2.getBuildInformation().splitlines()
                        if line.strip().startswith('GUI:')), '')
            has_gui = gui not in ('', 'NONE', 'NO')
        if not has_gui:
            self.ffplay = shutil.which('ffplay')
            if self.ffplay is None:
                raise RuntimeError('当前 OpenCV 无图形后端，请安装 FFplay 或使用 --no-display / --output-video')

    def show(self, frame):
        if self.size is None:
            height, width = frame.shape[:2]
            scale = min(1, 1280 / width, 720 / height)
            self.size = (max(1, round(width * scale)), max(1, round(height * scale)))
            if self.ffplay is not None:
                width, height = self.size
                self.player = subprocess.Popen([
                    self.ffplay, '-hide_banner', '-loglevel', 'error', '-autoexit',
                    '-window_title', WINDOW, '-framedrop', '-sync', 'ext',
                    '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{width}x{height}',
                    '-framerate', '30', '-probesize', '32', '-i', 'pipe:0',
                ], stdin=subprocess.PIPE)
                print('使用 FFplay 预览，按 Q 或 Esc 退出', flush=True)
            else:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, *self.size)
                self.window_open = True

        if self.player is not None:
            preview_frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            # 用户关闭播放器时，下一次写入可能先于进程状态更新。
            with suppress(BrokenPipeError):
                self.player.stdin.write(memoryview(preview_frame).cast('B'))
        else:
            cv2.imshow(WINDOW, frame)

    def should_stop(self):
        if self.player is not None:
            status = self.player.poll()
            if status not in (None, 0):
                raise RuntimeError(f'FFplay 预览退出（退出码 {status}）')
            return status == 0
        if not self.window_open:
            return False
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q'), 27):
            return True
        try:
            visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            if visible >= 0:
                return visible == 0
            return cv2.getWindowImageRect(WINDOW)[2] <= 0
        except cv2.error:
            return True

    def close(self):
        if self.window_open:
            cv2.destroyAllWindows()
        if self.player is not None:
            with suppress(BrokenPipeError):
                self.player.stdin.close()
            try:
                self.player.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.wait()
