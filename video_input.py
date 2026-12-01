#!/usr/bin/env python3
"""从视频源读取图像，实时模式只保留最新帧。"""
from __future__ import annotations

import math
from contextlib import closing
from threading import Condition, Event, Thread
from time import monotonic

import cv2



WINDOW = 'FC100 Hatch Stream'


def read_frames(source: int | str, live: bool, stop: Event):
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
            yield frame_id, frame
            frame_id += 1
    finally:
        capture.release()


def latest_frames(source: int | str, *, live: bool):
    """持续读取输入，只保留最新一帧供检测使用。"""
    changed = Condition()
    stop = Event()
    latest = None
    finished = False
    failure = None

    def capture_frames():
        nonlocal latest, finished, failure
        try:
            with closing(read_frames(source, live=live, stop=stop)) as frames:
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
        worker.join(timeout=1)


def should_stop() -> bool:
    if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q'), 27):
        return True
    try:
        visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
        if visible >= 0:
            return visible == 0
        return cv2.getWindowImageRect(WINDOW)[2] <= 0
    except cv2.error:
        return True
