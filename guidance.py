"""逐帧发布窗位姿，并根据近期窗检出选择何时提供方向参考。"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class Guidance:
    MAX_FRAME_AGE_S = .5
    MAX_PNP_RMSE_PX = 8.
    CENTER_DEADBAND_RATIO = .50
    WINDOW_HISTORY_FRAMES = 10
    WINDOW_CONFIRM_HITS = 3

    @staticmethod
    def supports(calibration):
        return (calibration is not None and calibration.target_mode == 'nacelle_region'
                and calibration.region_center_source == 'windows')

    def __init__(self, calibration):
        if not self.supports(calibration):
            raise ValueError('方向引导需要 target.mode=nacelle_region 和 region_center_source=windows')
        self.calibration = calibration
        self.last_seq = None
        self.last_capture = None
        self.stream_ok = False
        self.window_hits = deque()

    @classmethod
    def centering_geometry(cls, roof, principal_point):
        """返回 OBB 中心、到相机主点的距离、居中半径，均使用原图像素。"""
        corners = np.asarray(roof['corners_xy'], dtype=np.float64)
        short_side = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).min()
        center = corners.mean(axis=0)
        if short_side <= 0 or not np.isfinite(center).all():
            return None
        return center, np.linalg.norm(center - principal_point), cls.CENTER_DEADBAND_RATIO * short_side

    def _motion_hint(self, roof, image_size):
        if roof is None or image_size != self.calibration.image_size_wh:
            return None
        geometry = self.centering_geometry(roof, self.calibration.K[:2, 2])
        if geometry is None:
            return None
        center, offset_px, limit_px = geometry
        if offset_px <= limit_px:
            return [0., 0.]
        # 云台下视且航向对齐，差分视线只取方向，不使用相机安装平移。
        ray_xy = cv2.undistortPoints(center.reshape(1, 1, 2),
                                     self.calibration.K, self.calibration.D).ravel()
        horizontal = (self.calibration.camera_to_frd @ [*ray_xy, 0.])[:2]
        norm = np.linalg.norm(horizontal)
        if not np.isfinite(norm) or norm == 0:
            return None
        return (horizontal / norm).tolist()

    def _idle_packet(self, reason):
        return {
            'schema': 1, 'seq': self.last_seq, 'mono_ms': int(self.last_capture * 1000), 'stream_ok': False,
            'guidance_mode': 'unavailable', 'motion_hint_fr': None,
            'roof_detected': False, 'roof_conf': None, 'window_detected': False,
            'pnp_ok': False, 'pnp_reason': reason, 'xyz_body_frd_m': None,
            'xyz_camera_m': None, 'rmse_px': None,
        }

    def expire(self, now, *, force=False):
        if self.stream_ok and (force or now - self.last_capture > self.MAX_FRAME_AGE_S):
            self.stream_ok = False
            self.window_hits.clear()
            return self._idle_packet('stream_stopped' if force else 'frame_stale')
        return None

    def update(self, seq, captured_at, now, result, image_size):
        if self.last_seq is not None and (seq <= self.last_seq or captured_at < self.last_capture):
            return None
        if not self.stream_ok or captured_at - self.last_capture > self.MAX_FRAME_AGE_S:
            self.window_hits.clear()
        self.last_seq, self.last_capture = seq, captured_at
        self.stream_ok = 0 <= now - captured_at <= self.MAX_FRAME_AGE_S
        if not self.stream_ok:
            self.window_hits.clear()
            return self._idle_packet('frame_stale')

        roof, window, pnp = result['nacelle'], result['detection'], result['pnp']
        # 使用源帧号限定统计范围，实时取流跳过的帧不增加命中数。
        while self.window_hits and self.window_hits[0] <= seq - self.WINDOW_HISTORY_FRAMES:
            self.window_hits.popleft()
        if window is not None:
            self.window_hits.append(seq)
        window_confirmed = len(self.window_hits) >= self.WINDOW_CONFIRM_HITS
        xyz = np.asarray(pnp['xyz_body_frd_m'], dtype=np.float64)
        rmse = pnp.get('window_reprojection_rmse_px')
        valid = (window is not None and pnp['status'] == 'ok'
                 and pnp.get('target_center_source') == 'windows'
                 and xyz.shape == (3,) and np.isfinite(xyz).all() and xyz[2] > 0
                 and rmse is not None and 0 <= rmse <= self.MAX_PNP_RMSE_PX)
        direction = None if valid or window_confirmed else self._motion_hint(roof, image_size)
        mode = 'pnp' if valid else ('direction_only' if direction is not None else 'unavailable')
        reason = pnp['reason']
        if not valid and window_confirmed:
            reason = 'awaiting_current_window_pnp'
        elif not valid and pnp['status'] == 'ok':
            reason = 'window_pnp_quality'
        width, height = image_size
        return {
            'schema': 1, 'seq': seq, 'mono_ms': int(captured_at * 1000), 'stream_ok': True,
            'frame_w': width, 'frame_h': height,
            'guidance_mode': mode, 'motion_hint_fr': direction,
            'roof_detected': roof is not None, 'roof_conf': roof['confidence'] if roof is not None else None,
            'window_detected': window is not None, 'pnp_ok': valid, 'pnp_reason': reason,
            'xyz_body_frd_m': xyz.tolist() if valid else None,
            'xyz_camera_m': pnp['xyz_camera_m'] if valid else None,
            'rmse_px': rmse if valid else None,
        }
