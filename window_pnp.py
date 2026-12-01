"""从大窗四角估计其中心相对于机体几何中心的位置。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml


class WindowPnP:
    def __init__(self, config_path):
        if not hasattr(cv2, 'solvePnP'):
            raise RuntimeError('当前 OpenCV 缺少 calib3d，请重新运行 tools/build_opencv.sh')
        path = Path(config_path).expanduser()
        try:
            config = yaml.safe_load(path.read_text(encoding='utf-8'))
            camera = config['camera']
            extrinsics = config['extrinsics']
            image_size = tuple(camera['image_size_wh'])
            self.K = np.asarray(camera['K'], dtype=np.float64)
            self.D = np.asarray(camera['D'], dtype=np.float64)
            side = float(config['target']['square_side_m'])
            origin_frd = np.asarray(extrinsics['camera_origin_body_frd_mm'], dtype=np.float64)
            self.camera_to_frd = np.asarray(extrinsics['camera_to_body_frd'], dtype=np.float64)
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            raise ValueError(f'PnP 配置格式不正确（{path}）：{error}') from error

        if len(image_size) != 2 or any(type(size) is not int or size <= 0 for size in image_size):
            raise ValueError('camera.image_size_wh 须为两个正整数 [宽, 高]')
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0 or not np.allclose(self.K[2], [0, 0, 1])):
            raise ValueError('camera.K 须为有效的 3×3 相机内参矩阵')
        if self.D.shape != (5,) or not np.isfinite(self.D).all():
            raise ValueError('camera.D 须为五个有限数 [k1, k2, p1, p2, k3]')
        if not np.isfinite(side) or side <= 0:
            raise ValueError('target.square_side_m 须为有限正数')
        if origin_frd.shape != (3,) or not np.isfinite(origin_frd).all():
            raise ValueError('camera_origin_body_frd_mm 须为三个有限数')
        rotation = self.camera_to_frd
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4, rtol=0)):
            raise ValueError('camera_to_body_frd 须为有效的 3×3 旋转矩阵')

        self.image_size_wh = image_size
        self.camera_origin_frd_m = origin_frd / 1000
        half = side / 2
        # 与布局检测器顺时针返回的四角一一对应，三维原点位于窗口中心。
        self.object_points = np.array([[-half, half, 0], [half, half, 0],
                                       [half, -half, 0], [-half, -half, 0]], dtype=np.float64)

    def estimate(self, corners_xy, image_size_wh):
        result = {'status': 'unavailable', 'reason': 'window_not_detected',
                  'xyz_body_frd_m': None, 'xyz_camera_m': None, 'reprojection_rmse_px': None}
        if corners_xy is None:
            return result
        if tuple(image_size_wh) != self.image_size_wh:
            return {**result, 'reason': 'image_size_mismatch'}

        corners = np.ascontiguousarray(corners_xy, dtype=np.float64)
        if (corners.shape != (4, 2) or not np.isfinite(corners).all()
                or not cv2.isContourConvex(corners.astype(np.float32))
                or cv2.contourArea(corners.astype(np.float32), oriented=True) <= 0):
            return {**result, 'reason': 'invalid_window_corners'}

        try:
            ok, rvec, tvec = cv2.solvePnP(self.object_points, corners, self.K, self.D,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                return {**result, 'reason': 'pnp_failed'}
            camera_xyz = tvec.ravel()
            rotation, _ = cv2.Rodrigues(rvec)
            if np.any(self.object_points @ rotation[2] + camera_xyz[2] <= 0):
                return {**result, 'reason': 'nonpositive_camera_depth'}
            projected, _ = cv2.projectPoints(self.object_points, rvec, tvec, self.K, self.D)
        except cv2.error:
            return {**result, 'reason': 'pnp_failed'}

        error = projected.reshape(4, 2) - corners
        rmse = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        if not np.isfinite(rmse):
            return {**result, 'reason': 'pnp_failed'}
        body_xyz = self.camera_to_frd @ camera_xyz + self.camera_origin_frd_m
        return {'status': 'ok', 'reason': 'ok', 'xyz_body_frd_m': body_xyz.tolist(),
                'xyz_camera_m': camera_xyz.tolist(), 'reprojection_rmse_px': rmse}
