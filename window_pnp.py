"""估计机舱指定区域或大窗中心在相机和机体 FRD 中的位置。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml


class TargetPnP:
    def __init__(self, config_path):
        if not hasattr(cv2, 'solvePnP'):
            raise RuntimeError('当前 OpenCV 缺少 calib3d，请重新运行 tools/build_opencv.sh')
        path = Path(config_path).expanduser()
        try:
            config = yaml.safe_load(path.read_text(encoding='utf-8'))
            camera = config['camera']
            target = config['target']
            if not isinstance(target, dict):
                raise ValueError('target 须为 YAML 映射')
            extrinsics = config['extrinsics']
            image_size = tuple(camera['image_size_wh'])
            self.K = np.asarray(camera['K'], dtype=np.float64)
            self.D = np.asarray(camera['D'], dtype=np.float64)
            self.target_mode = target.get('mode', 'window')
            self.region_center_source = target.get('region_center_source', 'roof_obb')
            side = float(target['square_side_m'])
            if self.target_mode == 'nacelle_region':
                if self.region_center_source == 'roof_obb':
                    size = np.array([target['nacelle_length_m'], target['nacelle_width_m']], dtype=np.float64)
                    center_uv = np.asarray(target['region_center_uv'], dtype=np.float64)
                elif self.region_center_source != 'windows':
                    raise ValueError('target.region_center_source 须为 windows 或 roof_obb')
            elif self.target_mode != 'window':
                raise ValueError('target.mode 须为 nacelle_region 或 window')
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
        # 与布局检测器顺时针返回的四角对应，三维原点位于窗口中心。
        self.window_object_points = np.array([[-half, half, 0], [half, half, 0],
                                              [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        if self.target_mode == 'nacelle_region' and self.region_center_source == 'roof_obb':
            if size.shape != (2,) or not np.isfinite(size).all() or not 0 < size[1] < size[0]:
                raise ValueError('机舱尺寸须为有限正数，且 nacelle_length_m 大于 nacelle_width_m')
            if center_uv.shape != (2,) or not np.all((0 <= center_uv) & (center_uv <= 1)):
                raise ValueError('target.region_center_uv 须为两个 [0, 1] 内的比例')
            half_length, half_width = size / 2
            # 原点在顶面中心，+X 指向尾部，+Y 指向沿 +X 方向看过去的右侧。
            self.roof_object_xy = np.array([[-half_length, -half_width], [half_length, -half_width],
                                            [half_length, half_width], [-half_length, half_width]])
            self.region_offset_m = (center_uv - .5) * size

    def estimate(self, corners_xy, image_size_wh, *, window_corners_xy=None, target_center_xy=None):
        region = self.target_mode == 'nacelle_region'
        result = {'status': 'unavailable', 'reason': 'nacelle_not_detected' if region else 'window_not_detected',
                  'xyz_body_frd_m': None, 'xyz_camera_m': None, 'reprojection_rmse_px': None}
        if region:
            result.update(target='nacelle_region', target_center_xy=None,
                          window_xyz_camera_m=None, window_xyz_body_frd_m=None,
                          window_reprojection_rmse_px=None)
            if self.region_center_source == 'windows':
                return self._estimate_window_rectangle(window_corners_xy, target_center_xy, image_size_wh, result)
        if corners_xy is None:
            return result
        if tuple(image_size_wh) != self.image_size_wh:
            return {**result, 'reason': 'image_size_mismatch'}
        if not region:
            return self._estimate_window(corners_xy, result)

        corners = np.ascontiguousarray(corners_xy, dtype=np.float64)
        contour = corners.astype(np.float32)
        if (corners.shape != (4, 2) or not np.isfinite(contour).all() or not cv2.isContourConvex(contour)):
            return {**result, 'reason': 'invalid_nacelle_corners'}
        if np.any((corners <= 0) | (corners >= np.asarray(image_size_wh) - 1)):
            return {**result, 'reason': 'nacelle_at_image_boundary'}
        if cv2.contourArea(contour, oriented=True) < 0:
            corners = corners[::-1].copy()
        if window_corners_xy is None:
            return {**result, 'reason': 'window_not_detected'}
        window_corners = np.ascontiguousarray(window_corners_xy, dtype=np.float64)
        window_pose = self._estimate_window(window_corners, result)
        if window_pose['status'] != 'ok':
            return window_pose
        return self._estimate_region(corners, window_corners.mean(axis=0), window_pose, result)

    def _estimate_window_rectangle(self, window_corners_xy, target_center_xy, image_size_wh, result):
        result['target_center_source'] = 'windows'
        center = np.asarray(target_center_xy, dtype=np.float64)
        if (center.shape == (2,) and np.isfinite(center).all()
                and np.all((0 <= center) & (center < np.asarray(image_size_wh)))):
            result['target_center_xy'] = center.tolist()
        if tuple(image_size_wh) != self.image_size_wh:
            return {**result, 'reason': 'image_size_mismatch'}
        if window_corners_xy is None:
            return {**result, 'reason': 'window_not_detected'}
        window_pose = self._estimate_window(window_corners_xy, result)
        if window_pose['status'] != 'ok':
            return window_pose
        window_xyz = window_pose['xyz_camera_m']
        result.update(window_xyz_camera_m=window_xyz, window_xyz_body_frd_m=window_pose['xyz_body_frd_m'],
                      window_reprojection_rmse_px=window_pose['reprojection_rmse_px'])
        if result['target_center_xy'] is None:
            return {**result, 'reason': 'rectangle_center_unavailable'}
        try:
            normalized = cv2.undistortPoints(center.reshape(1, 1, 2), self.K, self.D).ravel()
        except cv2.error:
            return {**result, 'reason': 'pnp_failed'}
        # 将目标像素的视线投到经过大窗中心的等深平面。
        camera_xyz = np.array([normalized[0] * window_xyz[2], normalized[1] * window_xyz[2], window_xyz[2]])
        return self._with_pose(result, camera_xyz)

    def _estimate_window(self, corners_xy, result):
        corners = np.ascontiguousarray(corners_xy, dtype=np.float64)
        contour = corners.astype(np.float32)
        if (corners.shape != (4, 2) or not np.isfinite(contour).all() or not cv2.isContourConvex(contour)
                or cv2.contourArea(contour, oriented=True) <= 0):
            return {**result, 'reason': 'invalid_window_corners'}

        try:
            ok, rvec, tvec = cv2.solvePnP(self.window_object_points, corners, self.K, self.D,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                return {**result, 'reason': 'pnp_failed'}
            camera_xyz = tvec.ravel()
            rotation, _ = cv2.Rodrigues(rvec)
            if np.any(self.window_object_points @ rotation[2] + camera_xyz[2] <= 0):
                return {**result, 'reason': 'nonpositive_camera_depth'}
            projected, _ = cv2.projectPoints(self.window_object_points, rvec, tvec, self.K, self.D)
        except cv2.error:
            return {**result, 'reason': 'pnp_failed'}

        return self._with_pose(result, camera_xyz, projected.reshape(4, 2) - corners)

    def _estimate_region(self, corners, tail_xy, window_pose, result):
        try:
            normalized = cv2.undistortPoints(corners, self.K, self.D).reshape(4, 2)
            center = normalized.mean(axis=0)
            edges = np.roll(normalized, -1, axis=0) - normalized
            lengths = np.linalg.norm(edges, axis=1)
            # 先找到一对长边，再用尾窗判定 +X，消除 OBB 的 180° 歧义。
            if lengths[1] + lengths[3] > lengths[0] + lengths[2]:
                normalized = np.roll(normalized, -1, axis=0)
                corners = np.roll(corners, -1, axis=0)
            if np.any(self.region_offset_m):
                if cv2.pointPolygonTest(corners.astype(np.float32), tuple(tail_xy), False) < 0:
                    return {**result, 'reason': 'tail_direction_unavailable'}
                tail = cv2.undistortPoints(tail_xy.reshape(1, 1, 2), self.K, self.D).ravel()
                long_edge = ((normalized[1] - normalized[0]) + (normalized[2] - normalized[3])) / 2
                along = (tail - center) @ long_edge
                # 窗口靠近长轴的中点时无法可靠区分两端。
                if not np.isfinite(along) or abs(along) <= .05 * (long_edge @ long_edge):
                    return {**result, 'reason': 'tail_direction_unavailable'}
                if along < 0:
                    normalized = np.roll(normalized, -2, axis=0)
                    corners = np.roll(corners, -2, axis=0)

            # 在归一化图像中将顶面矩形拟合到 OBB，得到机舱四角和目标中心的视线。
            object_xy = self.roof_object_xy
            delta = normalized - center
            energy = np.sum(object_xy**2)
            scale_cos = np.sum(object_xy * delta) / energy
            scale_sin = (object_xy[:, 0] @ delta[:, 1] - object_xy[:, 1] @ delta[:, 0]) / energy
            ray_scale = np.hypot(scale_cos, scale_sin)
            if not np.isfinite(ray_scale) or ray_scale <= 0:
                return {**result, 'reason': 'pnp_failed'}
            transform = np.array([[scale_cos, -scale_sin], [scale_sin, scale_cos]])
            model_xy = np.vstack((object_xy, self.region_offset_m))
            rays = np.column_stack((model_xy @ transform.T + center, np.ones(len(model_xy))))
            # 相机近似正对顶面，目标视线与过窗中心的平面 Z=Z_window 相交。
            window_xyz = window_pose['xyz_camera_m']
            camera_xyz = rays[-1] * window_xyz[2]
            zero = np.zeros(3)
            projected, _ = cv2.projectPoints(rays, zero, zero, self.K, self.D)
        except cv2.error:
            return {**result, 'reason': 'pnp_failed'}

        projected = projected.reshape(-1, 2)
        if not np.isfinite(projected[-1]).all():
            return {**result, 'reason': 'pnp_failed'}
        return self._with_pose(result, camera_xyz, projected[:4] - corners,
                               target_center_xy=projected[-1].tolist(), window_xyz_camera_m=window_xyz,
                               window_xyz_body_frd_m=window_pose['xyz_body_frd_m'],
                               window_reprojection_rmse_px=window_pose['reprojection_rmse_px'])

    def _with_pose(self, result, camera_xyz, error=None, **fields):
        rmse = None if error is None else float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        body_xyz = self.camera_to_frd @ camera_xyz + self.camera_origin_frd_m
        if (rmse is not None and not np.isfinite(rmse)) or not np.isfinite(body_xyz).all():
            return {**result, 'reason': 'pnp_failed'}
        return {**result, **fields, 'status': 'ok', 'reason': 'ok', 'xyz_body_frd_m': body_xyz.tolist(),
                'xyz_camera_m': camera_xyz.tolist(), 'reprojection_rmse_px': rmse}


WindowPnP = TargetPnP
