#!/usr/bin/env python3
"""按四小窗或近排两小窗布局定位风机机舱尾部大开口。"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import cv2
import numpy as np

THRESHOLDS = tuple(range(35, 176, 20))
LOW_CONTRAST_THRESHOLDS = (*THRESHOLDS, 195, 215)
# 从现有机舱照片量得的开口位置，以四小窗中心为原点、相邻小窗间距为单位。
TARGET_LAYOUT_OFFSET = (2.30, .35)
TARGET_LAYOUT_TOLERANCE = (.55, .25)
# 近排两小窗的间距为 1 时，大窗距近排的法向距离约为 2.35。
NEAR_ROW_HEIGHT_RATIO = 2.35
NEAR_ROW_HEIGHT_RANGE = (1.85, 2.65)
NEAR_ROW_ALIGNMENT_TOLERANCE = .22
MIN_LAYOUT_SCORE_GAP = .04


@dataclass(eq=False)
class Candidate:
    center: np.ndarray
    box: np.ndarray
    contour: np.ndarray
    short: float
    long: float
    area: float
    extent: float
    white: float
    contrast: float
    threshold: int

    @property
    def quality(self) -> float:
        return self.white * self.extent * self.contrast


class FrameSearch:
    """One frame only. Extend each scale/patch with the two extra thresholds on retry."""

    def __init__(self, factory, threads):
        self.factory = factory
        self.threads = threads
        self.searches = {}

    def extract(self, image, key, thresholds, alternates=None):
        if key not in self.searches:
            if image.strides[1:] != (3, 1) or image.strides[0] < image.shape[1] * 3:
                image = np.ascontiguousarray(image)
            refine = alternates is not None
            self.searches[key] = self.factory(image, .45 if refine else .015, self.threads, refine)
        candidates, extra = self.searches[key].extract(thresholds)
        if alternates is not None:
            alternates.extend(Candidate(*row) for row in extra)
        return [Candidate(*row) for row in candidates]


class CudaCandidatePixels:
    """为 CPU 轮廓搜索生成灰度、饱和度和一组阈值掩码。"""

    def __init__(self):
        required = ('cvtColor', 'split', 'threshold')
        if (cv2.cuda.getCudaEnabledDeviceCount() < 1
                or any(not hasattr(cv2.cuda, name) for name in required)):
            raise RuntimeError('CUDA 布局需要启用 cudaimgproc、cudaarithm 的 OpenCV。请重跑 tools/build_opencv.sh')
        self.stream = cv2.cuda_Stream()
        self.bgr = cv2.cuda_GpuMat()
        self.hsv = cv2.cuda_GpuMat()
        self.hsv_channels = []
        self.planes = cv2.cuda_GpuMat()

    def __call__(self, image, gray_thresholds=THRESHOLDS):
        height, width = image.shape[:2]
        self.planes.create(height * (1 + len(gray_thresholds)), width, cv2.CV_8UC1)
        gray = self.planes.rowRange(0, height)
        self.bgr.upload(image, self.stream)
        cv2.cuda.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY, dst=gray, stream=self.stream)
        self.hsv = cv2.cuda.cvtColor(self.bgr, cv2.COLOR_BGR2HSV, dst=self.hsv, stream=self.stream)
        self.hsv_channels = cv2.cuda.split(self.hsv, dst=self.hsv_channels, stream=self.stream)
        for index, threshold in enumerate(gray_thresholds, start=1):
            mask = self.planes.rowRange(index * height, (index + 1) * height)
            cv2.cuda.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV, dst=mask, stream=self.stream)

        # 把灰度图和掩码放在同一块内存里，只做一次批量回读。
        planes = self.planes.download(stream=self.stream)
        saturation = self.hsv_channels[1].download(stream=self.stream)
        self.stream.waitForCompletion()
        planes = planes.reshape(-1, height, width)
        return planes[0], saturation, planes[1:]


def extract_candidates(image: np.ndarray, max_area_fraction: float = .015, *,
                       cuda_pixels=None, alternate_contours=None,
                       gray_thresholds=THRESHOLDS) -> list[Candidate]:
    """多灰度阈值提取暗区，用形状和周围白色机舱筛选，再合并重复候选。"""
    if cuda_pixels is None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        masks = (cv2.inRange(gray, 0, threshold) for threshold in gray_thresholds)
    else:
        gray, saturation, masks = cuda_pixels(image, gray_thresholds)
    height, width = gray.shape
    found: list[Candidate] = []
    for threshold, mask in zip(gray_thresholds, masks):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 16 <= area < max_area_fraction * height * width:
                continue
            rect = cv2.minAreaRect(contour)
            center, (rw, rh), _ = rect
            short, long = sorted((rw, rh))
            if short < 3 or long / short > 2.3:
                continue
            extent = area / (rw * rh)
            if extent < .60:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            # 截断的暗区不能作为完整目标或小窗证据。
            if x <= 0 or y <= 0 or x + bw >= width or y + bh >= height:
                continue
            pad = max(4, round(short * .35))
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(width, x + bw + pad), min(height, y + bh + pad)
            inner = np.zeros((y2 - y1, x2 - x1), np.uint8)
            local_contour = contour - np.array([[[x1, y1]]], dtype=contour.dtype)
            cv2.drawContours(inner, [local_contour], -1, 255, -1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            ring = cv2.dilate(inner, kernel)
            ring[inner > 0] = 0
            ring_pixels = ring > 0
            if not np.any(ring_pixels):
                continue
            local_gray = gray[y1:y2, x1:x2]
            local_sat = saturation[y1:y2, x1:x2]
            inside_mean = float(np.mean(local_gray[inner > 0]))
            contrast = float(np.mean(local_gray[ring_pixels])) - inside_mean
            white = float(np.mean(
                (local_gray[ring_pixels] > max(100, inside_mean + 30))
                & (local_sat[ring_pixels] < 85)
            ))
            if contrast < 30 or white < .40:
                continue
            candidate = Candidate(np.array(center), cv2.boxPoints(rect), contour, short, long,
                                  area, extent, white, contrast, threshold)
            duplicate = next((i for i, other in enumerate(found)
                              if np.linalg.norm(candidate.center - other.center)
                              < .55 * min(short, other.short)), None)
            if duplicate is None:
                found.append(candidate)
            elif candidate.quality > found[duplicate].quality:
                if alternate_contours is not None:
                    alternate_contours.append(found[duplicate])
                found[duplicate] = candidate
            elif alternate_contours is not None:
                alternate_contours.append(candidate)
    # 面积大并不意味着就是目标；后续必须通过布局校验。
    return sorted(found, key=lambda item: item.area, reverse=True)


def peer_groups(candidates, *, partial):
    """保持候选顺序，分块计算面积和对比度条件，避免在 Python 中对所有候选两两遍历。"""
    eligible = [c for c in candidates if c.white > .70 and c.contrast > 35
                and (c.extent >= .68 if partial else c.extent > .78)]
    if len(eligible) < (2 if partial else 4):
        return
    if len(candidates) < 16:
        for target in candidates:
            cutoff = .60 * target.contrast
            peers = [c for c in eligible if .27 < c.area / target.area < .82 and c.contrast > cutoff
                     and 1.5 * target.short < np.linalg.norm(c.center - target.center) < 16 * target.long]
            yield target, peers
        return

    areas = np.array([c.area for c in eligible])
    contrasts = np.array([c.contrast for c in eligible])
    centers = np.array([c.center for c in eligible])
    for start in range(0, len(candidates), 128):
        group = candidates[start:start + 128]
        ratio = areas / np.array([c.area for c in group])[:, None]
        cutoff = np.array([.60 * c.contrast for c in group])[:, None]
        rows, cols = np.nonzero((.27 < ratio) & (ratio < .82) & (contrasts > cutoff))
        origin = np.array([c.center for c in group])
        distance = np.linalg.norm(centers[cols] - origin[rows], axis=1)
        near = np.array([1.5 * c.short for c in group])
        far = np.array([16 * c.long for c in group])
        keep = (near[rows] < distance) & (distance < far[rows])
        groups = [[] for _ in group]
        for row, col in zip(rows[keep], cols[keep]):
            groups[row].append(eligible[col])
        yield from zip(group, groups)


def select_target(candidates: list[Candidate]):
    """从所有候选中匹配固定布局，允许图像旋转和额外窗口。"""
    hypotheses = []
    for target, peers in peer_groups(candidates, partial=False):
        best_match = None
        for group in itertools.combinations(peers, 4):
            points = np.array([item.center for item in group], dtype=np.float32)
            hull = cv2.convexHull(points).reshape(-1, 2)
            if len(hull) != 4:
                continue
            areas = np.array([item.area for item in group])
            mean_area = float(areas.mean())
            area_cv = float(areas.std() / mean_area)
            if area_cv > .18:
                continue
            edges = np.roll(hull, -1, axis=0) - hull
            lengths = np.linalg.norm(edges, axis=1)
            window_scale = math.sqrt(mean_area)
            if min(lengths) < 1.8 * window_scale or max(lengths) > 7 * window_scale:
                continue
            # 允许小窗的实际布局有一定错位，不要求严格矩形。
            closure = float(np.linalg.norm(hull[0] + hull[2] - hull[1] - hull[3]) / lengths.mean())
            cosines = np.abs(np.sum(edges * np.roll(edges, -1, axis=0), axis=1)
                             / (lengths * np.roll(lengths, -1)))
            if closure > .35 or max(cosines) > .50:
                continue
            # 用对边平均方向建立两条轴，减小单条斜边和像素取整的影响。
            basis = np.column_stack(((edges[0] - edges[2]) / 2, (edges[1] - edges[3]) / 2))
            if abs(float(np.linalg.det(basis))) < 1e-6:
                continue
            u, v = np.linalg.solve(basis, target.center - hull.mean(axis=0))
            # 将朝向大窗的轴转到第一轴，保留横向偏移的符号以区分两侧。
            along, across = (u, v) if abs(u) >= abs(v) else (v, -u)
            if along < 0:
                along, across = -along, -across
            offset_x, offset_y = TARGET_LAYOUT_OFFSET
            tolerance_x, tolerance_y = TARGET_LAYOUT_TOLERANCE
            position_error = math.hypot((along - offset_x) / tolerance_x,
                                        (across - offset_y) / tolerance_y)
            if position_error >= 1:
                continue
            area_ratio = float(target.area / np.median(areas))
            if area_ratio < 1.30:
                continue
            score = (.30 * min(area_ratio / 1.8, 1) + .20 * target.white
                     + .15 * min(target.contrast / 100, 1)
                     + .20 * max(0, 1 - closure / .35)
                     + .15 * max(0, 1 - area_cv / .18))
            # 几何位置用于选窗，结果中的 heuristic_score 沿用已有计算口径。
            match_score = .75 * (1 - position_error) + .25 * score
            if best_match is None or match_score > best_match[0]:
                best_match = (match_score, score, target, group, {
                    'target_to_small_window_area_ratio': round(area_ratio, 4),
                    'small_window_area_cv': round(area_cv, 4),
                    'layout_closure_error': round(closure, 4),
                    'layout_position_error': round(position_error, 4),
                })
        if best_match is not None:
            hypotheses.append(best_match)
    if not hypotheses:
        return None
    hypotheses.sort(key=lambda item: item[0], reverse=True)
    # 两个不同目标得分非常接近时，不强行输出其中一个。
    if len(hypotheses) > 1 and hypotheses[0][0] - hypotheses[1][0] < MIN_LAYOUT_SCORE_GAP:
        return None
    _, score, target, group, diagnostics = hypotheses[0]
    return score, target, group, diagnostics


def near_row_geometry(target_center, small_centers):
    """返回直角所在的小窗索引、横向偏差和矩形两边的长宽比。"""
    start, end = small_centers
    short_edge = end - start
    span_squared = float(short_edge @ short_edge)
    offset = target_center - start
    along = float(offset @ short_edge) / span_squared
    corner = 0 if abs(along) <= abs(along - 1) else 1
    alignment_error = abs(along - corner)
    height_ratio = abs(float(short_edge[0] * offset[1] - short_edge[1] * offset[0])) / span_squared
    return corner, alignment_error, height_ratio


def select_partial_target(candidates: list[Candidate]):
    """匹配大窗及与之构成矩形的近排两小窗。"""
    hypotheses = []
    for target, peers in peer_groups(candidates, partial=True):
        for first, second in itertools.combinations(peers, 2):
            mean_area = (first.area + second.area) / 2
            area_cv = abs(first.area - second.area) / (2 * mean_area)
            area_ratio = target.area / mean_area
            span = np.linalg.norm(second.center - first.center)
            if area_cv > .22 or area_ratio < 1.30 or not 2.2 <= span / math.sqrt(mean_area) <= 5.5:
                continue
            _, alignment_error, height_ratio = near_row_geometry(target.center, (first.center, second.center))
            if (alignment_error > NEAR_ROW_ALIGNMENT_TOLERANCE
                    or not NEAR_ROW_HEIGHT_RANGE[0] <= height_ratio <= NEAR_ROW_HEIGHT_RANGE[1]):
                continue
            # 横向偏移可区分实测大窗与紧邻它的暗块。
            score = (1 - .72 * alignment_error / NEAR_ROW_ALIGNMENT_TOLERANCE
                     - .28 * abs(height_ratio - NEAR_ROW_HEIGHT_RATIO) / .50)
            hypotheses.append((score, target, (first, second), {
                'target_to_small_window_area_ratio': round(area_ratio, 4),
                'small_window_area_cv': round(area_cv, 4),
                'layout_alignment_error': round(alignment_error, 4),
                'layout_height_ratio': round(height_ratio, 4),
            }))
    hypotheses.sort(key=lambda item: item[0], reverse=True)
    if not hypotheses or (len(hypotheses) > 1 and hypotheses[0][0] - hypotheses[1][0] < MIN_LAYOUT_SCORE_GAP):
        return None
    return hypotheses[0]


def fit_contour_corners(contour: np.ndarray):
    """轮廓四边形初值 + 四条独立直线拟合求交，不要求直角或对边平行。"""
    # 将简化轮廓均匀采样，避免 fitLine 被长短不一的轮廓段端点误导。
    points = contour.reshape(-1, 2).astype(np.float32)
    if not len(points):
        return None
    delta = np.roll(points, -1, axis=0) - points
    counts = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1)).astype(np.intp))
    segments = np.repeat(np.arange(len(points)), counts)
    steps = np.arange(len(segments)) - (np.cumsum(counts) - counts)[segments]
    dense = (points[segments] + delta[segments] * steps[:, None] / counts[segments, None]).astype(np.float32)
    if cv2.contourArea(dense, oriented=True) < 0:
        dense = dense[::-1].copy()

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    seed = None
    for epsilon in np.linspace(.008, .065, 58):
        polygon = cv2.approxPolyDP(hull, float(epsilon) * perimeter, True)
        if len(polygon) == 4:
            seed = polygon.reshape(4, 2).astype(np.float32)
            break
    if seed is None or not cv2.isContourConvex(seed):
        return None
    if cv2.contourArea(seed, oriented=True) < 0:
        seed = seed[::-1].copy()
    indices = [int(np.argmin(np.linalg.norm(dense - point, axis=1))) for point in seed]
    lines, residuals, spans = [], [], []
    side_lengths = np.linalg.norm(np.roll(seed, -1, axis=0) - seed, axis=1)
    if min(side_lengths) < 6:
        return None
    for side in range(4):
        begin, end = indices[side], indices[(side + 1) % 4]
        arc = dense[(np.arange((end - begin) % len(dense) + 1) + begin) % len(dense)]
        a, b = seed[side], seed[(side + 1) % 4]
        direction = b - a
        length = float(np.linalg.norm(direction))
        # 短边上的高亮断口可能让轮廓绕进窗内，沿边方向的投影仍能找到两段外沿。
        if length < 10:
            along = (arc - a) @ direction / length**2
            edge_points = arc[(.18 <= along) & (along <= .82)]
            min_points = 4
        else:
            lo, hi = int(len(arc) * .18), int(len(arc) * .82)
            edge_points = arc[lo:hi]
            min_points = 6
        distances = np.abs(direction[0] * (edge_points[:, 1] - a[1])
                           - direction[1] * (edge_points[:, 0] - a[0])) / length
        edge_points = edge_points[distances < .12 * length]
        if len(edge_points) < min_points:
            return None
        line = cv2.fitLine(edge_points, cv2.DIST_WELSCH, 0, .01, .01).reshape(4)
        delta = edge_points - line[2:]
        errors = np.abs(line[0] * delta[:, 1] - line[1] * delta[:, 0])
        residual = float(np.median(errors))
        projection = delta @ line[:2]
        span = float(np.ptp(projection) / length)
        # 小窗在低分辨率画面上的边缘有亚像素量级的栅格化误差。
        if residual > max(.45, .05 * length) or span < .30:
            return None
        lines.append(line)
        residuals.append(residual)
        spans.append(span)

    corners = []
    for side in range(4):
        previous, current = lines[(side - 1) % 4], lines[side]
        matrix = np.column_stack((previous[:2], -current[:2]))
        if abs(float(np.linalg.det(matrix))) < .15:
            return None
        distance = np.linalg.solve(matrix, current[2:] - previous[2:])[0]
        corners.append(previous[2:] + distance * previous[:2])
    corners = np.array(corners, dtype=np.float32)
    area_ratio = abs(cv2.contourArea(corners)) / max(abs(cv2.contourArea(contour)), 1.)
    if (not np.isfinite(corners).all() or not cv2.isContourConvex(corners)
            or not .60 < area_ratio < 1.5
            or np.max(np.linalg.norm(corners - seed, axis=1)) > .35 * min(side_lengths)):
        return None
    # 图像坐标下顺时针；从 x+y 最小的角开始编号，不以外接矩形替代角点。
    first = int(np.argmin(corners.sum(axis=1)))
    corners = np.roll(corners, -first, axis=0)
    return corners, {
        'edge_median_residual_px': [round(residuals[(first + i) % 4], 3) for i in range(4)],
        'edge_supported_span_ratio': [round(spans[(first + i) % 4], 3) for i in range(4)],
    }


def refine_corners(image: np.ndarray, coarse_box: np.ndarray, *, gray_thresholds=THRESHOLDS, search=None):
    """在原图局部重新分割开口，再从实测边缘求四个角点；失败时不使用框代替。"""
    center = coarse_box.mean(axis=0)
    lengths = np.linalg.norm(np.roll(coarse_box, -1, axis=0) - coarse_box, axis=1)
    pad = float(max(lengths)) * 1.5
    height, width = image.shape[:2]
    x1, y1 = max(0, int(center[0] - pad)), max(0, int(center[1] - pad))
    x2, y2 = min(width, int(center[0] + pad + 1)), min(height, int(center[1] + pad + 1))
    roi = image[y1:y2, x1:x2]
    origin = np.array([x1, y1])
    coarse_area = abs(float(cv2.contourArea(coarse_box.astype(np.float32))))
    alternates = []
    if search is None:
        candidates = extract_candidates(roi, .45, alternate_contours=alternates, gray_thresholds=gray_thresholds)
    else:
        candidates = search.extract(roi, (x1, y1, x2, y2), gray_thresholds, alternates)
    tried = set()
    # 大窗内的亮条可能让某档阈值的轮廓断开，先拟合原候选，再试同一开口的其它轮廓。
    for group in (candidates, alternates):
        matches = [item for item in group
                   if np.linalg.norm(item.center + origin - center) < .25 * min(lengths)
                   and .50 < item.area / coarse_area < 1.35]
        for candidate in sorted(matches, key=lambda item: item.quality, reverse=True):
            contour_key = candidate.contour.tobytes()
            if contour_key in tried:
                continue
            tried.add(contour_key)
            fitted = fit_contour_corners(candidate.contour)
            if fitted is not None:
                corners, diagnostics = fitted
                return corners + origin, diagnostics
    return None


def search_candidates(image, max_side, cuda_pixels, *, gray_thresholds=THRESHOLDS, search=None):
    height, width = image.shape[:2]
    scale = min(1., max_side / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    factors = np.array([width / size[0], height / size[1]])
    small = image
    if scale < 1 and (search is None or size not in search.searches):
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if search is not None:
        return search.extract(small, size, gray_thresholds), factors
    return extract_candidates(small, cuda_pixels=cuda_pixels, gray_thresholds=gray_thresholds), factors


def fit_detection(image, candidates, factors, *, layout_mode, gray_thresholds=THRESHOLDS, search=None):
    select = select_target if layout_mode == '4+1' else select_partial_target
    hypothesis = select(candidates)
    if hypothesis is None:
        return {'status': 'not_detected', 'reason': 'insufficient_or_ambiguous_layout_evidence',
                'candidate_count': len(candidates), 'detection': None}
    score, target, group, diagnostics = hypothesis
    refined = refine_corners(image, target.box * factors, gray_thresholds=gray_thresholds, search=search)
    if refined is None:
        return {'status': 'not_detected', 'reason': 'corner_geometry_unresolved',
                'candidate_count': len(candidates), 'detection': None}
    corners, corner_diagnostics = refined
    height, width = image.shape[:2]
    if (corners[:, 0].min() < 0 or corners[:, 1].min() < 0
            or corners[:, 0].max() >= width or corners[:, 1].max() >= height):
        return {'status': 'not_detected', 'reason': 'corners_outside_image',
                'candidate_count': len(candidates), 'detection': None}
    x1 = max(0, int(math.floor(float(corners[:, 0].min()))))
    y1 = max(0, int(math.floor(float(corners[:, 1].min()))))
    x2 = min(width, int(math.ceil(float(corners[:, 0].max()))) + 1)
    y2 = min(height, int(math.ceil(float(corners[:, 1].max()))) + 1)
    center = corners.mean(axis=0)
    near_row = sorted(group, key=lambda item: np.linalg.norm(item.center * factors - center))[:2]
    near_centers = np.array([item.center * factors for item in near_row])
    right_angle, _, _ = near_row_geometry(center, near_centers)
    near_centers = np.roll(near_centers, -right_angle, axis=0)
    rectangle_center = (center + near_centers[1]) / 2
    detection = {
        'layout_mode': layout_mode,
        'corners_xy': np.round(corners, 2).tolist(),
        'corner_order': 'P1 has minimum x+y, then P2 P3 P4 clockwise in image coordinates',
        'corner_method': 'contour_polygon_seed + four_independent_robust_edge_fits + line_intersections',
        'corner_fit': corner_diagnostics,
        'bbox_xywh': [x1, y1, x2 - x1, y2 - y1],
        'center_xy': np.round(center, 2).tolist(),
        'rectangle_small_centers_xy': np.round(near_centers, 2).tolist(),
        'rectangle_center_xy': np.round(rectangle_center, 2).tolist(),
        'heuristic_score': round(float(score), 4),
        'support_window_boxes': [np.round(item.box * factors, 2).tolist() for item in group],
        **diagnostics,
    }
    return {'status': 'detected', 'candidate_count': len(candidates), 'detection': detection}


def detect(image: np.ndarray, max_side: int = 1600, *, cuda_pixels=None,
           retry_max_side=None, partial_only=False, gray_thresholds=THRESHOLDS, search=None):
    search_sides = (max_side,) if retry_max_side is None else (max_side, retry_max_side)
    searches = {}
    failure = None
    # 先试完完整布局的采样尺度，再用同一批候选搜索近排两小窗。
    for layout_mode in ('2+1',) if partial_only else ('4+1', '2+1'):
        for side in search_sides:
            if side not in searches:
                searches[side] = search_candidates(image, side, cuda_pixels, gray_thresholds=gray_thresholds,
                                                   search=search)
            candidates, factors = searches[side]
            result = fit_detection(image, candidates, factors, layout_mode=layout_mode,
                                   gray_thresholds=gray_thresholds, search=search)
            if result['status'] == 'detected':
                if side != max_side:
                    result['search_max_side'] = side
                return result, candidates, factors
            if failure is None or (failure[0]['reason'] == 'insufficient_or_ambiguous_layout_evidence'
                                   and result['reason'] != failure[0]['reason']):
                failure = result, candidates, factors
    return failure
