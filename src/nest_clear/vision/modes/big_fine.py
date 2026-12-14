"""7939591 的大毛精定位选点。"""
from dataclasses import replace
import math
from typing import Callable

import cv2
import numpy as np

from ..fine import FineResult
from ..geometry import Calibration, pixel_to_module, pixels_to_module
from ..hair import HairCandidate, HairDetectConfig
from ..hair.core import _hair_pick_point


def roi_bounds(shape, pose, calibration: Calibration, half_mm: float):
    """包住选点使用的固定 Z 平面方框，坐标为原图的半开像素区间。"""
    distortion = calibration.distortion.ravel()
    if len(distortion) not in (4, 5):
        return None
    k1, k2, p1, p2, k3 = np.abs(np.pad(distortion, (0, 5 - len(distortion))))
    fx, fy = calibration.K[[0, 1], [0, 1]]
    principal = calibration.K[:2, 2]
    h, w = shape[:2]
    sensor = np.maximum(abs(principal), abs(np.array([w - 1, h - 1]) - principal)) / [fx, fy]
    # undistortPoints 的默认 5 次迭代。用全传感器范围约束每次
    # 迭代的径向、切向项，再由最后一次迭代反推出输入像素的外界。
    extent = sensor
    for _ in range(5):
        x, y = extent
        r2 = x*x + y*y
        radial = r2 * (k1 + r2 * (k2 + r2 * k3))
        tangent = np.array([2*p1*x*y + p2*(r2 + 2*x*x),
                            2*p2*x*y + p1*(r2 + 2*y*y)])
        if not np.isfinite(radial) or radial >= 1:
            return None
        extent = (sensor + tangent) / (1 - radial)
    center = pixel_to_module(*principal, pose, calibration)
    offsets = np.array([[-half_mm, -half_mm, 0], [-half_mm, half_mm, 0],
                        [half_mm, -half_mm, 0], [half_mm, half_mm, 0]])
    plane = np.array([*center[:2], calibration.plane_z]) + offsets
    camera = (plane - np.asarray(pose) - calibration.translation) @ calibration.rotation
    if not np.isfinite(camera).all() or np.any(camera[:, 2] <= 0):
        return None
    rays = camera[:, :2] / camera[:, 2, None]
    # 正深度的平面方框在归一化图像上的坐标极值都在四角。
    low, high = rays.min(axis=0), rays.max(axis=0)
    error = np.maximum(abs(low), abs(high)) * radial + tangent
    lo = np.floor((low - error) * [fx, fy] + principal - 1)
    hi = np.ceil((high + error) * [fx, fy] + principal + 2)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        return None
    x0, y0 = np.clip(lo, 0, [w, h]).astype(int)
    x1, y1 = np.clip(hi, 0, [w, h]).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def select_fine_target(image: np.ndarray, candidates: list[HairCandidate],
                       pose: tuple[float, float, float], calibration: Calibration, *,
                       box_half_mm: float, is_attempted: Callable[[HairCandidate], bool],
                       passes_gate: Callable[[HairCandidate], bool],
                       cfg: HairDetectConfig, film_mask: np.ndarray | None = None) -> FineResult:
    """按工作面方框裁剪候选，重新取点并按原轮廓物理面积排序。"""
    if not math.isfinite(box_half_mm) or box_half_mm < 0:
        raise ValueError("box_half_mm must be finite and nonnegative")
    center = pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)
    intersected = False
    eligible = False
    box_candidate_count = 0
    best = None
    h, w = image.shape[:2]
    for c in candidates:
        if len(c.polygon) < 3:
            continue
        polygon = np.asarray(c.polygon, dtype=np.int32)
        x, y, width, height = cv2.boundingRect(polygon)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + width), min(h, y + height)
        if x0 >= x1 or y0 >= y1:
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [polygon - [x0, y0]], 255)
        if film_mask is not None:
            mask = cv2.bitwise_and(mask, film_mask[y0:y1, x0:x1])
        ys, xs = np.nonzero(mask)
        if film_mask is not None and not len(xs):
            continue
        # 批量去畸变和求交，与 pixel_to_module 使用相同的射线公式。
        uv = np.column_stack((xs + x0, ys + y0)).astype(np.float64).reshape(-1, 1, 2)
        rays_xy = cv2.undistortPoints(uv, calibration.K, calibration.distortion).reshape(-1, 2)
        rays = np.column_stack((rays_xy, np.ones(len(uv)))) @ calibration.rotation.T
        origin = np.asarray(pose, dtype=float) + calibration.translation
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (calibration.plane_z - origin[2]) / rays[:, 2]
            xy = origin[:2] + distance[:, None] * rays[:, :2]
        inside = (np.isfinite(xy).all(axis=1) & (distance > 0) &
                  (np.abs(rays[:, 2]) >= 1e-12) &
                  (np.abs(xy[:, 0] - center[0]) <= box_half_mm) &
                  (np.abs(xy[:, 1] - center[1]) <= box_half_mm))
        if not inside.any():
            continue
        box_candidate_count += 1
        intersected = True
        if not passes_gate(c) or is_attempted(c):
            continue
        eligible = True
        mask[ys[~inside], xs[~inside]] = 0
        # 加零边界，避免实心裁剪区域的距离变换没有背景。
        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
        px, py, _, _ = _hair_pick_point(padded, dist, cfg=cfg)
        uv_pick = (float(px + x0 - 1), float(py + y0 - 1))
        xyz = pixel_to_module(*uv_pick, pose, calibration)
        if abs(xyz[0] - center[0]) > box_half_mm or abs(xyz[1] - center[1]) > box_half_mm:
            continue
        pts = pixels_to_module(np.asarray(c.polygon, dtype=np.float64), pose, calibration)
        xs, ys = pts[:, 0], pts[:, 1]
        cross = float(np.sum(xs[:-1] * ys[1:] - xs[1:] * ys[:-1])) + (xs[-1] * ys[0] - xs[0] * ys[-1])
        area = abs(cross) / 2
        original = pixel_to_module(*c.pick_uv, pose, calibration)
        result = FineResult("ok", c, uv_pick, xyz, math.dist(xyz[:2], original[:2]), pixel_to_module(*c.identity_uv, pose, calibration))
        if best is None or area > best[0]:
            best = (area, result)
    if best is not None:
        return replace(best[1], box_candidate_count=box_candidate_count)
    return FineResult("fine_point_outside" if eligible else
                      "fine_rejected" if intersected else "fine_empty", box_candidate_count=box_candidate_count)
