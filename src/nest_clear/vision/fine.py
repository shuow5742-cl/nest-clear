"""精定位坐标及工作面框内的候选挑选。"""
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Callable, Literal

import cv2
import numpy as np

from .geometry import Calibration, pixel_to_module
from .foreign import contrast_pick_point
from .hair import HairCandidate, HairDetectConfig
from .hair.core import _hair_pick_point

if TYPE_CHECKING:
    from .fine_prior import PriorDiagnostics

FINE_ROI_HALF_MM = 6.0


def fine_roi_box(xyz: tuple[float, float, float] | None, image_shape: tuple[int, ...],
                 pose: tuple[float, float, float], calibration: Calibration,
                 um_per_px: float) -> tuple[int, int, int, int] | None:
    """将粗拍目标投到本帧，并用本帧尺度取半宽 6 mm 的正方形像素框。"""
    if xyz is None:
        return None
    camera = (np.asarray(xyz) - np.asarray(pose) - calibration.translation) @ calibration.rotation
    if not np.isfinite(camera).all() or camera[2] <= 0:
        return None
    uv, _ = cv2.projectPoints(camera.reshape(1, 3), np.zeros(3), np.zeros(3),
                             calibration.K, calibration.distortion)
    u, v = uv.ravel()
    if not np.isfinite(uv).all():
        return None
    half = FINE_ROI_HALF_MM * 1000 / um_per_px
    height, width = image_shape[:2]
    return (min(width, max(0, math.ceil(u - half))), min(height, max(0, math.ceil(v - half))),
            min(width, max(0, math.floor(u + half) + 1)), min(height, max(0, math.floor(v + half) + 1)))


@dataclass(frozen=True)
class FineResult:
    status: Literal["ok", "fine_empty", "fine_point_outside", "fine_rejected", "fine_out_of_range", "fine_covered", "fine_hard"]
    candidate: HairCandidate | None = None
    pick_uv: tuple[float, float] | None = None
    target_xyz: tuple[float, float, float] | None = None
    offset_mm: float | None = None
    identity: tuple[float, float, float] | None = None
    box_candidate_count: int = 0
    reason: str | None = None
    prior_diagnostics: "PriorDiagnostics | None" = None


def fine_camera_xy(target_xyz: tuple[float, float, float], pose: tuple[float, float, float],
                   calibration: Calibration) -> tuple[float, float, float]:
    """将目标移到标定主点射线下，保持拍照高度。"""
    center = pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)
    return (pose[0] + target_xyz[0] - center[0],
            pose[1] + target_xyz[1] - center[1], pose[2])


def mask_pixel_xy(uv: np.ndarray, pose: tuple[float, float, float],
                  calibration: Calibration, *, calibrated_plane: bool = True):
    """批量去畸变并返回掩膜像素的工作面 XY 和有效性。"""
    xyz, valid = mask_pixel_xyz(uv, pose, calibration, calibrated_plane=calibrated_plane)
    return xyz[:, :2], valid


def mask_pixel_xyz(uv: np.ndarray, pose: tuple[float, float, float],
                   calibration: Calibration, *, calibrated_plane: bool = True):
    """批量去畸变并与工作面求交。"""
    rays_xy = cv2.undistortPoints(uv, calibration.K, calibration.distortion).reshape(-1, 2)
    rays = np.column_stack((rays_xy, np.ones(len(uv)))) @ calibration.rotation.T
    origin = np.asarray(pose, dtype=float) + calibration.translation
    with np.errstate(divide="ignore", invalid="ignore"):
        if not calibrated_plane:
            denom = rays[:, 2]
            distance = (calibration.plane_z - origin[2]) / denom
        else:
            denom = rays @ calibration.plane_normal
            distance = (calibration.plane_normal @ (calibration.plane_point - origin)) / denom
        xyz = origin + distance[:, None] * rays
    valid = np.isfinite(xyz).all(axis=1) & (distance > 0) & (np.abs(denom) >= 1e-12)
    return xyz, valid


def nearest_mask_sq(xy: np.ndarray, xyz: tuple[float, float, float]) -> float:
    offset = xy - xyz[:2]
    return float(np.min(np.einsum("ij,ij->i", offset, offset), initial=np.inf))


def select_fine_target(image: np.ndarray, candidates: list[HairCandidate],
                       pose: tuple[float, float, float], calibration: Calibration, *,
                       box_half_mm: float, is_attempted: Callable[[HairCandidate], bool],
                       passes_gate: Callable[[HairCandidate], bool],
                       cfg: HairDetectConfig, film_mask: np.ndarray | None = None,
                       core_area: Callable[[HairCandidate], float] | None = None,
                       near: tuple[tuple[float, float, float], float] | None = None,
                       core_depth: Callable[[HairCandidate], float] | None = None,
                       core_pick: Callable[[HairCandidate, np.ndarray, int, int], tuple[int, int]] | None = None,
                       foreign_attempted: Callable[[tuple[float, float, float]], bool] | None = None,
                       constrain_pick: Callable[[np.ndarray, int, int], np.ndarray] | None = None) -> FineResult:
    """按工作面方框裁剪候选，复认时优先选择毛芯最贴近粗拍扎点的候选。"""
    if not math.isfinite(box_half_mm) or box_half_mm < 0:
        raise ValueError("box_half_mm must be finite and nonnegative")
    center = pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)
    intersected = False
    eligible = False
    box_candidate_count = 0
    best = None
    h, w = image.shape[:2]
    for c in candidates:
        if len(c.polygon) < 3 and (core_pick is None or c.core_mask is None):
            continue
        polygon = np.asarray(c.polygon, dtype=np.int32)
        if c.core_mask is None:
            x, y, width, height = cv2.boundingRect(polygon)
        else:
            x, y, right, bottom = c.core_mask.bbox
            width, height = right - x, bottom - y
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + width), min(h, y + height)
        if x0 >= x1 or y0 >= y1:
            continue
        if c.core_mask is None:
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(mask, [polygon - [x0, y0]], 255)
        else:
            mask = c.core_mask.array()[y0 - y:y1 - y, x0 - x:x1 - x].copy()
        if film_mask is not None:
            mask = cv2.bitwise_and(mask, film_mask[y0:y1, x0:x1])
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        uv = np.column_stack((xs + x0, ys + y0)).astype(np.float64).reshape(-1, 1, 2)
        xy, valid = mask_pixel_xy(uv, pose, calibration, calibrated_plane=c.core_mask is not None)
        if near is not None:
            nearest_sq = nearest_mask_sq(xy[valid], near[0])
            if nearest_sq > near[1] ** 2:
                continue
        inside = (valid & (np.abs(xy[:, 0] - center[0]) <= box_half_mm) &
                  (np.abs(xy[:, 1] - center[1]) <= box_half_mm))
        if not inside.any():
            continue
        box_candidate_count += 1
        intersected = True
        if not passes_gate(c) or is_attempted(c):
            continue
        eligible = True
        mask[ys[~inside], xs[~inside]] = 0
        if constrain_pick is not None:
            mask = constrain_pick(mask, x0, y0)
            if not mask.any():
                continue
        if c.core_mask is not None:
            px, py = map(round, c.pick_uv)
            if not (x0 <= px < x1 and y0 <= py < y1 and mask[py - y0, px - x0]):
                if core_pick is not None:
                    px, py = core_pick(c, mask, x0, y0)
                elif c.core_mask.contrast is None:
                    continue
                else:
                    contrast = c.core_mask.contrast_array()[y0 - y:y1 - y, x0 - x:x1 - x]
                    u, v = contrast_pick_point(mask, contrast)
                    px, py = u + x0, v + y0
            uv_pick = (float(px), float(py))
        else:
            # 加零边界，避免实心裁剪区域的距离变换没有背景。
            padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
            px, py, _, _ = _hair_pick_point(padded, dist, cfg=cfg)
            uv_pick = (float(px + x0 - 1), float(py + y0 - 1))
        xyz = pixel_to_module(*uv_pick, pose, calibration)
        if abs(xyz[0] - center[0]) > box_half_mm or abs(xyz[1] - center[1]) > box_half_mm:
            continue
        if c.core_mask is not None and uv_pick != c.pick_uv and foreign_attempted is not None and foreign_attempted(xyz):
            continue
        if near is not None:
            pick_distance = math.dist(xyz[:2], near[0][:2])
            rank = (-nearest_sq, -pick_distance) if core_depth is None else (
                -nearest_sq, core_depth(c), -pick_distance)
        elif c.core_mask is not None and core_area is not None:
            rank = core_area(c)
        else:
            points = [pixel_to_module(*p, pose, calibration) for p in c.polygon]
            rank = abs(sum(a[0] * b[1] - b[0] * a[1]
                           for a, b in zip(points, points[1:] + points[:1]))) / 2
        original = pixel_to_module(*c.pick_uv, pose, calibration)
        result = FineResult("ok", c, uv_pick, xyz, math.dist(xyz[:2], original[:2]), pixel_to_module(*c.identity_uv, pose, calibration))
        if best is None or rank > best[0]:
            best = (rank, result)
    if best is not None:
        return replace(best[1], box_candidate_count=box_candidate_count)
    if near is not None:
        return FineResult("fine_rejected", box_candidate_count=box_candidate_count,
                          reason=f"粗拍扎点 {near[1]:g} mm 内没有通过精定位检查的候选")
    return FineResult("fine_point_outside" if eligible else
                      "fine_rejected" if intersected else "fine_empty", box_candidate_count=box_candidate_count)
