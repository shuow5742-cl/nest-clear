"""用骨架上的最长清晰段筛选层下候选。"""
from dataclasses import dataclass
from math import ceil, sqrt
from time import perf_counter

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .hair import HairCandidate
from .hair_integration import Observation


@dataclass(frozen=True)
class ExposureGateConfig:
    core_ratio: float = 0.55
    min_clear_run_mm: float = 1.77
    bg_inner_mm: float = 0.104
    bg_outer_mm: float = 0.278
    shadow_record: bool = False


def _normals(points: np.ndarray, radius: float) -> np.ndarray:
    """批量计算局部 PCA，取方差较小的方向作为法向。"""
    tree = cKDTree(points)
    neighbors = tree.sparse_distance_matrix(tree, radius, output_type="ndarray")
    rows, cols = neighbors["i"], neighbors["j"]
    dy, dx = (points[cols] - points[rows]).T
    count = np.bincount(rows)
    sy, sx = np.bincount(rows, weights=dy), np.bincount(rows, weights=dx)
    covariance = np.empty((len(points), 2, 2))
    covariance[:, 0, 0] = np.bincount(rows, weights=dy * dy) - sy * sy / count
    covariance[:, 1, 1] = np.bincount(rows, weights=dx * dx) - sx * sx / count
    covariance[:, 0, 1] = covariance[:, 1, 0] = np.bincount(rows, weights=dy * dx) - sy * sx / count
    _, vectors = np.linalg.eigh(covariance)
    return vectors[:, :, 0]


def _longest_run(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    left, right = cKDTree(points).query_pairs(sqrt(2) + 1e-6, output_type="ndarray").T
    if not len(left):
        return 0.0
    weights = np.linalg.norm(points[left] - points[right], axis=1)
    graph = csr_matrix((np.tile(weights, 2), (np.r_[left, right], np.r_[right, left])),
                       shape=(len(points), len(points)))
    # 邻接边已双向写入，强连通片就是无向连通片。
    count, labels = connected_components(graph, directed=True, connection="strong")
    indices = np.arange(len(points))
    starts = np.full(count, len(points))
    np.minimum.at(starts, labels, indices)
    # 连通片互不相通，可以在同一轮 Dijkstra 中各放一个起点。
    first = dijkstra(graph, directed=True, indices=starts, min_only=True)
    maxima = np.zeros(count)
    np.maximum.at(maxima, labels, first)
    farthest = first == maxima[labels]
    ends = np.full(count, len(points))
    np.minimum.at(ends, labels[farthest], indices[farthest])
    second = dijkstra(graph, directed=True, indices=ends, min_only=True)
    return float(second.max())


def _measure(
    gray: np.ndarray, polygon, um_per_px: float, cfg: ExposureGateConfig
) -> tuple[float | None, float | None]:
    if len(polygon) < 3 or not np.isfinite(um_per_px) or um_per_px <= 0:
        return None, None
    polygon = np.asarray(polygon, dtype=np.int32)
    inner = cfg.bg_inner_mm * 1000 / um_per_px
    outer = cfg.bg_outer_mm * 1000 / um_per_px
    height, width = gray.shape
    pad = ceil(min(outer, max(height, width))) + 5
    low = polygon.min(axis=0)
    high = polygon.max(axis=0) + 1
    left, top = np.maximum(low - pad, 0)
    right, bottom = np.minimum(high + pad, (width, height))
    if right <= left or bottom <= top:
        return None, None
    crop = gray[top:bottom, left:right]
    mask_u8 = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(mask_u8, [polygon - np.array([left, top], dtype=np.int32)], 1)
    mask = mask_u8.astype(bool)
    if not mask.any():
        return None, None
    outside = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = ~mask & (outside >= inner) & (outside <= outer)
    if not ring.any():
        return None, None
    bg = float(np.median(crop[ring]))
    if not np.isfinite(bg) or bg <= 0:
        return None, bg if np.isfinite(bg) else None

    # 骨架和内距只需候选外接框，外距留在扩展 ROI 上供背景环带使用。
    x0, y0 = np.maximum(low - (left, top), 0)
    x1, y1 = high.clip(max=(width, height)) - (left, top)
    inner_crop = np.s_[y0:y1, x0:x1]
    points = np.column_stack(np.nonzero(skeletonize(np.ascontiguousarray(mask[inner_crop]))))
    if not len(points):
        return None, bg
    normals = _normals(points, max(2, 7 * 6.959 / um_per_px))
    padded = cv2.copyMakeBorder(mask_u8[inner_crop], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inside = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    radii = np.maximum(0, inside[tuple(points.T)] - 0.5)
    points += (y0, x0)
    half_width = ceil(float(radii.max()))
    offsets = np.arange(-half_width, half_width + 1)
    coords = points.T[:, :, None] + normals.T[:, :, None] * offsets
    allowed = (np.abs(offsets) <= radii[:, None]) & ndi.map_coordinates(mask, coords, order=0, mode="constant")
    # 只保留穿过骨架点且在掩模内连续的剖面。
    left_half = allowed[:, half_width::-1]
    right_half = allowed[:, half_width:]
    np.logical_and.accumulate(left_half, axis=1, out=left_half)
    np.logical_and.accumulate(right_half, axis=1, out=right_half)
    samples = ndi.map_coordinates(crop, coords, output=np.float32, order=1, mode="nearest")
    core = np.min(samples, axis=1, where=allowed, initial=np.inf)
    if not np.isfinite(core).all():
        return None, bg
    clear = points[core / bg <= cfg.core_ratio]
    return _longest_run(clear) * um_per_px / 1000, bg


def clear_run_mm(gray: np.ndarray, polygon, um_per_px: float, cfg: ExposureGateConfig) -> float | None:
    """返回候选最长清晰段的长度，无法测量时返回 None。"""
    return _measure(gray, polygon, um_per_px, cfg)[0]


def judge(gray: np.ndarray, candidate, um_per_px: float, cfg: ExposureGateConfig) -> tuple[bool, dict]:
    """返回是否层下及诊断特征，无法测量时允许通过。"""
    start = perf_counter()
    run, bg = _measure(gray, candidate.polygon, um_per_px, cfg)
    return run is not None and run <= cfg.min_clear_run_mm, {
        "clear_run_mm": run,
        "bg_gray": bg,
        "unmeasurable": run is None,
        "elapsed_ms": (perf_counter() - start) * 1000,
    }


def apply(
    observations: list[Observation], gray: np.ndarray, um_per_px: float,
    cfg: ExposureGateConfig, *, enabled: bool,
) -> tuple[str, list[dict]] | None:
    """判别已通过物理门的本视野候选，影子模式只记录结果。"""
    if not enabled and not cfg.shadow_record:
        return None

    event = "exposure_gate_frame" if enabled else "exposure_gate_shadow"
    decision_key = "covered" if enabled else "would_cover"
    decisions = []
    for observation in observations:
        candidate = observation.candidate
        if observation.status != "eligible" or not isinstance(candidate, HairCandidate):
            continue
        covered, features = judge(gray, candidate, um_per_px, cfg)
        if enabled and covered:
            observation.status = observation.reason = "covered"
        decisions.append({"identity": observation.identity, decision_key: covered, **features})
    return event, decisions
