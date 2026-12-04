"""用最长清晰段和暗区占比筛选层下及难挑候选。"""
from dataclasses import dataclass
from itertools import chain
from math import ceil, isfinite, log1p, sqrt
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
    skip_hard: bool = True
    easy_area_coef: float = 2.556
    easy_fill_coef: float = 1.691
    easy_bias: float = 2.211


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


def crop_padding(shape, um_per_px: float, cfg: ExposureGateConfig) -> int:
    """计算背景环外扩像素数，供同步和影子裁剪共用。"""
    if not isfinite(um_per_px) or um_per_px <= 0:
        return 0
    outer = cfg.bg_outer_mm * 1000 / um_per_px
    return ceil(min(outer, max(shape[:2]))) + 5


def candidate_crop(image: np.ndarray, polygon, pad: int):
    """返回扩展图像视图和其局部坐标下的轮廓。"""
    if len(polygon) < 3 or not pad:
        return None
    if isinstance(polygon, np.ndarray):
        polygon = np.ascontiguousarray(polygon, dtype=np.int32)
    else:
        # 检测器返回整数点的元组，直接读取坐标可减少影子提交的转换开销。
        polygon = np.fromiter(chain.from_iterable(polygon), dtype=np.int32, count=2 * len(polygon)).reshape(-1, 2)
    height, width = image.shape[:2]
    x, y, w, h = cv2.boundingRect(polygon)
    left, top = max(x - pad, 0), max(y - pad, 0)
    right, bottom = min(x + w + pad, width), min(y + h + pad, height)
    if right <= left or bottom <= top:
        return None
    return image[top:bottom, left:right], polygon - np.array((left, top), dtype=np.int32)


def _measure(gray: np.ndarray, polygon, um_per_px: float, cfg: ExposureGateConfig):
    """同一个裁剪和背景环同时测量清晰段和暗区。"""
    roi = candidate_crop(gray, polygon, crop_padding(gray.shape, um_per_px, cfg))
    if roi is None:
        return None, None, None, None
    crop, polygon = roi
    inner = cfg.bg_inner_mm * 1000 / um_per_px
    outer = cfg.bg_outer_mm * 1000 / um_per_px
    mask_u8 = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(mask_u8, [polygon], 1)
    mask = mask_u8.astype(bool)
    if not mask.any():
        return None, None, None, None
    outside = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = ~mask & (outside >= inner) & (outside <= outer)
    if not ring.any():
        return None, None, None, None
    bg = float(np.median(crop[ring]))
    if not np.isfinite(bg) or bg <= 0:
        return None, bg if np.isfinite(bg) else None, None, None

    # 骨架和内距只需候选外接框，外距留在扩展 ROI 上供背景环带使用。
    x, y, width, height = cv2.boundingRect(polygon)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, crop.shape[1]), min(y + height, crop.shape[0])
    inner_crop = np.s_[y0:y1, x0:x1]
    points = np.column_stack(np.nonzero(skeletonize(np.ascontiguousarray(mask[inner_crop]))))
    if not len(points):
        return None, bg, None, None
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
        return None, bg, None, None
    clear = points[core / bg <= cfg.core_ratio]
    normalized = crop.astype(np.float32) / bg
    sigma = 6.959 / um_per_px
    if sigma >= 0.5:
        normalized = cv2.GaussianBlur(normalized, (0, 0), sigmaX=sigma)
    dark_px = int(np.count_nonzero(mask & (normalized <= cfg.core_ratio)))
    return _longest_run(clear) * um_per_px / 1000, bg, dark_px, int(np.count_nonzero(mask))


def clear_run_mm(gray: np.ndarray, polygon, um_per_px: float, cfg: ExposureGateConfig) -> float | None:
    """返回候选最长清晰段的长度，无法测量时返回 None。"""
    return _measure(gray, polygon, um_per_px, cfg)[0]


def judge(gray: np.ndarray, candidate, um_per_px: float, cfg: ExposureGateConfig) -> tuple[str | None, dict]:
    """返回层下或难挑判定及特征，层下优先，测不出时放行。"""
    start = perf_counter()
    run, bg, dark_px, mask_px = _measure(gray, candidate.polygon, um_per_px, cfg)
    dark_area = mask_area = fill = score = None
    verdict = None
    if run is not None:
        pixel_area = (um_per_px / 1000) ** 2
        dark_area, mask_area = dark_px * pixel_area, mask_px * pixel_area
        fill = dark_px / mask_px
        score = cfg.easy_area_coef * log1p(dark_area) + cfg.easy_fill_coef * fill - cfg.easy_bias
        if run <= cfg.min_clear_run_mm:
            verdict = "covered"
        elif score <= 0:
            verdict = "hard"
    return verdict, {
        "clear_run_mm": run,
        "bg_gray": bg,
        "unmeasurable": run is None,
        "dark_area_mm2": dark_area,
        "mask_area_mm2": mask_area,
        "fill_ratio": fill,
        "easy_score": score,
        "would_hard": score is not None and score <= 0,
        "elapsed_ms": (perf_counter() - start) * 1000,
    }


def eligible_candidates(observations: list[Observation]):
    """只取已通过物理门的本视野毛候选。"""
    return (obs for obs in observations if obs.status == "eligible" and isinstance(obs.candidate, HairCandidate))


def decision(identity, verdict: str | None, features: dict, cfg: ExposureGateConfig, *, enabled: bool) -> dict:
    """同步和影子使用同一套记录字段。"""
    row = {"identity": identity, ("covered" if enabled else "would_cover"): verdict == "covered", **features}
    if enabled:
        row["hard"] = verdict == "hard" and cfg.skip_hard
    return row


def apply(
    observations: list[Observation], gray: np.ndarray, um_per_px: float,
    cfg: ExposureGateConfig, *, enabled: bool,
) -> tuple[str, list[dict]] | None:
    """判别已通过物理门的本视野候选，影子模式只记录结果。"""
    if not enabled and not cfg.shadow_record:
        return None

    event = "exposure_gate_frame" if enabled else "exposure_gate_shadow"
    decisions = []
    for observation in eligible_candidates(observations):
        verdict, features = judge(gray, observation.candidate, um_per_px, cfg)
        row = decision(observation.identity, verdict, features, cfg, enabled=enabled)
        if enabled and (row["covered"] or row["hard"]):
            observation.status = observation.reason = verdict
        decisions.append(row)
    return event, decisions
