"""根据小异物骨架两侧的吸光差识别台阶边、灰膜和气泡。"""
from dataclasses import dataclass

import cv2
import numpy as np

from nest_clear.config import SmallObjectsConfig

# 量化后的黑位下限用于避免 log(0)，也与原型的灰度动态范围一致。
_OD = -np.log10(np.maximum(np.arange(256, dtype=np.float32), 2))


@dataclass(frozen=True)
class EdgeFeatures:
    ratio: float
    asym: float
    gray: float
    side_ok: float = 1.0

    def weak_sides(self, cfg: SmallObjectsConfig) -> bool:
        return self.ratio < cfg.edge_min_ratio or self.asym > cfg.edge_max_asym

    def rejects(self, cfg: SmallObjectsConfig) -> bool:
        return self.gray < cfg.edge_max_gray and self.weak_sides(cfg)

    def is_clump(self, area_mm2: float, skel_px: int, span_mm: float, scale: float,
                 cfg: SmallObjectsConfig) -> bool:
        """面积占比高、骨架迂曲且两侧吸光差不够稳定时，判为不舒展团块。"""
        if span_mm <= 0:
            return False
        fill = area_mm2 / span_mm**2
        tort = (skel_px * scale) / span_mm
        return (fill > cfg.clump_max_fill and tort > cfg.clump_max_tort
                and self.side_ok < cfg.clump_min_side_ok)

    def coarse_rejection(self, area_mm2: float, skel_px: int, span_mm: float, scale: float,
                         cfg: SmallObjectsConfig) -> str | None:
        """粗拍边缘和团块判定：先判边缘，通过后再判是否缩成一团。"""
        if self.rejects(cfg):
            return 'edge'
        if self.is_clump(area_mm2, skel_px, span_mm, scale, cfg):
            return 'clump'
        return None


def _normals(skeleton: np.ndarray, ys: np.ndarray, xs: np.ndarray, radius: int):
    """用方窗内的二阶矩向量化局部 PCA，得到每个取样点的单位法向。"""
    line = skeleton.astype(np.float64)
    x = np.arange(line.shape[1], dtype=np.float64)
    y = np.arange(line.shape[0], dtype=np.float64)[:, None]
    size = (2 * radius + 1,) * 2

    def local(weight):
        return cv2.boxFilter(weight, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)[ys, xs]

    count = local(line)
    mean_x, mean_y = local(line * x) / count, local(line * y) / count
    xx = local(line * (x * x)) / count - mean_x**2
    yy = local(line * (y * y)) / count - mean_y**2
    xy = local(line * x * y) / count - mean_x * mean_y
    theta = np.arctan2(2 * xy, xx - yy) / 2
    return np.column_stack((-np.sin(theta), np.cos(theta))), count


def _side_drops(gray, padded, skeleton, origin, scale, cfg, distance):
    ys, xs = np.nonzero(skeleton)
    ys, xs = ys[::cfg.edge_sample_stride], xs[::cfg.edge_sample_stride]
    if len(xs) < cfg.edge_min_samples:
        return None
    normals, count = _normals(skeleton, ys, xs, round(cfg.edge_tangent_half_mm / scale))
    centers = np.column_stack((xs, ys)) + origin
    x, y = centers.T
    if distance is None:
        widths = cv2.distanceTransform(np.pad(padded, 1), cv2.DIST_L2, 5)[y + 1, x + 1]
    else:
        widths = distance[ys, xs]
    radii = widths[:, None] + np.asarray(cfg.edge_side_offsets_mm) / scale
    offsets = normals[:, None, :] * radii[:, :, None]
    flanks = np.rint(centers[:, None, None, :] + offsets[:, None, :, :] * np.array([-1, 1])[None, :, None, None])
    valid = (((flanks >= 0) & (flanks < gray.shape[::-1])).all(axis=(1, 2, 3))
             & (count >= cfg.edge_min_neighbors))
    if np.count_nonzero(valid) < cfg.edge_min_samples:
        return None
    flanks = flanks[valid].astype(np.intp)
    return gray[y[valid], x[valid], None] - gray[flanks[..., 1], flanks[..., 0]].mean(axis=2)


def edge_features(image: np.ndarray, padded: np.ndarray, skeleton: np.ndarray, origin: tuple[int, int],
                  scale: float, cfg: SmallObjectsConfig) -> EdgeFeatures | None:
    """真毛两侧都比毛芯亮，灰膜和台阶常有一侧与毛芯接近。"""
    return edge_measurements(image, padded, skeleton, origin, scale, cfg)[0]


def edge_measurements(image: np.ndarray, padded: np.ndarray, skeleton: np.ndarray, origin: tuple[int, int],
                      scale: float, cfg: SmallObjectsConfig, edge_feat: EdgeFeatures | None = None, *,
                      distance: np.ndarray | None = None, ring: np.ndarray | None = None
                      ) -> tuple[EdgeFeatures | None, np.ndarray | None]:
    """共享两侧吸光采样，分类器还需要原始取样点的分位数。"""
    blurred = cv2.GaussianBlur(image, (0, 0), cfg.edge_blur_mm / scale)
    od = cv2.LUT(blurred, _OD)
    gray = od.mean(axis=2) if image.ndim == 3 else od
    drops = _side_drops(gray, padded, skeleton, origin, scale, cfg, distance)
    if drops is None or edge_feat is not None:
        return edge_feat, drops
    stronger, weaker = drops.max(axis=1), drops.min(axis=1)
    if ring is None:
        inner = round(cfg.depth_ring_inner_mm / scale)
        outer = max(inner + 1, round(cfg.depth_ring_outer_mm / scale))
        ring = cv2.dilate(padded, np.ones((2 * outer + 1,) * 2, np.uint8)) > cv2.dilate(
            padded, np.ones((2 * inner + 1,) * 2, np.uint8))
    if not ring.any():
        return None, drops
    ratio = np.median(weaker) / max(float(gray[ring].std()), cfg.edge_od_floor)
    asym = np.median((stronger - weaker) / np.maximum(stronger, cfg.edge_od_floor))
    chroma = 0.
    if image.ndim == 3:
        color = od[padded != 0].mean(axis=0) - np.median(od[ring], axis=0)
        chroma = (color[0] - color[2]) / max(float(color.mean()), cfg.edge_gray_floor)
    side_ok = float(np.mean(weaker > cfg.clump_side_drop_min))
    return EdgeFeatures(float(ratio), float(asym), float(chroma), side_ok), drops
