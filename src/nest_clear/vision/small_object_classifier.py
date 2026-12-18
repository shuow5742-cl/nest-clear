"""从小异物掩膜提取训练特征，运行导出的 RF_d5 随机森林。"""
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from nest_clear.config import SmallObjectsConfig
from .small_object_edges import EdgeFeatures, edge_measurements
from .small_objects import Mask, _distance_transform, _expand, _kernel, _skeleton_length, _slice


class SmallObjectClassifier:
    def __init__(self, model):
        self.feature_names = tuple(model["feature_names"].tolist())
        self._feature = model["feature"]
        self._threshold = model["threshold"].astype(np.float64, copy=False)
        self._left = model["children_left"]
        self._right = model["children_right"]
        self._prob_pos = model["prob_pos"]

    @classmethod
    def load(cls, path: Path) -> "SmallObjectClassifier":
        """同一权重文件在进程内只解压一次。"""
        return cls._load_resolved(path.resolve())

    @classmethod
    @lru_cache(maxsize=None)
    def _load_resolved(cls, path: Path) -> "SmallObjectClassifier":
        with np.load(path, allow_pickle=False) as model:
            return cls(model)

    def extract_features(self, image: np.ndarray, mask: Mask, span_mm: float, scale: float,
                         cfg: SmallObjectsConfig, skeleton: np.ndarray | None = None,
                         edge_feat: EdgeFeatures | None = None, *, skeleton_length: float | None = None,
                         distance: np.ndarray | None = None) -> np.ndarray:
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        values = _object_features(image, mask, span_mm, scale, cfg, skeleton, edge_feat,
                                  skeleton_length=skeleton_length, distance=distance)
        vector = np.asarray([values[name] for name in self.feature_names], dtype=np.float32)
        return np.nan_to_num(vector, copy=False, posinf=0.0, neginf=0.0)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """返回两列概率 [非异物, 异物]，单条输入返回长度为 2 的向量。"""
        features = np.asarray(features, dtype=np.float32)
        single = features.ndim == 1
        rows = features[None, :] if single else features
        if rows.ndim != 2 or rows.shape[1] != len(self.feature_names):
            raise ValueError(f"特征形状应为 ({len(self.feature_names)},) 或 (N, {len(self.feature_names)})")
        trees = np.arange(self._feature.shape[0])
        nodes = np.zeros((len(rows), len(trees)), dtype=np.intp)
        samples = np.arange(len(rows))[:, None]

        while True:
            feature = self._feature[trees, nodes]
            branch = feature >= 0
            if not branch.any():
                break
            # 训练输入量化为 float32，树的分裂阈值保留 float64。
            values = rows[samples, np.maximum(feature, 0)]
            next_nodes = np.where(values <= self._threshold[trees, nodes],
                                  self._left[trees, nodes], self._right[trees, nodes])
            nodes = np.where(branch, next_nodes, nodes)

        positive = self._prob_pos[trees, nodes].mean(axis=1, dtype=np.float64)
        probabilities = np.column_stack((1 - positive, positive))
        return probabilities[0] if single else probabilities


def _percentiles(values: np.ndarray, *percentiles: int) -> tuple[np.floating, ...]:
    """一次分区取多个分位点，保留 NumPy 标量线性插值的运算顺序与精度。"""
    last = len(values) - 1
    positions = [last * (q / 100) for q in percentiles]
    lower = [int(position) for position in positions]
    upper = [min(index + 1, last) for index in lower]
    selected = np.partition(values, [*lower, *upper, last])
    if np.isnan(selected[-1]):
        return (selected[-1],) * len(percentiles)
    result = []
    for position, lo, hi in zip(positions, lower, upper):
        left, right = selected[lo], selected[hi]
        fraction = position - lo
        difference = right - left
        value = left + difference * fraction if fraction < 0.5 else right - difference * (1 - fraction)
        result.append(value)
    return tuple(result)


def _aligned_float32(shape: tuple[int, int]) -> np.ndarray:
    """固定 IPP 梯度幅值的向量起点，避免内存地址改变分类特征的末位。"""
    size = math.prod(shape) * np.dtype(np.float32).itemsize
    buffer = np.empty(size + 63, dtype=np.uint8)
    offset = (-buffer.ctypes.data) % 64
    return buffer[offset:offset + size].view(np.float32).reshape(shape)


def _object_features(image: np.ndarray, mask: Mask, span_mm: float, scale: float,
                     cfg: SmallObjectsConfig, skeleton: np.ndarray | None,
                     edge_feat: EdgeFeatures | None, *, skeleton_length: float | None = None,
                     distance: np.ndarray | None = None) -> dict[str, float]:
    """复现 T209 features_v2 的 66 项测量。"""
    pixels = mask.pixels
    mask_bool = pixels != 0
    area_px = int(np.count_nonzero(mask_bool))
    area_mm2 = area_px * (scale ** 2)

    # --- 1. 骨架与几何形态 ---
    if skeleton is None:
        skeleton = skeletonize(mask_bool)
    else:
        skeleton = np.asarray(skeleton, dtype=bool)
    skel_px = int(np.count_nonzero(skeleton))
    if skeleton_length is None:
        skeleton_length = float(_skeleton_length(skeleton)) if skel_px > 0 else 0.0
    skel_len_mm = skeleton_length * scale
    span_safe = max(span_mm, 1e-4)
    fill = area_mm2 / (span_safe ** 2)
    tort = skel_len_mm / span_safe

    if distance is None:
        distance = _distance_transform(pixels)
    widths_mm = (distance[skeleton] if skel_px > 0 else distance[mask_bool]) * 2.0 * scale
    width_mean_mm = float(widths_mm.mean())
    width_p50_mm = float(np.median(widths_mm))
    width_p90_mm, = _percentiles(widths_mm, 90)
    width_cv = float(widths_mm.std()) / (width_mean_mm + 1e-6)

    pts = cv2.findNonZero(pixels)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area_px / max(hull_area, float(area_px), 1.0))
    rect = cv2.minAreaRect(pts)
    rw, rh = rect[1]
    min_rect_aspect = float(max(rw, rh) / max(min(rw, rh), 1.0))
    rect_fill = float(area_px / max(rw * rh, 1.0))
    n_labels, _ = cv2.connectedComponents(pixels, connectivity=8)
    n_components = float(max(n_labels - 1, 1))

    if skel_px > 0:
        skel_u8 = skeleton.astype(np.uint8)
        nb = cv2.filter2D(skel_u8, cv2.CV_16S, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8),
                          borderType=cv2.BORDER_CONSTANT)
        skel_branch_ratio = float(np.count_nonzero((skel_u8 != 0) & (nb >= 3)) / skel_px)
        skel_end_ratio = float(np.count_nonzero((skel_u8 != 0) & (nb == 1)) / skel_px)
    else:
        skel_branch_ratio = skel_end_ratio = 0.0

    # --- 2. 局部裁剪：吸光度、颜色、边界梯度 ---
    inner = round(cfg.depth_ring_inner_mm / scale)
    outer = max(inner + 1, round(cfg.depth_ring_outer_mm / scale))
    edge_pad = math.ceil((cfg.depth_ring_outer_mm + max(cfg.edge_side_offsets_mm) + 3 * cfg.edge_blur_mm) / scale)
    pad = max(outer + 3, edge_pad + 2)
    box = _expand(mask.box, pad, image.shape)
    patch = image[_slice(box)]
    placed = mask.placed(box)
    seed_bool = placed != 0

    ring_bool = cv2.dilate(placed, _kernel(outer)) > cv2.dilate(placed, _kernel(inner))
    gray_u8 = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

    if ring_bool.any():
        bg_bgr = np.maximum(np.median(patch[ring_bool], axis=0).astype(np.float32), 1.0)
        core_bgr = np.maximum(patch[seed_bool].astype(np.float32), 1.0)
        abs_bgr = np.log10(bg_bgr[None, :] / core_bgr)
        abs_mean_px = abs_bgr.mean(axis=1)

        abs_mean = float(abs_mean_px.mean())
        abs_p25, abs_p50, abs_p80, abs_p90 = _percentiles(abs_mean_px, 25, 50, 80, 90)
        abs_std = float(abs_mean_px.std())
        abs_min = float(abs_mean_px.min())
        abs_dark_frac_008 = float(np.mean(abs_mean_px > 0.08))
        abs_dark_frac_015 = float(np.mean(abs_mean_px > 0.15))

        b, g, r = abs_bgr.T
        abs_b_p50, abs_b_p80 = _percentiles(b, 50, 80)
        abs_g_p50, abs_g_p80 = _percentiles(g, 50, 80)
        abs_r_p50, abs_r_p80 = _percentiles(r, 50, 80)
        abs_b_minus_r_p50, abs_b_minus_r_p80 = _percentiles(b - r, 50, 80)
        abs_g_minus_r_p50, abs_g_minus_r_p80 = _percentiles(g - r, 50, 80)

        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab = np.median(lab[ring_bool], axis=0)
        core_lab = lab[seed_bool]
        dlab = core_lab - bg_lab[None, :]
        dL_med, da_med, db_med = np.median(dlab, axis=0)
        dchroma = np.hypot(dlab[:, 1], dlab[:, 2])
        dChroma_med = float(np.median(dchroma))
        dChroma_p80, = _percentiles(dchroma, 80)
        ring_L_med = float(bg_lab[0])
        core_L = core_lab[:, 0]
        core_L_p20, = _percentiles(core_L, 20)
        core_L_med = float(np.median(core_L))

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
        bg_s = float(np.median(hsv[ring_bool, 1]))
        core_s = hsv[seed_bool, 1]
        dS_med = float(np.median(core_s) - bg_s)
        core_s_p80, = _percentiles(core_s, 80)
        dS_p80 = float(core_s_p80 - bg_s)
        core_S_p80 = float(core_s_p80)

        ring_gray = gray_u8[ring_bool]
        ring_gray_std = float(ring_gray.std())
        p10, p90 = _percentiles(ring_gray, 10, 90)
        ring_gray_p90_minus_p10 = float(p90 - p10)
        inside_gray_std = float(gray_u8[seed_bool].std())
    else:
        abs_mean = abs_p25 = abs_p50 = abs_p80 = abs_p90 = abs_std = abs_min = 0.0
        abs_dark_frac_008 = abs_dark_frac_015 = 0.0
        abs_b_p50 = abs_g_p50 = abs_r_p50 = 0.0
        abs_b_p80 = abs_g_p80 = abs_r_p80 = 0.0
        abs_b_minus_r_p50 = abs_b_minus_r_p80 = abs_g_minus_r_p50 = abs_g_minus_r_p80 = 0.0
        dL_med = da_med = db_med = dChroma_med = dChroma_p80 = ring_L_med = core_L_p20 = core_L_med = 0.0
        dS_med = dS_p80 = core_S_p80 = 0.0
        ring_gray_std = 1.0
        ring_gray_p90_minus_p10 = 0.0
        inside_gray_std = float(gray_u8[seed_bool].std())

    # --- 3. 边界锐度 ---
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, dst=_aligned_float32(gray_u8.shape), ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, dst=_aligned_float32(gray_u8.shape), ksize=3)
    grad = cv2.magnitude(gx, gy, _aligned_float32(gray_u8.shape))
    border = cv2.subtract(cv2.dilate(placed, _kernel(1)), cv2.erode(placed, _kernel(1)))
    border_bool = border != 0
    if border_bool.any():
        bgrad = grad[border_bool]
        denom = max(ring_gray_std, 1.0)
        mean = bgrad.mean()
        border_grad_mean = float(mean / denom)
        border_grad_std = float(bgrad.std() / denom)
        border_grad_raw = float(mean)
        border_grad_p80, = _percentiles(bgrad, 80)
    else:
        border_grad_mean = border_grad_std = border_grad_raw = border_grad_p80 = 0.0

    # --- 4. 沿骨架双侧吸光差 ---
    origin = (mask.box[0] - box[0], mask.box[1] - box[1])
    ef, drops = edge_measurements(patch, placed, skeleton, origin, scale, cfg, edge_feat,
                                  distance=distance, ring=ring_bool)

    if ef is not None and drops is not None:
        edge_valid = 1.0
        edge_ratio = float(ef.ratio)
        edge_asym = float(ef.asym)
        edge_chroma = float(ef.gray)
        edge_side_ok = float(ef.side_ok)
        stronger = drops.max(axis=1)
        weaker = drops.min(axis=1)
        weaker_med = float(np.median(weaker))
        weaker_p25, weaker_p75 = _percentiles(weaker, 25, 75)
        weaker_std = float(weaker.std())
        stronger_med = float(np.median(stronger))
        side_diff_med = float(np.median(stronger - weaker))
        weaker_gt_003_frac = float(np.mean(weaker > 0.03))
        weaker_gt_006_frac = float(np.mean(weaker > 0.06))
        weaker_neg_frac = float(np.mean(weaker < 0.0))
    else:
        edge_valid = 0.0
        edge_ratio = edge_asym = edge_chroma = edge_side_ok = 0.0
        weaker_med = weaker_p25 = weaker_p75 = weaker_std = 0.0
        stronger_med = side_diff_med = 0.0
        weaker_gt_003_frac = weaker_gt_006_frac = weaker_neg_frac = 0.0

    return {
        "span_mm": span_mm,
        "area_mm2": area_mm2,
        "skel_len_mm": skel_len_mm,
        "fill": fill,
        "tort": tort,
        "width_mean_mm": width_mean_mm,
        "width_p50_mm": width_p50_mm,
        "width_p90_mm": width_p90_mm,
        "width_cv": width_cv,
        "solidity": solidity,
        "min_rect_aspect": min_rect_aspect,
        "rect_fill": rect_fill,
        "n_components": n_components,
        "skel_branch_ratio": skel_branch_ratio,
        "skel_end_ratio": skel_end_ratio,
        "abs_mean": abs_mean,
        "abs_p25": abs_p25,
        "abs_p50": abs_p50,
        "abs_p80": abs_p80,
        "abs_p90": abs_p90,
        "abs_std": abs_std,
        "abs_min": abs_min,
        "abs_dark_frac_008": abs_dark_frac_008,
        "abs_dark_frac_015": abs_dark_frac_015,
        "abs_b_p50": abs_b_p50,
        "abs_g_p50": abs_g_p50,
        "abs_r_p50": abs_r_p50,
        "abs_b_p80": abs_b_p80,
        "abs_g_p80": abs_g_p80,
        "abs_r_p80": abs_r_p80,
        "abs_b_minus_r_p50": abs_b_minus_r_p50,
        "abs_b_minus_r_p80": abs_b_minus_r_p80,
        "abs_g_minus_r_p50": abs_g_minus_r_p50,
        "abs_g_minus_r_p80": abs_g_minus_r_p80,
        "dL_med": dL_med,
        "da_med": da_med,
        "db_med": db_med,
        "dChroma_med": dChroma_med,
        "dChroma_p80": dChroma_p80,
        "dS_med": dS_med,
        "dS_p80": dS_p80,
        "core_S_p80": core_S_p80,
        "ring_L_med": ring_L_med,
        "core_L_p20": core_L_p20,
        "core_L_med": core_L_med,
        "ring_gray_std": ring_gray_std,
        "ring_gray_p90_minus_p10": ring_gray_p90_minus_p10,
        "inside_gray_std": inside_gray_std,
        "border_grad_mean": border_grad_mean,
        "border_grad_std": border_grad_std,
        "border_grad_raw": border_grad_raw,
        "border_grad_p80": border_grad_p80,
        "edge_valid": edge_valid,
        "edge_ratio": edge_ratio,
        "edge_asym": edge_asym,
        "edge_chroma": edge_chroma,
        "edge_side_ok": edge_side_ok,
        "weaker_med": weaker_med,
        "weaker_p25": weaker_p25,
        "weaker_p75": weaker_p75,
        "weaker_std": weaker_std,
        "stronger_med": stronger_med,
        "side_diff_med": side_diff_med,
        "weaker_gt_003_frac": weaker_gt_003_frac,
        "weaker_gt_006_frac": weaker_gt_006_frac,
        "weaker_neg_frac": weaker_neg_frac,
    }
