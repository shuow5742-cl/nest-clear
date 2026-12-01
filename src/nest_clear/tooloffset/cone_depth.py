"""标定尖下针标定核心算法：锥尖 ROI 清晰度（Tenengrad + ERF）、Tenengrad 峰拟合、Z 逼近三点外推接触 Z 与 160 平面汇总。"""
from __future__ import annotations

from collections.abc import Iterator
import csv
from dataclasses import dataclass
from itertools import chain
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfinv

from nest_clear.guard import GuardError
from nest_clear.tooloffset.alignment import evaluate_collision_gap, view_gap_mm

# ERF 10%–90% 宽度与高斯模糊标准差 sigma 的换算系数：2 * sqrt(2) * erfinv(0.8)
ERF_10_90_FACTOR = float(2.0 * math.sqrt(2.0) * erfinv(0.8))

OUT_OF_RANGE_MSG = "清晰度峰在 Z 范围外"


@dataclass(frozen=True)
class ConeDepthConfig:
    z_min_mm: float = -42.0
    z_max_mm: float = 0.0
    coarse_half_range_mm: float = 3.0  # T129 起废弃
    coarse_step_mm: float = 0.2  # T129 起废弃
    search_step_mm: float = 0.5
    search_after_peak_steps: int = 3
    search_drop_ratio: float = 0.10
    medium_half_range_mm: float = 1.5
    medium_step_mm: float = 0.1
    fine_half_range_mm: float = 0.6
    fine_expand_half_range_mm: float = 1.5
    fine_step_mm: float = 0.05
    fine_min_drop_ratio: float = 0.03
    fit_min_r2: float = 0.8
    frames_per_step: int = 5
    frame_cv_max: float = 0.02
    max_scan_steps: int = 200
    sat_max_fraction: float = 0.01
    exposure_max_tries: int = 5
    exposure_min_us: float = 500.0
    roi_radius_px: int = 60
    track_search_px: int = 80
    saturation_level: int = 250
    boundary_margin_mm: float = 0.3
    min_peak_valley_ratio: float = 1.15  # T129 起废弃
    approach_max_step_mm: float = 0.5
    approach_fine_gap_mm: float = 1.0
    approach_fine_step_mm: float = 0.1
    approach_target_gaps_mm: tuple[float, ...] = (0.6, 0.4, 0.2)
    approach_stop_tol_mm: float = 0.05
    min_safe_predicted_gap_mm: float = 0.15
    max_approach_steps: int = 40
    board_thickness_mm: float | None = None
    board_thickness_sign: float = -1.0

    @classmethod
    def from_mapping(cls, raw: dict | ConeDepthConfig | None) -> ConeDepthConfig:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            return cls()
        kwargs: dict[str, Any] = {}
        for name in cls.__dataclass_fields__:
            if name in raw:
                val = raw[name]
                if name == "approach_target_gaps_mm" and isinstance(val, (list, tuple)):
                    val = tuple(float(v) for v in val)
                kwargs[name] = val
        return cls(**kwargs)


def extract_cone_roi(
    image: np.ndarray,
    center_uv: tuple[float, float],
    radius_px: int = 60,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """以锥尖为中心截取正方形 ROI（边界自动裁剪），返回 (roi, (x0, y0, x1, y1))。"""
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    r = max(4, int(radius_px))
    cx, cy = int(round(float(center_uv[0]))), int(round(float(center_uv[1])))
    x0 = max(0, cx - r)
    y0 = max(0, cy - r)
    x1 = min(w, cx + r + 1)
    y1 = min(h, cy + r + 1)
    if x1 - x0 < 9 or y1 - y0 < 9:
        raise ValueError(f"锥尖 ROI 过小：center={center_uv}, radius={radius_px}, image=({w},{h})")
    return arr[y0:y1, x0:x1], (x0, y0, x1, y1)


def cone_saturation_mask(roi: np.ndarray, level: int) -> np.ndarray:
    return np.any(roi >= level, axis=2) if roi.ndim == 3 else roi >= level


def _estimate_profile_erf_width(
    vals: np.ndarray,
    t: np.ndarray,
    *,
    min_contrast: float,
) -> float | None:
    """沿边缘法向 1D 灰度剖面拟合 ERF 10%–90% 宽度（px）。"""
    n = len(vals)
    if n < 16:
        return None
    low = float(np.median(vals[:6]))
    high = float(np.median(vals[-6:]))
    span = high - low
    if not math.isfinite(span) or span < min_contrast:
        return None
    norm = (vals - low) / span
    # 找最靠近中心 (t=0) 的 0.5 过零点，提取其单调上升主过渡段。
    mid_idx = n // 2
    cross = np.flatnonzero((norm[:-1] <= 0.5) & (norm[1:] >= 0.5))
    if len(cross) == 0:
        return None
    c_idx = int(cross[int(np.argmin(np.abs(cross - mid_idx)))])

    # 向左/右扩展至离开 [0.10, 0.90] 或失去单调趋势
    left = c_idx
    while left > 0 and norm[left] > 0.10 and norm[left - 1] <= norm[left] + 0.03:
        left -= 1
    right = c_idx + 1
    while right < n - 1 and norm[right] < 0.90 and norm[right + 1] >= norm[right] - 0.03:
        right += 1

    seg_t = t[left:right + 1]
    seg_p = norm[left:right + 1]
    in_band = (seg_p >= 0.10) & (seg_p <= 0.90)
    if int(np.count_nonzero(in_band)) >= 3:
        bt = seg_t[in_band]
        bp = np.clip(seg_p[in_band], 0.02, 0.98)
        y = math.sqrt(2.0) * erfinv(2.0 * bp - 1.0)
        slope, _ = np.polyfit(bt, y, 1)
        if math.isfinite(slope) and slope > 1e-4:
            sigma = 1.0 / float(slope)
            width = ERF_10_90_FACTOR * sigma
            if 0.3 <= width <= 25.0:
                return float(width)

    # 回退到线性插值 10%–90% 宽度
    lo_inds = np.flatnonzero(seg_p >= 0.10)
    hi_inds = np.flatnonzero(seg_p >= 0.90)
    if len(lo_inds) == 0 or len(hi_inds) == 0:
        return None
    i0, i1 = int(lo_inds[0]), int(hi_inds[0])
    if i0 <= 0 or i1 <= i0:
        return None
    a0, b0 = seg_p[i0 - 1], seg_p[i0]
    t10 = float(seg_t[i0 - 1] + (0.10 - a0) / (b0 - a0) * (seg_t[i0] - seg_t[i0 - 1])) if b0 > a0 else float(seg_t[i0])
    a1, b1 = seg_p[i1 - 1], seg_p[i1]
    t90 = float(seg_t[i1 - 1] + (0.90 - a1) / (b1 - a1) * (seg_t[i1] - seg_t[i1 - 1])) if b1 > a1 else float(seg_t[i1])
    width = t90 - t10
    if 0.3 <= width <= 25.0:
        return float(width)
    return None


def cone_roi_metrics(
    image: np.ndarray,
    center_uv: tuple[float, float],
    *,
    radius_px: int = 60,
    saturation_level: int = 250,
) -> dict[str, Any]:
    """剔除饱和像素（>=saturation_level）后计算锥尖 ROI 的 Tenengrad 与 ERF 边缘宽度。"""
    roi, box = extract_cone_roi(image, center_uv, radius_px=radius_px)
    sat_mask = cone_saturation_mask(roi, saturation_level)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    sat_frac = float(np.mean(sat_mask))
    gray_f = gray.astype(np.float64)

    # 3×3 膨胀饱和掩膜，保证 Sobel 梯度不混入任何饱和像素
    sat_u8 = sat_mask.astype(np.uint8)
    sat_dilated = cv2.dilate(sat_u8, np.ones((3, 3), np.uint8)) > 0
    valid = ~sat_dilated
    valid[0, :] = False
    valid[-1, :] = False
    valid[:, 0] = False
    valid[:, -1] = False

    valid_pixels = gray_f[valid]
    if valid_pixels.size < 16:
        raise GuardError("CONEDEPTH-SATURATED", "锥尖 ROI 有效非饱和像素不足", "锥尖清晰度计算", "检查主相机曝光与照明。")
    roi_mean = float(np.mean(valid_pixels))
    roi_p99 = float(np.percentile(valid_pixels, 99))
    if roi_mean <= 0.0:
        raise GuardError("CONEDEPTH-DARK", "锥尖 ROI 非饱和区域平均灰度为零", "锥尖清晰度计算", "检查主相机光源与曝光。")

    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    tenengrad = float(np.mean(grad_sq[valid])) / (roi_mean * roi_mean)

    # 沿强边缘法向采样 1D 剖面估计 ERF 边缘宽度（自动跳过触及饱和像素的剖面）
    mag = np.sqrt(grad_sq)
    valid_mag = mag[valid]
    p98 = float(np.percentile(valid_mag, 98)) if valid_mag.size else 0.0
    grad_thr = max(2.0, 0.35 * p98)
    candidates = valid & (mag >= grad_thr)
    coords = np.argwhere(candidates)
    if len(coords) > 200:
        step = max(1, len(coords) // 200)
        coords = coords[::step]

    roi_contrast = float(np.percentile(valid_pixels, 95) - np.percentile(valid_pixels, 5))
    min_prof_contrast = max(6.0, 0.20 * roi_contrast)
    f32 = gray.astype(np.float32)
    sat_f32 = sat_u8.astype(np.float32)
    half_len = min(14.0, max(6.0, float(min(roi.shape[:2])) * 0.22))
    t = np.arange(-half_len, half_len + 1e-6, 0.25, dtype=np.float32)
    h_r, w_r = gray.shape
    widths: list[float] = []
    for yy, xx in coords:
        m = float(mag[yy, xx])
        if m <= 1e-6:
            continue
        nx = float(gx[yy, xx]) / m
        ny = float(gy[yy, xx]) / m
        xs = (xx + t * nx).astype(np.float32)
        ys = (yy + t * ny).astype(np.float32)
        if xs.min() < 0.0 or ys.min() < 0.0 or xs.max() > w_r - 1.0 or ys.max() > h_r - 1.0:
            continue
        sat_prof = cv2.remap(sat_f32, xs.reshape(1, -1), ys.reshape(1, -1), cv2.INTER_LINEAR).ravel()
        if float(np.max(sat_prof)) > 0.01:
            continue
        vals = cv2.remap(f32, xs.reshape(1, -1), ys.reshape(1, -1), cv2.INTER_LINEAR).ravel().astype(np.float64)
        w_px = _estimate_profile_erf_width(vals, t.astype(np.float64), min_contrast=min_prof_contrast)
        if w_px is not None:
            widths.append(w_px)

    erf_width_px = float(np.median(widths)) if widths else None
    erf_sharpness = (1.0 / erf_width_px) if (erf_width_px is not None and erf_width_px > 0) else None
    return {
        "tenengrad": tenengrad,
        "erf_width_px": erf_width_px,
        "erf_sharpness": erf_sharpness,
        "valid_profiles": len(widths),
        "saturated_fraction": sat_frac,
        "roi_mean": roi_mean,
        "roi_p99": roi_p99,
        "roi_box": list(box),
    }


def measure_cone_focus_frames(
    frames: Sequence[np.ndarray],
    centers_uv: Sequence[tuple[float, float]],
    *,
    radius_px: int = 60,
    saturation_level: int = 250,
) -> dict[str, Any]:
    """对同一 Z 位置多帧分别计算指标，取中位数汇总。"""
    per_frame = [
        cone_roi_metrics(frame, center_uv, radius_px=radius_px, saturation_level=saturation_level)
        for frame, center_uv in zip(frames, centers_uv, strict=True)
    ]
    ten_vals = [f["tenengrad"] for f in per_frame if f["tenengrad"] is not None]
    erf_vals = [f["erf_width_px"] for f in per_frame if f["erf_width_px"] is not None]
    ten_med = float(np.median(ten_vals)) if ten_vals else None
    erf_w_med = float(np.median(erf_vals)) if erf_vals else None
    erf_s_med = (1.0 / erf_w_med) if (erf_w_med is not None and erf_w_med > 0) else None
    return {
        "tenengrad": ten_med,
        "frame_cv": float(np.std(ten_vals) / np.mean(ten_vals)) if ten_vals and np.mean(ten_vals) > 0 else None,
        "erf_width_px": erf_w_med,
        "erf_sharpness": erf_s_med,
        "valid_profiles": int(np.median([f["valid_profiles"] for f in per_frame])) if per_frame else 0,
        "saturated_fraction": float(np.mean([f["saturated_fraction"] for f in per_frame])) if per_frame else 0.0,
        "roi_mean": float(np.median([f["roi_mean"] for f in per_frame])) if per_frame else 0.0,
        "roi_p99": float(np.median([f["roi_p99"] for f in per_frame])) if per_frame else 0.0,
        "roi_box": per_frame[len(per_frame) // 2]["roi_box"] if per_frame else None,
        "frame_count": len(per_frame),
        "per_frame": per_frame,
    }


def fit_hyperbola_width(z: Sequence[float], widths: Sequence[float]) -> dict[str, Any] | None:
    """用双曲线模型 w(z) = sqrt(w0^2 + k^2 * (z - z_peak)^2) 拟合 ERF 边缘宽度曲线。"""
    z_arr = np.asarray(z, dtype=float)
    w_arr = np.asarray(widths, dtype=float)
    mask = np.isfinite(z_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    z_arr = z_arr[mask]
    w_arr = w_arr[mask]
    if len(z_arr) < 3:
        return None
    order = np.argsort(z_arr)
    z_arr, w_arr = z_arr[order], w_arr[order]
    min_idx = int(np.argmin(w_arr))
    z_min_s, z_max_s = float(z_arr[0]), float(z_arr[-1])
    if min_idx in (0, len(z_arr) - 1):
        return None

    # 初值：对 w^2 做二次拟合
    z0_init = float(z_arr[min_idx])
    w0_init = float(w_arr[min_idx])
    x = z_arr - z0_init
    w2 = w_arr * w_arr
    c0, c1, c2 = np.polynomial.polynomial.polyfit(x, w2, 2)
    if c2 > 1e-9:
        z_cand = z0_init - float(c1) / (2.0 * float(c2))
        if z_min_s < z_cand < z_max_s:
            z0_init = z_cand
        k_init = math.sqrt(float(c2))
    else:
        span_z = max(float(z_max_s - z_min_s) * 0.5, 0.1)
        dw2 = max(float(np.max(w2) - w0_init * w0_init), 1e-4)
        k_init = math.sqrt(dw2) / span_z

    def resid(params: np.ndarray) -> np.ndarray:
        zp, w0, k = params
        pred = np.sqrt(w0 * w0 + (k * (z_arr - zp)) ** 2)
        return pred - w_arr

    try:
        sol = least_squares(
            resid,
            x0=np.array([z0_init, max(w0_init, 0.1), max(k_init, 0.05)], dtype=float),
            bounds=([z_min_s, 0.05, 1e-4], [z_max_s, float(np.max(w_arr)) * 2.0, 1e4]),
            loss="soft_l1",
        )
    except Exception:
        return None
    zp, w0, k = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]))
    if not (z_min_s < zp < z_max_s) or not all(math.isfinite(v) for v in (zp, w0, k)):
        return None
    pred = np.sqrt(w0 * w0 + (k * (z_arr - zp)) ** 2)
    err = w_arr - pred
    rms = float(np.sqrt(np.mean(err * err)))
    ss_tot = float(np.sum((w_arr - np.mean(w_arr)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / ss_tot) if ss_tot > 0.0 else None
    return {
        "method": "hyperbola",
        "z_peak": zp,
        "w0_px": w0,
        "k_px_per_mm": k,
        "residual_rms_px": rms,
        "r2": r2,
    }


def fit_tenengrad_peak(rows: Sequence[dict]) -> dict | None:
    """在局部窗口拟合二次曲线，使用实际 Z 并中心化、缩放以改善条件数。"""
    z = np.array([row["z_actual"] for row in rows], dtype=float)
    y = np.array([row["tenengrad"] for row in rows], dtype=float)
    if len(np.unique(z)) < 4 or not np.all(np.isfinite(z)) or not np.all(np.isfinite(y)) or np.ptp(y) <= 0:
        return None
    center = float((z.min() + z.max()) / 2)
    scale = float(np.ptp(z) / 2)
    x = (z - center) / scale
    design = np.column_stack((np.ones_like(x), x, x * x))
    coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    c, b, a = coeff
    if rank != 3 or a >= 0:
        return None
    vertex = -b / (2 * a)
    if not -1 < vertex < 1:
        return None
    rss = float(np.sum((y - design @ coeff) ** 2))
    # 残差方差 × (XᵀX)⁻¹，再对顶点 -b/(2a) 做一阶误差传播（1σ）。
    inverse = np.linalg.pinv(design)
    cov = (rss / (len(z) - 3)) * (inverse @ inverse.T)
    gradient = np.array([0.0, -1 / (2 * a), -vertex / a]) * scale
    variance = float(gradient @ cov @ gradient)
    if not math.isfinite(variance):
        return None
    sigma = math.sqrt(max(0.0, variance))
    return {
        "method": "quadratic",
        "z_peak": float(center + scale * vertex),
        "peak_value": float(c + b * vertex + a * vertex**2),
        "r2": float(1.0 - rss / np.sum((y - np.mean(y)) ** 2)),
        "z_uncertainty_mm": sigma,
        "uncertainty_method": "residual_covariance_delta_method_1sigma",
        "coefficients": coeff.tolist(),
        "z_center_mm": center,
        "z_scale_mm": scale,
        "scan_z_bounds_mm": [float(z.min()), float(z.max())],
    }


def fit_cone_focus_curve(rows: Sequence[dict], *, config: ConeDepthConfig, scan_rows: Sequence[dict]) -> dict:
    """细扫 Tenengrad 决定峰位；ERF 双曲线仅供参考。"""
    ordered = sorted(rows, key=lambda row: row["z_actual"])
    ten = fit_tenengrad_peak(ordered)
    erf_rows = [row for row in ordered if row.get("erf_width_px") is not None]
    erf = fit_hyperbola_width([row["z_actual"] for row in erf_rows], [row["erf_width_px"] for row in erf_rows])
    cv = [row["frame_cv"] for row in scan_rows]
    cv_median = float(np.median(cv)) if cv and all(v is not None and math.isfinite(v) for v in cv) else None
    failure_reasons = []
    if cv_median is None:
        failure_reasons.append("画面不稳定：缺少有效的多帧 Tenengrad 重复性数据")
    elif cv_median > config.frame_cv_max:
        failure_reasons.append(f"画面不稳定：Tenengrad 帧间 CV 中位数 {cv_median:.2%} > {config.frame_cv_max:.2%}")

    drop_ok = False
    if ten is None:
        failure_reasons.append("Tenengrad 细扫未拟合出区间内的峰")
    else:
        peak = ten["z_peak"]
        limit = (1 - config.fine_min_drop_ratio) * ten["peak_value"]
        endpoints = (ordered[0]["tenengrad"], ordered[-1]["tenengrad"])
        drop_ok = bool(max(endpoints) <= limit)
        if not drop_ok:
            failure_reasons.append(f"Tenengrad 细扫两端未各下降 {config.fine_min_drop_ratio:.1%}（端点 {endpoints[0]:.4g}/{endpoints[1]:.4g}，上限 {limit:.4g}）")
        if ten["r2"] < config.fit_min_r2:
            failure_reasons.append(f"Tenengrad 拟合 R²={ten['r2']:.3f} < {config.fit_min_r2:g}")
        if min(peak - config.z_min_mm, config.z_max_mm - peak) < config.boundary_margin_mm:
            failure_reasons.append(f"峰位 Z={peak:.4f} mm 距 Z 边界不足 {config.boundary_margin_mm:g} mm")

    ok = not failure_reasons
    return {
        "ok": ok,
        "reason": "；".join(failure_reasons),
        "primary_metric": "tenengrad",
        "z_cone_cam": ten["z_peak"] if ok else None,
        "z_uncertainty_mm": ten["z_uncertainty_mm"] if ten else None,
        "endpoint_drop_ok": drop_ok,
        "frame_cv_median": cv_median,
        "tenengrad": ten,
        "erf": {"usage": "仅参考", "z_peak": erf["z_peak"] if erf else None, "hyperbola": erf},
    }


def _build_z_grid(z_center: float, half_range: float, step: float, z_min: float, z_max: float) -> Iterator[float]:
    """在允许范围内从高到低生成采样位置，包含两端。"""
    lo = max(z_min, z_center - half_range)
    hi = min(z_max, z_center + half_range)
    index = 0
    while hi - index * step > lo + 1e-7:
        yield hi - index * step
        index += 1
    yield lo


def _plc_z_bound(z: float, toward: float) -> float:
    """取 PLC REAL32 可表示且在范围内的端点。"""
    encoded = np.float32(z)
    if (float(encoded) - z) * toward < 0:
        encoded = np.nextafter(encoded, np.float32(math.copysign(math.inf, toward)))
    return float(encoded)


class ConeFocusScanSession:
    """从首个 90 实测位置开始搜峰，再中扫与细扫。"""

    def __init__(self, config: ConeDepthConfig | dict | None = None) -> None:
        self.cfg = ConeDepthConfig.from_mapping(config)
        self.phase = "detect"
        self.initial_xy: tuple[float, float] | None = None
        self.initial_z: float | None = None
        self.roi_center_uv: tuple[float, float] | None = None
        self.target_pose: tuple[float, float, float] | None = None
        self.rows: list[dict] = []
        self.search_rows: list[dict] = []
        self.medium_rows: list[dict] = []
        self.fine_rows: list[dict] = []
        self.search_direction: int | None = None
        self.medium_fit: dict | None = None
        self.fine_fit: dict | None = None
        self.fine_expanded = False
        self.fine_center: float | None = None
        self.scan_targets: Iterator[float] = iter(())
        self.z_min = _plc_z_bound(self.cfg.z_min_mm, 1)
        self.z_max = _plc_z_bound(self.cfg.z_max_mm, -1)
        self.exposure_tries = 0
        self.exposure_us: float | None = None
        self.saturated_fraction: float | None = None
        self.exposure_warning: str | None = None
        self.z_cone_cam: float | None = None
        self.failure: str | None = None

    def start_search(self, actual_xyz, tip_uv, image_size):
        """锁定首个 90 停稳的 XY，并在该位置采搜索基准点。"""
        w, h = image_size
        u, v = map(float, tip_uv)
        margin = self.cfg.roi_radius_px + 40
        if not (margin <= u <= w - 1 - margin and margin <= v <= h - 1 - margin):
            raise GuardError(
                "CONEDEPTH-CONE-DETECT",
                "锥尖靠近画面边缘，请调整 PLC 90 拍照位置",
                "90 标定锥尖识别",
                f"请让锥尖距画面边缘至少 {margin} px。",
            )
        self.roi_center_uv = (u, v)
        self.initial_xy = tuple(actual_xyz[:2])
        self.initial_z = float(actual_xyz[2])
        self.phase = "search"

    def _fail(self, reason: str) -> str:
        self.failure = reason
        self.phase = "failed"
        self.target_pose = None
        return "failed"

    def _move(self, z: float) -> str:
        if len(self.rows) >= self.cfg.max_scan_steps:
            return self._fail(f"清晰度扫描已达到最大步数 {self.cfg.max_scan_steps}")
        self.target_pose = (*self.initial_xy, z)
        return "move"

    def _next_search(self) -> str:
        cfg = self.cfg
        start = self.search_rows[0]
        lo, hi = self.z_min, self.z_max
        bounds = {-1: lo, 1: hi}
        if self.search_direction is None:
            # 正反各探两步，边界较近时合并重复目标。
            for direction in (1, -1):
                for steps in (1, 2):
                    z = min(hi, max(lo, self.initial_z + direction * steps * cfg.search_step_mm))
                    if not any(abs(row["z_cmd"] - z) < 1e-7 for row in self.search_rows):
                        return self._move(z)

            def rise(direction):
                side = [row for row in self.search_rows if direction * (row["z_actual"] - start["z_actual"]) > 1e-7]
                if not side:
                    return -math.inf
                return max((row["tenengrad"] - start["tenengrad"]) /
                           abs(row["z_actual"] - start["z_actual"]) for row in side)

            rises = {direction: rise(direction) for direction in (1, -1)}
            if max(rises.values()) > 0:
                self.search_direction = max(rises, key=rises.get)
            else:
                # 起点已经在峰附近时，选可取得足够峰后点的一侧。
                self.search_direction = max(bounds, key=lambda direction: direction * (bounds[direction] - self.initial_z))

        peak_score = max(row["tenengrad"] for row in self.search_rows)
        peak_zs = [row["z_actual"] for row in self.search_rows if row["tenengrad"] == peak_score]
        limit = (1 - cfg.search_drop_ratio) * peak_score
        # 先检查上升方向的峰后点，再检查峰前侧降幅。补扫发现新高点时重新夹峰。
        for direction in (self.search_direction, -self.search_direction):
            peak_edge = max(direction * z for z in peak_zs)
            tail = [row for row in self.search_rows if direction * row["z_actual"] > peak_edge]
            required = cfg.search_after_peak_steps if direction == self.search_direction else 1
            if (len(tail) >= required
                    and all(row["tenengrad"] < peak_score for row in tail)
                    and min(row["tenengrad"] for row in tail) <= limit):
                continue
            edge = max((row["z_cmd"] for row in self.search_rows), key=lambda z: direction * z)
            if abs(edge - bounds[direction]) < 1e-7:
                label = "往上" if direction == 1 else "往下"
                bound = cfg.z_max_mm if direction == 1 else cfg.z_min_mm
                return self._fail(f"{OUT_OF_RANGE_MSG}（{label}），到达 {bound:g} mm 仍未夹住 Tenengrad 峰")
            next_z = min(hi, max(lo, edge + direction * cfg.search_step_mm))
            return self._move(next_z)
        self.phase = "medium"
        center = (min(peak_zs) + max(peak_zs)) / 2
        self.scan_targets = _build_z_grid(center, cfg.medium_half_range_mm, cfg.medium_step_mm, lo, hi)
        return self._move(next(self.scan_targets))

    def add_scan_sample(
        self,
        actual_xyz: tuple[float, float, float],
        metrics: dict[str, Any],
        *,
        roi_center_uv: tuple[float, float],
        track_ok: bool,
        raw_paths: Sequence[str | None] = (),
        overlay_path: str | None = None,
    ) -> str:
        self.roi_center_uv = roi_center_uv
        row = {
            "pass": self.phase,
            "z_cmd": self.target_pose[2] if self.target_pose is not None else actual_xyz[2],
            "z_actual": float(actual_xyz[2]),
            "x_actual": float(actual_xyz[0]),
            "y_actual": float(actual_xyz[1]),
            "roi_u": roi_center_uv[0],
            "roi_v": roi_center_uv[1],
            "track_ok": track_ok,
            "tenengrad": metrics.get("tenengrad"),
            "frame_cv": metrics.get("frame_cv"),
            "frame_count": metrics.get("frame_count"),
            "erf_width_px": metrics.get("erf_width_px"),
            "erf_sharpness": metrics.get("erf_sharpness"),
            "valid_profiles": metrics.get("valid_profiles", 0),
            "saturated_fraction": metrics.get("saturated_fraction", 0.0),
            "roi_mean": metrics.get("roi_mean", 0.0),
            "roi_p99": metrics.get("roi_p99", 0.0),
            "raw_paths": list(raw_paths),
            "overlay_path": overlay_path,
        }
        phase_rows = {"search": self.search_rows, "medium": self.medium_rows, "fine": self.fine_rows}
        phase_rows[self.phase].append(row)
        self.rows.append(row)
        score = row["tenengrad"]
        if score is None or not math.isfinite(score) or score < 0:
            return self._fail("Tenengrad 采样值无效")
        if self.phase == "search":
            return self._next_search()
        z = next(self.scan_targets, None)
        if z is not None:
            return self._move(z)

        cfg = self.cfg
        if self.phase == "medium":
            raw_peak = max(self.medium_rows, key=lambda entry: entry["tenengrad"])["z_actual"]
            # 只用峰顶附近的中扫点定位细扫窗口，避免较宽窗口的两翼拉偏顶点。
            local = [entry for entry in self.medium_rows
                     if abs(entry["z_actual"] - raw_peak) <= max(0.5, 2.1 * cfg.medium_step_mm)]
            self.medium_fit = fit_tenengrad_peak(local)
            self.fine_center = self.medium_fit["z_peak"] if self.medium_fit else raw_peak
            self.phase = "fine"
            self.scan_targets = _build_z_grid(self.fine_center, cfg.fine_half_range_mm, cfg.fine_step_mm,
                                              self.z_min, self.z_max)
            return self._move(next(self.scan_targets))

        self.fine_fit = fit_cone_focus_curve(self.fine_rows, config=cfg, scan_rows=self.rows)
        if not self.fine_fit["endpoint_drop_ok"] and not self.fine_expanded:
            lo = min(row["z_cmd"] for row in self.fine_rows)
            hi = max(row["z_cmd"] for row in self.fine_rows)
            expanded_lo = max(self.z_min, self.fine_center - cfg.fine_expand_half_range_mm)
            expanded_hi = min(self.z_max, self.fine_center + cfg.fine_expand_half_range_mm)
            upper = _build_z_grid(self.fine_center, cfg.fine_expand_half_range_mm, cfg.fine_step_mm,
                                  hi, expanded_hi)
            lower = _build_z_grid(self.fine_center, cfg.fine_expand_half_range_mm, cfg.fine_step_mm,
                                  expanded_lo, lo - cfg.fine_step_mm)
            self.scan_targets = chain(
                (z for z in upper if z > hi + 1e-7),
                (z for z in lower if z < lo - 1e-7),
            )
            z = next(self.scan_targets, None)
            if z is not None:
                self.fine_expanded = True
                return self._move(z)
        if not self.fine_fit["ok"]:
            return self._fail(self.fine_fit["reason"])
        self.z_cone_cam = self.fine_fit["z_cone_cam"]
        self.phase = "done"
        self.target_pose = None
        return "done"


def fit_contact_z(
    stops: Sequence[dict],
    *,
    jacobians: dict[str, Any] | None = None,
    scales_um_per_px: dict[str, float] | None = None,
) -> dict[str, Any]:
    """每路对“间隙(px) vs 模组 Z(mm)”做直线拟合外推到 gap_px=0 得 Z_touch。"""
    if len(stops) < 2:
        raise ValueError(f"外推接触 Z 至少需要 2 个停稳点，实际仅 {len(stops)} 个")
    z_vals = np.array([float(s["actual_xyz"][2]) for s in stops], dtype=float)
    if float(np.ptp(z_vals)) < 1e-4:
        raise ValueError("逼近停稳点 Z 坐标无变化，无法拟合接触 Z")

    per_view: dict[str, dict[str, Any]] = {}
    for view in ("front", "side"):
        g_vals = np.array([float(s["gap_px"][view]) for s in stops], dtype=float)
        slope, intercept = np.polyfit(z_vals, g_vals, 1)
        slope = float(slope)
        intercept = float(intercept)
        if not math.isfinite(slope) or abs(slope) < 1e-6:
            raise ValueError(f"{view} 视图间隙斜率退化（slope={slope} px/mm）")
        z_touch_v = -intercept / slope
        pred = slope * z_vals + intercept
        err = g_vals - pred
        rms_px = float(np.sqrt(np.mean(err * err)))
        rms_mm = float(rms_px / abs(slope))
        ss_tot = float(np.sum((g_vals - np.mean(g_vals)) ** 2))
        r2 = float(1.0 - np.sum(err * err) / ss_tot) if ss_tot > 0.0 else 1.0

        jac_dv_dz = None
        slope_vs_jac_pct = None
        if jacobians and view in jacobians and jacobians[view] is not None:
            j = np.asarray(jacobians[view], dtype=float)
            jac_dv_dz = float(-j[1, 2])
            if abs(jac_dv_dz) > 1e-6:
                slope_vs_jac_pct = float((slope - jac_dv_dz) / abs(jac_dv_dz) * 100.0)

        scale_px_per_mm = None
        slope_vs_scale_pct = None
        if scales_um_per_px and view in scales_um_per_px and scales_um_per_px[view]:
            scale_px_per_mm = float(1000.0 / float(scales_um_per_px[view]))
            slope_vs_scale_pct = float((abs(slope) - scale_px_per_mm) / scale_px_per_mm * 100.0)

        per_view[view] = {
            "z_touch_mm": float(z_touch_v),
            "slope_px_per_mm": slope,
            "intercept_px": intercept,
            "residual_rms_px": rms_px,
            "residual_rms_mm": rms_mm,
            "r2": r2,
            "jacobian_slope_px_per_mm": jac_dv_dz,
            "slope_vs_jacobian_pct": slope_vs_jac_pct,
            "scale_px_per_mm": scale_px_per_mm,
            "slope_vs_scale_pct": slope_vs_scale_pct,
            "points": [
                {"z_mm": float(zv), "gap_px": float(gv), "residual_px": float(ev)}
                for zv, gv, ev in zip(z_vals, g_vals, err)
            ],
        }

    zf = per_view["front"]["z_touch_mm"]
    zs = per_view["side"]["z_touch_mm"]
    z_avg = 0.5 * (zf + zs)
    return {
        "z_touch_mm": float(z_avg),
        "z_touch_front_mm": float(zf),
        "z_touch_side_mm": float(zs),
        "view_diff_mm": float(zf - zs),
        "stop_count": len(stops),
        "views": per_view,
    }


class ConeApproachSession:
    """工具尖 XY 对准锥尖后执行分步 Z 下行逼近（每步 <=0.5mm，间隙 <=1.0mm 后 <=0.1mm），在 ~0.6/0.4/0.2mm 停稳采样并外推接触 Z。"""

    def __init__(
        self,
        tool: int,
        jacobians: dict[str, np.ndarray],
        config: ConeDepthConfig | dict | None = None,
        *,
        scales_um_per_px: dict[str, float] | None = None,
        clearance_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.tool = int(tool)
        self.jacobians = {k: np.asarray(v, dtype=float) for k, v in jacobians.items()}
        self.cfg = ConeDepthConfig.from_mapping(config)
        self.scales_um_per_px = scales_um_per_px
        self.clearance_kwargs = dict(clearance_kwargs or {})
        self.targets = tuple(sorted((float(g) for g in self.cfg.approach_target_gaps_mm), reverse=True))
        self.stops: list[dict] = []
        self.steps: list[dict] = []
        self.warnings: list[str] = []
        self.last_target: tuple[float, float, float] | None = None
        self.fit: dict[str, Any] | None = None
        self.p_start: tuple[float, float, float] | None = None
        self.p_final: tuple[float, float, float] | None = None
        # +1 表示模组 Z 增大时间隙增大（通常 J[1,2] < 0）
        j_front_vz = float(self.jacobians["front"][1, 2])
        self.z_up_sign = -math.copysign(1.0, j_front_vz) if abs(j_front_vz) > 1e-9 else 1.0

    def _eval_clearance(
        self,
        tool_points: dict[str, Sequence[float]],
        ref_points: dict[str, Sequence[float]],
        move_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    ):
        kwargs = {
            "scales_um_per_px": self.scales_um_per_px,
            **self.clearance_kwargs,
        }
        try:
            return evaluate_collision_gap(tool_points, ref_points, self.jacobians, move_xyz, **kwargs)
        except ValueError as exc:
            # 要求 E：逼近中两路差/残差告警只记录不报错，用不抛异常的兜底继续保守估算
            self.warnings.append(str(exc))
            per_view = {
                v: view_gap_mm(v, tool_points[v], ref_points[v], self.jacobians.get(v),
                               scales_um_per_px=self.scales_um_per_px, move_xyz=move_xyz)
                for v in ("front", "side")
            }
            from nest_clear.tooltip.ref_cone_gap import (
                JACOBIAN_MODE, avg_vertical_scale_from_jacobians, evaluate_dual_clearance, solve_joint_delta,
            )
            delta, rms = solve_joint_delta(tool_points, ref_points, self.jacobians)
            joint_gap = float(self.z_up_sign * (delta[2] + move_xyz[2]))
            ev = evaluate_dual_clearance(
                per_view["front"], per_view["side"], JACOBIAN_MODE,
                joint_gap_mm=joint_gap, joint_residual_rms_px=rms,
                avg_mm_per_px=avg_vertical_scale_from_jacobians(self.jacobians),
                raise_on_gross_error=False,
            )
            return ev, per_view

    def _record_stop(
        self,
        actual: tuple[float, float, float],
        tool_points: dict[str, Sequence[float]],
        ref_points: dict[str, Sequence[float]],
        ev,
        per_view_gap: dict[str, float],
        camera_drift: dict | None,
    ) -> None:
        gap_px = {
            view: float(ref_points[view][1] - tool_points[view][1])
            for view in ("front", "side")
        }
        self.stops.append({
            "index": len(self.stops) + 1,
            "target_gap_mm": self.targets[len(self.stops)] if len(self.stops) < len(self.targets) else None,
            "actual_xyz": [float(v) for v in actual],
            "tool_points": {k: [float(v[0]), float(v[1])] for k, v in tool_points.items()},
            "ref_points": {k: [float(v[0]), float(v[1])] for k, v in ref_points.items()},
            "gap_px": gap_px,
            "gap_mm": {k: float(v) for k, v in per_view_gap.items()},
            "conservative_gap_mm": float(ev.conservative_gap_mm),
            "clearance_eval": ev.to_dict(),
            "camera_drift": camera_drift,
        })

    def _finish_fit(self, actual: tuple[float, float, float], reason_note: str = "") -> dict[str, Any]:
        self.p_final = actual
        self.fit = fit_contact_z(
            self.stops,
            jacobians=self.jacobians,
            scales_um_per_px=self.scales_um_per_px,
        )
        return {
            "status": "done",
            "p_final": actual,
            "fit": self.fit,
            "stops": self.stops,
            "warnings": list(self.warnings),
            "note": reason_note,
        }

    def step(
        self,
        actual_xyz: tuple[float, float, float],
        tool_points: dict[str, Sequence[float]],
        ref_points: dict[str, Sequence[float]],
        *,
        camera_drift: dict | None = None,
    ) -> dict[str, Any]:
        """推进一次 Z 逼近采样；返回 move / done / collision / z_out_of_range。"""
        actual = tuple(float(v) for v in actual_xyz)
        if self.p_start is None:
            self.p_start = actual
        if not (self.cfg.z_min_mm <= actual[2] <= self.cfg.z_max_mm):
            return {
                "status": "z_out_of_range",
                "reason": f"当前 Z={actual[2]:.3f} mm 超出允许范围 [{self.cfg.z_min_mm:g}, {self.cfg.z_max_mm:g}] mm",
            }

        ev, per_view_gap = self._eval_clearance(tool_points, ref_points, (0.0, 0.0, 0.0))
        cur_gap = float(ev.conservative_gap_mm)
        floor = float(self.cfg.min_safe_predicted_gap_mm)

        # 若当前间隙已低于安全底线：已采够点则立即停下拟合，否则判碰撞风险
        if cur_gap < floor:
            if len(self.stops) >= 2:
                self.warnings.append(f"当前保守间隙 {cur_gap:.3f} mm < {floor:g} mm，停止逼近并用已有 {len(self.stops)} 点外推")
                return self._finish_fit(actual, "安全底线提前停止")
            return {
                "status": "collision",
                "reason": f"逼近碰撞风险：当前保守间隙 {cur_gap:.3f} mm < {floor:g} mm",
                "current_gap_mm": cur_gap,
                "clearance_eval": ev.to_dict(),
            }

        # 检查是否到达下一个目标停稳间隙
        if len(self.stops) < len(self.targets):
            next_target = self.targets[len(self.stops)]
            already_here = any(abs(s["actual_xyz"][2] - actual[2]) < 0.015 for s in self.stops)
            if not already_here and cur_gap <= next_target + self.cfg.approach_stop_tol_mm:
                self._record_stop(actual, tool_points, ref_points, ev, per_view_gap, camera_drift)

        # 已采齐全部目标停稳点 → 拟合接触 Z
        if len(self.stops) >= len(self.targets):
            return self._finish_fit(actual)

        if len(self.steps) >= self.cfg.max_approach_steps:
            if len(self.stops) >= 2:
                self.warnings.append(f"达到最大逼近步数 {self.cfg.max_approach_steps}，使用已有 {len(self.stops)} 点外推")
                return self._finish_fit(actual, "达到步数上限")
            return {
                "status": "collision",
                "reason": f"逼近超过 {self.cfg.max_approach_steps} 步仍未采集到足够停稳点",
                "current_gap_mm": cur_gap,
            }

        next_target = self.targets[len(self.stops)]
        need_down = max(0.0, cur_gap - next_target)
        step_cap = (
            self.cfg.approach_fine_step_mm
            if cur_gap <= self.cfg.approach_fine_gap_mm
            else self.cfg.approach_max_step_mm
        )
        # 当从 >1.0mm 跨入 <=1.0mm 时，也保证步长 <= 0.5mm 且不越过目标停稳点
        step_mm = min(need_down, step_cap)
        if step_mm < 0.01:
            # 距目标很近但略大于 stop_tol：小步到位或直接记录当前点
            step_mm = min(0.02, step_cap)

        dz = -self.z_up_sign * step_mm
        nxt = (actual[0], actual[1], actual[2] + dz)
        if not (self.cfg.z_min_mm <= nxt[2] <= self.cfg.z_max_mm):
            if len(self.stops) >= 2:
                self.warnings.append(f"下一步 Z={nxt[2]:.3f} mm 将越界，停在当前位置用已有 {len(self.stops)} 点外推")
                return self._finish_fit(actual, "Z 边界提前停止")
            return {
                "status": "z_out_of_range",
                "reason": f"下一步 Z={nxt[2]:.3f} mm 超出允许范围 [{self.cfg.z_min_mm:g}, {self.cfg.z_max_mm:g}] mm",
            }

        pred_ev, pred_views = self._eval_clearance(tool_points, ref_points, (0.0, 0.0, dz))
        pred_gap = float(pred_ev.conservative_gap_mm)
        if pred_gap < floor:
            # 任何一步预测保守间隙 < 0.15mm 不得下发（停在当前位置用已有点）
            already_here = any(abs(s["actual_xyz"][2] - actual[2]) < 0.015 for s in self.stops)
            if not already_here and cur_gap >= floor:
                self._record_stop(actual, tool_points, ref_points, ev, per_view_gap, camera_drift)
            if len(self.stops) >= 2:
                self.warnings.append(
                    f"预测保守间隙 {pred_gap:.3f} mm < {floor:g} mm，禁止继续下行，停在当前位置用已有 {len(self.stops)} 点外推"
                )
                return self._finish_fit(actual, "预测间隙触及安全底线提前停止")
            return {
                "status": "collision",
                "reason": f"逼近碰撞风险：预测保守间隙 {pred_gap:.3f} mm < {floor:g} mm 且已采点数不足（{len(self.stops)}）",
                "current_gap_mm": cur_gap,
                "predicted_gap_mm": pred_gap,
                "clearance_eval": pred_ev.to_dict(),
            }

        self.last_target = nxt
        step_entry = {
            "step": len(self.steps) + 1,
            "actual_xyz": list(actual),
            "target_xyz": list(nxt),
            "dz_mm": float(dz),
            "current_gap_mm": cur_gap,
            "predicted_gap_mm": pred_gap,
            "target_stop_gap_mm": next_target,
            "stops_collected": len(self.stops),
        }
        self.steps.append(step_entry)
        return {
            "status": "move",
            "target": nxt,
            "current_gap_mm": cur_gap,
            "predicted_gap_mm": pred_gap,
            "per_view_predicted_gap_mm": pred_views,
            "stops_collected": len(self.stops),
            "target_stop_gap_mm": next_target,
        }


def find_latest_depthcal_plane(runs_dir: str | Path) -> tuple[Path | None, dict | None]:
    """在 runs 目录下查找最新一份含有效平面方程的 160 depthcal plane.json。"""
    root = Path(runs_dir)
    if not root.exists():
        return None, None
    candidates: list[Path] = []
    for pattern in ("*/depthcal/*/plane.json", "depthcal/*/plane.json"):
        candidates.extend(root.glob(pattern))
    candidates = sorted(set(candidates), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        plane = doc.get("final") or doc.get("initial")
        if isinstance(plane, dict) and all(isinstance(plane.get(k), (int, float)) for k in ("a", "b", "c")):
            return path, doc
    return None, None


def _tray_sample_points(scan_cfg, plane_doc: dict | None = None) -> list[tuple[str, float, float]]:
    """返回料盘四角与中心 (label, x, y)。"""
    if scan_cfg is not None:
        if getattr(scan_cfg, "mode", None) == "tray" and getattr(scan_cfg, "tray", None):
            t = scan_cfg.tray
            x0, y0 = float(t["origin_xy"][0]), float(t["origin_xy"][1])
            sx, sy = float(t["size_mm"][0]), float(t["size_mm"][1])
            dx = float(t.get("x_direction", -1))
            dy = float(t.get("y_direction", 1))
            x1, y1 = x0 + dx * sx, y0 + dy * sy
            return [
                ("角1(起点)", x0, y0),
                ("角2(X端)", x1, y0),
                ("角3(Y端)", x0, y1),
                ("角4(对角)", x1, y1),
                ("中心", 0.5 * (x0 + x1), 0.5 * (y0 + y1)),
            ]
        corners = getattr(scan_cfg, "corners", None)
        if corners and len(corners) >= 3:
            p0 = np.asarray(corners[0], dtype=float)
            px = np.asarray(corners[1], dtype=float)
            py = np.asarray(corners[2], dtype=float)
            p_opp = px + py - p0
            p_ctr = 0.5 * (px + py)
            return [
                ("角1(起点)", float(p0[0]), float(p0[1])),
                ("角2(X端)", float(px[0]), float(px[1])),
                ("角3(Y端)", float(py[0]), float(py[1])),
                ("角4(对角)", float(p_opp[0]), float(p_opp[1])),
                ("中心", float(p_ctr[0]), float(p_ctr[1])),
            ]
    if isinstance(plane_doc, dict):
        bf = plane_doc.get("board_fit") or {}
        outer = bf.get("outer_corners_mm")
        ctr = bf.get("center_xy_mm")
        if outer and len(outer) == 4 and ctr and len(ctr) == 2:
            return [
                *(("角" + str(i + 1), float(c[0]), float(c[1])) for i, c in enumerate(outer)),
                ("中心", float(ctr[0]), float(ctr[1])),
            ]
    return []


def compute_pick_z_summary(
    z_cone_cam: float | None,
    z_touch: float | None,
    runs_dir: str | Path,
    *,
    scan_cfg=None,
    config: ConeDepthConfig | dict | None = None,
    default_board_thickness_mm: float = 3.15,
) -> dict[str, Any]:
    """结合最新 160 plane.json 与本次 Z_cone_cam、Z_touch 推算料盘四角+中心下针 Z（仅显示记录，不写生产）。

    符号推导：
      - 模组 Z 轴向上为正（0 为最上，-42 为最下）。
      - 相机聚焦于物理高度更高的表面时，模组 Z 更大（更靠近 0）。
      - 160 plane.json 记录的是 ChArUco 标定板上表面焦点平面 Z_board(x, y) = a*x + b*y + c。
      - 料盘盘底位于标定板上表面下方板厚 t (= 3.15 mm) 处，因此盘底等效焦点 Z 更负：
          Z_tray(x, y) = Z_board(x, y) + board_thickness_sign * t   (默认 board_thickness_sign = -1.0)
      - 相机与工具共装于同一 Z 模组，表面高度差 ΔH = Z_tray(x, y) - Z_cone_cam 等同于工具下针 Z 变化：
          Z_pick(x, y) = Z_touch + (Z_tray(x, y) - Z_cone_cam)
    """
    cfg = ConeDepthConfig.from_mapping(config)
    plane_path, plane_doc = find_latest_depthcal_plane(runs_dir)
    if z_cone_cam is None or z_touch is None:
        return {"available": False, "reason": "缺少 Z_cone_cam 或 Z_touch"}
    if plane_path is None or plane_doc is None:
        return {
            "available": False,
            "reason": "未找到 160 下针深度标定平面结果（plane.json）",
            "z_cone_cam_mm": float(z_cone_cam),
            "z_touch_mm": float(z_touch),
        }

    plane = plane_doc.get("final") or plane_doc.get("initial")
    a, b, c = float(plane["a"]), float(plane["b"]), float(plane["c"])
    surface_type = plane_doc.get("target_type") or plane.get("surface_type") or "charuco"
    if cfg.board_thickness_mm is not None:
        thickness = float(cfg.board_thickness_mm)
    elif surface_type == "charuco":
        raw_t = plane_doc.get("board_thickness_mm")
        if raw_t is None:
            raw_t = plane.get("board_thickness_mm")
        thickness = float(raw_t) if raw_t is not None else float(default_board_thickness_mm)
    else:
        thickness = 0.0
    sign = float(cfg.board_thickness_sign)

    # Z_pick(x, y) = a*x + b*y + (c + sign*thickness - z_cone_cam + z_touch)
    c_tray = c + sign * thickness
    c_pick = float(z_touch) + c_tray - float(z_cone_cam)

    sample_pts = _tray_sample_points(scan_cfg, plane_doc)
    points_out = []
    for label, x, y in sample_pts:
        z_board = a * x + b * y + c
        z_tray = z_board + sign * thickness
        z_pick = float(z_touch) + (z_tray - float(z_cone_cam))
        points_out.append({
            "label": label,
            "x_mm": round(x, 3),
            "y_mm": round(y, 3),
            "z_board_mm": round(z_board, 4),
            "z_tray_mm": round(z_tray, 4),
            "z_pick_mm": round(z_pick, 4),
        })

    return {
        "available": True,
        "plane_path": str(plane_path),
        "surface_type": surface_type,
        "board_thickness_mm": thickness,
        "board_thickness_sign": sign,
        "formula": "Z_pick(x,y) = Z_touch + (Z_tray(x,y) - Z_cone_cam); Z_tray = Z_board + sign * board_thickness",
        "z_cone_cam_mm": float(z_cone_cam),
        "z_touch_mm": float(z_touch),
        "plane_board": {"a": a, "b": b, "c": c},
        "plane_tray": {"a": a, "b": b, "c": c_tray},
        "plane_pick": {"a": a, "b": b, "c": c_pick},
        "points": points_out,
        "production_written": False,
    }


def write_cone_depth_curve_csv(directory: Path, rows: Sequence[dict]) -> Path:
    """将搜峰、中扫和细扫清晰度曲线写入 focus_curve.csv。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "focus_curve.csv"
    fields = (
        "pass", "z_actual", "x_actual", "y_actual",
        "tenengrad", "frame_cv", "frame_count", "erf_width_px", "erf_sharpness",
        "valid_profiles", "saturated_fraction", "roi_mean", "roi_p99",
        "roi_u", "roi_v", "track_ok",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([
                str(row[k]).lower() if k == "track_ok" and row.get(k) is not None else row.get(k)
                for k in fields
            ])
    return path


def write_cone_depth_json(directory: Path, filename: str, data: dict) -> Path:
    """原子写入 JSON 结果文件到 conedepth 会话目录。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return path
