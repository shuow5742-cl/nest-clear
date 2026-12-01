"""标定尖下针标定核心算法：锥尖 ROI 清晰度（Tenengrad + ERF）、双曲线/高斯峰拟合、Z 逼近三点外推接触 Z 与 160 平面汇总。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfinv

from nest_clear.depthcal.focus import fit_peak as depthcal_fit_peak
from nest_clear.guard import GuardError
from nest_clear.tooloffset.alignment import evaluate_collision_gap, view_gap_mm
from nest_clear.vision.geometry import pixel_to_module

# ERF 10%–90% 宽度与高斯模糊标准差 sigma 的换算系数：2 * sqrt(2) * erfinv(0.8)
ERF_10_90_FACTOR = float(2.0 * math.sqrt(2.0) * erfinv(0.8))

OUT_OF_RANGE_MSG = "锥尖最清晰位置超出 Z 范围 −42~0，此方法不可行"


@dataclass(frozen=True)
class ConeDepthConfig:
    z_min_mm: float = -42.0
    z_max_mm: float = 0.0
    coarse_half_range_mm: float = 3.0
    coarse_step_mm: float = 0.2
    fine_half_range_mm: float = 0.5
    fine_step_mm: float = 0.05
    frames_per_step: int = 3
    roi_radius_px: int = 60
    saturation_level: int = 250
    boundary_margin_mm: float = 0.3
    min_peak_valley_ratio: float = 1.15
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
    if roi.ndim == 3:
        sat_mask = np.max(roi, axis=2) >= saturation_level
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        sat_mask = roi >= saturation_level
        gray = roi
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
    center_uv: tuple[float, float],
    *,
    radius_px: int = 60,
    saturation_level: int = 250,
) -> dict[str, Any]:
    """对同一 Z 位置多帧分别计算指标，取中位数汇总。"""
    per_frame = [
        cone_roi_metrics(frame, center_uv, radius_px=radius_px, saturation_level=saturation_level)
        for frame in frames
    ]
    ten_vals = [f["tenengrad"] for f in per_frame if f["tenengrad"] is not None]
    erf_vals = [f["erf_width_px"] for f in per_frame if f["erf_width_px"] is not None]
    ten_med = float(np.median(ten_vals)) if ten_vals else None
    erf_w_med = float(np.median(erf_vals)) if erf_vals else None
    erf_s_med = (1.0 / erf_w_med) if (erf_w_med is not None and erf_w_med > 0) else None
    return {
        "tenengrad": ten_med,
        "erf_width_px": erf_w_med,
        "erf_sharpness": erf_s_med,
        "valid_profiles": int(np.median([f["valid_profiles"] for f in per_frame])) if per_frame else 0,
        "saturated_fraction": float(np.mean([f["saturated_fraction"] for f in per_frame])) if per_frame else 0.0,
        "roi_mean": float(np.median([f["roi_mean"] for f in per_frame])) if per_frame else 0.0,
        "roi_p99": float(np.median([f["roi_p99"] for f in per_frame])) if per_frame else 0.0,
        "roi_box": per_frame[0]["roi_box"] if per_frame else None,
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


def _safe_depthcal_fit(rows: list[dict], metric: str, where: str) -> tuple[dict | None, str | None]:
    """复用 depthcal.focus.fit_peak 做高斯峰拟合；失败时返回 (None, reason)。"""
    valid = [r for r in rows if r.get(metric) is not None and math.isfinite(float(r[metric])) and float(r[metric]) > 0.0]
    if len(valid) < 3:
        return None, f"{metric} 有效点数不足（{len(valid)} < 3）"
    try:
        fit = depthcal_fit_peak(valid, metric, "gauss", where)
    except GuardError as exc:
        return None, exc.what
    return fit, None


def fit_cone_focus_curve(
    rows: Sequence[dict],
    *,
    z_min: float = -42.0,
    z_max: float = 0.0,
    boundary_margin_mm: float = 0.3,
    min_peak_valley_ratio: float = 1.15,
    where: str = "标定尖清晰度 Z 扫描",
) -> dict[str, Any]:
    """同时拟合 ERF（双曲线为主，高斯对照）与 Tenengrad（高斯），校验峰位边界与峰谷比。"""
    ordered = sorted(rows, key=lambda r: float(r["z_actual"]))
    z_all = [float(r["z_actual"]) for r in ordered]

    # --- ERF ---
    erf_rows = [r for r in ordered if r.get("erf_width_px") is not None and r.get("erf_sharpness") is not None]
    erf_z = [float(r["z_actual"]) for r in erf_rows]
    erf_w = [float(r["erf_width_px"]) for r in erf_rows]
    erf_s = [float(r["erf_sharpness"]) for r in erf_rows]
    erf_pv = (max(erf_s) / min(erf_s)) if (len(erf_s) >= 2 and min(erf_s) > 0) else 0.0
    erf_raw_peak_idx = int(np.argmax(erf_s)) if erf_s else -1
    erf_raw_at_boundary = (len(erf_s) < 3) or (erf_raw_peak_idx in (0, len(erf_s) - 1))
    erf_hyp = fit_hyperbola_width(erf_z, erf_w) if len(erf_rows) >= 3 else None
    erf_gauss, erf_gauss_err = _safe_depthcal_fit(erf_rows, "erf_sharpness", where + "（ERF）")
    erf_z_peak = (
        erf_hyp["z_peak"] if erf_hyp is not None
        else (erf_gauss["z_peak"] if erf_gauss is not None else None)
    )
    erf_method = "hyperbola" if erf_hyp is not None else ("gauss" if erf_gauss is not None else None)

    # --- Tenengrad ---
    ten_rows = [r for r in ordered if r.get("tenengrad") is not None and float(r["tenengrad"]) > 0.0]
    ten_vals = [float(r["tenengrad"]) for r in ten_rows]
    ten_pv = (max(ten_vals) / min(ten_vals)) if (len(ten_vals) >= 2 and min(ten_vals) > 0) else 0.0
    ten_gauss, ten_gauss_err = _safe_depthcal_fit(ten_rows, "tenengrad", where + "（Tenengrad）")
    ten_z_peak = ten_gauss["z_peak"] if ten_gauss is not None else None

    # 计算 Tenengrad 高斯残差（若可用）
    ten_r2 = ten_gauss.get("r2") if isinstance(ten_gauss, dict) else None
    erf_r2 = (erf_hyp.get("r2") if erf_hyp is not None else (erf_gauss.get("r2") if isinstance(erf_gauss, dict) else None))
    erf_res = erf_hyp.get("residual_rms_px") if erf_hyp is not None else None

    # 判定规则（以 ERF 为主，若 ERF 无有效剖面则回退检查 Tenengrad 但仍记明）
    primary_metric = "erf" if erf_z_peak is not None else ("tenengrad" if ten_z_peak is not None else "erf")
    primary_z = erf_z_peak if primary_metric == "erf" else ten_z_peak
    primary_pv = erf_pv if primary_metric == "erf" else ten_pv
    primary_at_boundary = erf_raw_at_boundary if primary_metric == "erf" else (
        len(ten_vals) < 3 or int(np.argmax(ten_vals)) in (0, len(ten_vals) - 1)
    )

    fail_reasons: list[str] = []
    if primary_z is None or primary_at_boundary:
        fail_reasons.append("清晰度峰位于扫描边界或拟合失败")
    else:
        if primary_z < z_min + boundary_margin_mm:
            fail_reasons.append(f"峰位 Z={primary_z:.4f} mm 距下边界 {z_min:g} mm 不足 {boundary_margin_mm:g} mm")
        if primary_z > z_max - boundary_margin_mm:
            fail_reasons.append(f"峰位 Z={primary_z:.4f} mm 距上边界 {z_max:g} mm 不足 {boundary_margin_mm:g} mm")
    if primary_pv < min_peak_valley_ratio:
        fail_reasons.append(f"曲线无明显峰（峰谷比 {primary_pv:.3f} < {min_peak_valley_ratio:g}）")

    ok = not fail_reasons
    reason = "" if ok else f"{OUT_OF_RANGE_MSG}（{'；'.join(fail_reasons)}）"

    return {
        "ok": ok,
        "reason": reason,
        "primary_metric": primary_metric,
        "z_cone_cam": float(primary_z) if (ok and primary_z is not None) else None,
        "z_range_mm": [float(z_min), float(z_max)],
        "boundary_margin_mm": float(boundary_margin_mm),
        "min_peak_valley_ratio": float(min_peak_valley_ratio),
        "scan_z_bounds_mm": [min(z_all), max(z_all)] if z_all else None,
        "sample_count": len(ordered),
        "erf": {
            "z_peak": erf_z_peak,
            "method": erf_method,
            "peak_valley_ratio": float(erf_pv),
            "at_boundary": bool(erf_raw_at_boundary),
            "residual_rms_px": erf_res,
            "r2": erf_r2,
            "hyperbola": erf_hyp,
            "gauss": erf_gauss,
            "gauss_error": erf_gauss_err,
        },
        "tenengrad": {
            "z_peak": ten_z_peak,
            "method": "gauss" if ten_gauss is not None else None,
            "peak_valley_ratio": float(ten_pv),
            "r2": ten_r2,
            "gauss": ten_gauss,
            "gauss_error": ten_gauss_err,
        },
        "erf_minus_tenengrad_mm": (
            float(erf_z_peak - ten_z_peak)
            if (erf_z_peak is not None and ten_z_peak is not None)
            else None
        ),
    }


def _build_z_grid(z_center: float, half_range: float, step: float, z_min: float, z_max: float) -> list[float]:
    """在 [z_min, z_max] 内以 z_center 为中心生成单向递减的 Z 扫描序列。"""
    lo = max(float(z_min), float(z_center) - float(half_range))
    hi = min(float(z_max), float(z_center) + float(half_range))
    if hi <= lo + 1e-9:
        return [round(lo, 6)]
    count = int(math.floor((hi - lo) / step + 1e-9))
    pts = [round(hi - i * step, 6) for i in range(count + 1)]
    if pts[-1] - lo > 1e-4:
        pts.append(round(lo, 6))
    return pts


class ConeFocusScanSession:
    """90 标定尖清晰度 Z 扫描状态机：居中 → 粗扫 → 细扫 → 拟合。"""

    def __init__(self, calibration, config: ConeDepthConfig | dict | None = None) -> None:
        self.calibration = calibration
        self.cfg = ConeDepthConfig.from_mapping(config)
        self.phase: str = "center"  # center -> coarse -> fine -> done | failed
        self.center_xy: tuple[float, float] | None = None
        self.initial_z: float | None = None
        self.roi_center_uv: tuple[float, float] | None = None
        self.image_size: tuple[int, int] | None = None
        self.queue: list[float] = []
        self.target_pose: tuple[float, float, float] | None = None
        self.coarse_rows: list[dict] = []
        self.fine_rows: list[dict] = []
        self.coarse_fit: dict | None = None
        self.fine_fit: dict | None = None
        self.z_cone_cam: float | None = None
        self.failure: str | None = None

    def plan_center_move(
        self,
        actual_xyz: tuple[float, float, float],
        tip_uv: tuple[float, float],
        image_size: tuple[int, int],
    ) -> tuple[float, float, float]:
        """根据首个 90 识别到的锥尖像素，计算将锥尖移至画面中心的 XY（Z 不变）。"""
        w, h = int(image_size[0]), int(image_size[1])
        self.image_size = (w, h)
        cu, cv = (w - 1) / 2.0, (h - 1) / 2.0
        tip_xy = pixel_to_module(float(tip_uv[0]), float(tip_uv[1]), actual_xyz, self.calibration)[:2]
        center_xy = pixel_to_module(cu, cv, actual_xyz, self.calibration)[:2]
        next_x = float(actual_xyz[0] + (tip_xy[0] - center_xy[0]))
        next_y = float(actual_xyz[1] + (tip_xy[1] - center_xy[1]))
        z0 = float(actual_xyz[2])
        self.center_xy = (next_x, next_y)
        self.initial_z = z0
        self.roi_center_uv = (cu, cv)
        self.target_pose = (next_x, next_y, z0)
        self.phase = "center_verify"
        return self.target_pose

    def start_coarse_after_center(
        self,
        actual_xyz: tuple[float, float, float],
        refined_tip_uv: tuple[float, float] | None = None,
    ) -> tuple[float, float, float]:
        """居中到位后锁定 ROI 中心，生成粗扫 Z 队列并返回首个粗扫目标位姿。"""
        if refined_tip_uv is not None:
            self.roi_center_uv = (float(refined_tip_uv[0]), float(refined_tip_uv[1]))
        self.center_xy = (float(actual_xyz[0]), float(actual_xyz[1]))
        self.initial_z = float(actual_xyz[2])
        self.queue = _build_z_grid(
            self.initial_z,
            self.cfg.coarse_half_range_mm,
            self.cfg.coarse_step_mm,
            self.cfg.z_min_mm,
            self.cfg.z_max_mm,
        )
        self.phase = "coarse"
        nxt_z = self.queue.pop(0)
        self.target_pose = (self.center_xy[0], self.center_xy[1], nxt_z)
        return self.target_pose

    def add_scan_sample(
        self,
        actual_xyz: tuple[float, float, float],
        metrics: dict[str, Any],
        *,
        raw_paths: Sequence[str | None] = (),
        overlay_path: str | None = None,
    ) -> str:
        """记录一个粗扫或细扫 Z 点，返回 'move' / 'done' / 'failed'。"""
        row = {
            "pass": self.phase,
            "z_cmd": float(self.target_pose[2]) if self.target_pose is not None else float(actual_xyz[2]),
            "z_actual": float(actual_xyz[2]),
            "x_actual": float(actual_xyz[0]),
            "y_actual": float(actual_xyz[1]),
            "tenengrad": metrics.get("tenengrad"),
            "erf_width_px": metrics.get("erf_width_px"),
            "erf_sharpness": metrics.get("erf_sharpness"),
            "valid_profiles": metrics.get("valid_profiles", 0),
            "saturated_fraction": metrics.get("saturated_fraction", 0.0),
            "roi_mean": metrics.get("roi_mean", 0.0),
            "roi_p99": metrics.get("roi_p99", 0.0),
            "raw_paths": list(raw_paths),
            "overlay_path": overlay_path,
        }
        if self.phase == "coarse":
            self.coarse_rows.append(row)
        elif self.phase == "fine":
            self.fine_rows.append(row)
        else:
            raise ValueError(f"非扫描阶段 {self.phase} 不能添加清晰度采样点")

        if self.queue:
            nxt_z = self.queue.pop(0)
            self.target_pose = (self.center_xy[0], self.center_xy[1], nxt_z)
            return "move"

        if self.phase == "coarse":
            self.coarse_fit = fit_cone_focus_curve(
                self.coarse_rows,
                z_min=self.cfg.z_min_mm,
                z_max=self.cfg.z_max_mm,
                boundary_margin_mm=self.cfg.boundary_margin_mm,
                min_peak_valley_ratio=self.cfg.min_peak_valley_ratio,
                where="标定尖清晰度粗扫",
            )
            if not self.coarse_fit["ok"]:
                self.phase = "failed"
                self.failure = self.coarse_fit["reason"]
                self.target_pose = None
                return "failed"
            coarse_peak = float(self.coarse_fit["z_cone_cam"])
            self.queue = _build_z_grid(
                coarse_peak,
                self.cfg.fine_half_range_mm,
                self.cfg.fine_step_mm,
                self.cfg.z_min_mm,
                self.cfg.z_max_mm,
            )
            self.phase = "fine"
            nxt_z = self.queue.pop(0)
            self.target_pose = (self.center_xy[0], self.center_xy[1], nxt_z)
            return "move"

        # fine 完成
        self.fine_fit = fit_cone_focus_curve(
            self.fine_rows,
            z_min=self.cfg.z_min_mm,
            z_max=self.cfg.z_max_mm,
            boundary_margin_mm=self.cfg.boundary_margin_mm,
            min_peak_valley_ratio=self.cfg.min_peak_valley_ratio,
            where="标定尖清晰度细扫",
        )
        if not self.fine_fit["ok"]:
            self.phase = "failed"
            self.failure = self.fine_fit["reason"]
            self.target_pose = None
            return "failed"
        self.z_cone_cam = float(self.fine_fit["z_cone_cam"])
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
    """将全部粗扫/细扫清晰度曲线写入 focus_curve.csv。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "focus_curve.csv"
    fields = (
        "pass", "z_cmd", "z_actual", "x_actual", "y_actual",
        "tenengrad", "erf_width_px", "erf_sharpness",
        "valid_profiles", "saturated_fraction", "roi_mean", "roi_p99",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow(["" if row.get(k) is None else row[k] for k in fields])
    return path


def write_cone_depth_json(directory: Path, filename: str, data: dict) -> Path:
    """原子写入 JSON 结果文件到 conedepth 会话目录。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return path
