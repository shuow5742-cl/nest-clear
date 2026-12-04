"""主相机同心车削纹椭圆拟合与半径外推亚像素标定锥尖检测器。"""
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

_RING_SECTORS = 20
_APEX_AGREEMENT_PX = 10.0

_BLAS_LOCK = threading.Lock()
_BLAS_DEPTH = 0
_BLAS_SAVED: list[tuple[object, int]] = []
_BLAS_HANDLES: list[tuple[object, object]] | None = None


def _discover_openblas_handles() -> list[tuple[object, object]]:
    """查找进程已加载的 OpenBLAS 动态库线程控制接口（仅 Linux /proc/self/maps）。"""
    handles: list[tuple[object, object]] = []
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return handles
    libs: set[str] = set()
    try:
        for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "openblas" in line.lower() and ".so" in line:
                parts = line.strip().split()
                if parts and os.path.exists(parts[-1]):
                    libs.add(parts[-1])
    except OSError:
        return handles
    symbol_pairs = (
        ("openblas_get_num_threads", "openblas_set_num_threads"),
        ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
        ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
    )
    for lib_path in sorted(libs):
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError:
            continue
        for get_name, set_name in symbol_pairs:
            get_fn = getattr(lib, get_name, None)
            set_fn = getattr(lib, set_name, None)
            if get_fn is not None and set_fn is not None:
                get_fn.restype = ctypes.c_int
                set_fn.argtypes = [ctypes.c_int]
                handles.append((get_fn, set_fn))
    return handles


def set_openblas_single_thread() -> None:
    """将当前进程内已加载的 OpenBLAS 设为单线程，避免小矩阵 SVD 线程唤醒开销。"""
    global _BLAS_HANDLES
    with _BLAS_LOCK:
        if _BLAS_HANDLES is None:
            _BLAS_HANDLES = _discover_openblas_handles()
        for _, set_fn in _BLAS_HANDLES:
            set_fn(1)


@contextmanager
def _single_thread_blas():
    """在同心纹小矩阵 SVD 期间临时将 OpenBLAS 设为单线程，退出后恢复原线程数。"""
    global _BLAS_DEPTH, _BLAS_HANDLES, _BLAS_SAVED
    with _BLAS_LOCK:
        if _BLAS_HANDLES is None:
            _BLAS_HANDLES = _discover_openblas_handles()
        if _BLAS_DEPTH == 0:
            _BLAS_SAVED = []
            for get_fn, set_fn in _BLAS_HANDLES:
                prev = int(get_fn())
                if prev != 1:
                    set_fn(1)
                    _BLAS_SAVED.append((set_fn, prev))
        _BLAS_DEPTH += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS_DEPTH -= 1
            if _BLAS_DEPTH == 0 and _BLAS_SAVED:
                for set_fn, prev in _BLAS_SAVED:
                    set_fn(prev)
                _BLAS_SAVED = []


def _extract_ring_points_vectorized(
    polar: np.ndarray,
    polar_sm: np.ndarray,
    rs: np.ndarray,
    ct: np.ndarray,
    st: np.ndarray,
    pk: int,
    half_b: int,
    sign: float,
    tx: float,
    ty: float,
    bx: float,
    by: float,
    e1: float,
    e2: float,
    r_base: float,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化提取单圈峰值对应的亚像素二维点集，与逐角度循环结果逐位一致。"""
    lo = max(0, int(pk) - half_b)
    hi = min(len(rs), int(pk) + half_b + 1)
    seg_mat = sign * polar[lo:hi, :]
    seg_len = seg_mat.shape[0]
    valid_a = polar_sm[pk, :] >= 20.0
    j = np.argmax(seg_mat, axis=0)
    cols = np.arange(len(ct))
    peak_val = seg_mat[j, cols]
    keep = valid_a & (j > 0) & (j < seg_len - 1) & (peak_val > 0.06)
    if not np.any(keep):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    k_cols = cols[keep]
    kj = j[keep]
    s_prev = seg_mat[kj - 1, k_cols]
    s_mid = seg_mat[kj, k_cols]
    s_next = seg_mat[kj + 1, k_cols]
    denom = 2.0 * (s_prev - 2.0 * s_mid + s_next)
    nonzero = np.abs(denom) > 1e-6
    safe_denom = np.where(nonzero, denom, np.float32(1.0))
    dr = np.where(nonzero, np.clip((s_prev - s_next) / safe_denom, np.float32(-0.5), np.float32(0.5)), np.float32(0.0))
    r_sub = rs[lo + kj].astype(np.float64) + dr.astype(np.float64) * 0.5
    s_sub = r_sub / r_base
    c_k = ct[k_cols].astype(np.float64)
    s_k = st[k_cols].astype(np.float64)
    px_pt = (1.0 - s_sub) * tx + s_sub * bx + r_sub * ((1.0 - e1) * c_k - e2 * s_k)
    py_pt = (1.0 - s_sub) * ty + s_sub * by + r_sub * (-e2 * c_k + (1.0 + e1) * s_k)
    return px_pt, py_pt


@dataclass(frozen=True)
class RefTipTopRingsConfig:
    """同心纹标定锥尖检测参数。"""

    min_rings: int = 4
    min_area_px: int = 1200
    max_area_px: int = 120000
    r_min_px: float = 8.0
    r_max_px: float = 108.0
    min_axis_ratio: float = 0.80
    max_ring_rms_px: float = 0.85
    max_extrap_rms_px: float = 2.0
    min_ring_points: int = 45
    n_angles: int = 180
    red_weight: float = 0.6
    crop_half_px: int = 190
    min_osc_score: float = 0.08
    dark_window: bool = True
    dark_surround_ratio: float = 0.65
    flat_top_clamp_px: float | None = None


@dataclass(frozen=True)
class RingEllipse:
    """单圈同心车削纹的拟合椭圆参数。"""

    center_uv: tuple[float, float]
    semi_major_px: float
    semi_minor_px: float
    angle_deg: float
    fit_rms_px: float
    n_points: int
    polarity: int


@dataclass
class RefTipTopRingsResult:
    """同心纹椭圆外推锥尖检测结果与诊断信息。"""

    point_uv: tuple[float, float] | None = None
    ring_count: int = 0
    rings: tuple[RingEllipse, ...] = ()
    extrap_rms_px: float | None = None
    slope_uv_per_px: tuple[float, float] | None = None
    quality: float = 0.0
    focused: bool = False
    diagnostic: str = ""
    flat_top_uv: tuple[float, float] | None = None
    cone_center_uv: tuple[float, float] | None = None
    cone_radius_px: float | None = None
    elapsed_ms: float = 0.0
    apex_uv: tuple[float, float] | None = None
    coherence: float = 0.0


def _compute_ndog_and_osc(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算局部对比度归一化的 DoG 与同心高频振荡能量图。"""
    g1 = cv2.GaussianBlur(luma, (0, 0), 0.7)
    g2 = cv2.GaussianBlur(luma, (0, 0), 2.0)
    dog = g1 - g2
    lstd = np.sqrt(cv2.GaussianBlur(dog * dog, (0, 0), 6.0) + 1e-3)
    ndog = dog / (lstd + 2.5)
    smooth = cv2.GaussianBlur(luma, (0, 0), 3.0)
    osc = cv2.GaussianBlur(np.abs(ndog), (0, 0), 6.0) - np.abs(cv2.GaussianBlur(ndog, (0, 0), 6.0))
    return ndog, smooth, osc


def _extract_cone_mask(
    osc: np.ndarray,
    smooth: np.ndarray,
    cfg: RefTipTopRingsConfig,
) -> tuple[np.ndarray, int, float] | None:
    """从局部裁剪图像中提取高频环形纹理连通域作为标定锥掩膜。"""
    osc_valid = osc * (smooth < 248.0)
    p96 = float(np.percentile(osc_valid, 96))
    if p96 < cfg.min_osc_score:
        return None
    thr = max(0.12, 0.50 * p96)
    mask = (osc_valid > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        return None

    best_idx = -1
    best_score = -1.0
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if not (cfg.min_area_px <= area <= cfg.max_area_px):
            continue
        comp = labels == idx
        mean_osc = float(np.mean(osc[comp]))
        if mean_osc < cfg.min_osc_score:
            continue
        score = area * mean_osc
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx < 0:
        return None
    cmask = (labels == best_idx).astype(np.uint8)
    return cmask, int(stats[best_idx, cv2.CC_STAT_AREA]), best_score


def _coarse_cone_candidates(gray_full: np.ndarray, max_cands: int = 5) -> list[tuple[float, float]]:
    """在全图低分辨率上基于非饱和 DoG 径向对称投票生成标定锥候选位置。"""
    h, w = gray_full.shape
    scale = 0.25 if min(h, w) > 520 else 1.0
    if scale < 1.0:
        small = cv2.resize(gray_full, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        small = gray_full.astype(np.float32)
    non_sat = cv2.erode((small < 248.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) * non_sat
    dog = np.abs(cv2.GaussianBlur(small, (0, 0), 0.8) - cv2.GaussianBlur(small, (0, 0), 2.0)) * non_sat
    ys, xs = np.where((mag > 12.0) & (dog > 1.8))
    hs, ws = small.shape
    acc = np.zeros((hs, ws), dtype=np.float32)
    if len(xs):
        ux = gx[ys, xs] / (mag[ys, xs] + 1e-6)
        uy = gy[ys, xs] / (mag[ys, xs] + 1e-6)
        wt = np.minimum(dog[ys, xs], 30.0)
        r_lo = max(3, int(round(24 * scale)))
        r_hi = max(r_lo + 6, int(round(140 * scale)))
        step = max(2, int(round(12 * scale)))
        for r in range(r_lo, r_hi, step):
            for sgn in (-1.0, 1.0):
                vx = np.rint(xs + sgn * r * ux).astype(int)
                vy = np.rint(ys + sgn * r * uy).astype(int)
                ok = (vx >= 0) & (vx < ws) & (vy >= 0) & (vy < hs)
                np.add.at(acc, (vy[ok], vx[ok]), wt[ok])
    acc_blur = cv2.GaussianBlur(acc, (17, 17), 4.0)
    work = acc_blur.copy()
    cands: list[tuple[float, float]] = []
    min_sep = max(20, int(round(150 * scale)))
    for _ in range(max_cands):
        py, px = np.unravel_index(np.argmax(work), work.shape)
        if work[py, px] <= 0.0:
            break
        cands.append((px / scale, py / scale))
        cv2.circle(work, (px, py), min_sep, 0.0, -1)
    return cands


def _dark_window_candidates(gray: np.ndarray) -> list[tuple[float, float]]:
    """补充黑窗内低对比度的亮锥候选，按相对背景亮度排序。"""
    small = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
    core = cv2.GaussianBlur(small, (0, 0), 14)
    background = cv2.GaussianBlur(small, (0, 0), 39)
    score = (core - background) / np.maximum(background, 4)
    candidates = []
    for _ in range(5):
        y, x = np.unravel_index(score.argmax(), score.shape)
        if score[y, x] < 0.2:
            break
        candidates.append((4.0 * x, 4.0 * y))
        cv2.circle(score, (x, y), 38, 0.0, -1)
    return candidates


def _inner_ring_vote_seed(ndog_g: np.ndarray, dist: np.ndarray, r_base: float) -> tuple[float, float] | None:
    """使用 8 扇区截断内圈径向梯度投票定位粗锥尖。"""
    h, w = ndog_g.shape
    gx = cv2.Sobel(ndog_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ndog_g, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    ys, xs = np.where((gmag > 0.25) & (dist > max(6.0, 0.08 * r_base)))
    if len(xs) < 20:
        return None
    ux = gx[ys, xs] / (gmag[ys, xs] + 1e-6)
    uy = gy[ys, xs] / (gmag[ys, xs] + 1e-6)
    bins = np.zeros((8, max(8, h // 2), max(8, w // 2)), dtype=np.float32)
    angles = np.arctan2(uy, ux)
    bin_idx = np.floor((angles + np.pi) / (2.0 * np.pi) * 8.0).astype(int) % 8
    r_hi = max(14, int(round(min(18.0, 0.18 * r_base))))
    for r in range(4, r_hi, 2):
        wt = 1.0 / (1.0 + r / 8.0)
        for sgn in (-1.0, 1.0):
            vx = np.rint((xs + sgn * r * ux) * 0.5).astype(int)
            vy = np.rint((ys + sgn * r * uy) * 0.5).astype(int)
            ok = (vx >= 0) & (vx < bins.shape[2]) & (vy >= 0) & (vy < bins.shape[1])
            b = (bin_idx[ok] + (4 if sgn < 0 else 0)) % 8
            np.add.at(bins, (b, vy[ok], vx[ok]), wt)
    for k in range(8):
        bins[k] = cv2.GaussianBlur(bins[k], (7, 7), 1.5)
    cap = float(np.percentile(bins, 99.5)) * 0.5 + 1e-3
    smap = np.sum(np.minimum(bins, cap), axis=0) * (np.sum(bins > 0.15 * cap, axis=0) >= 4)
    dist_half = cv2.resize(dist, (bins.shape[2], bins.shape[1]), interpolation=cv2.INTER_NEAREST)
    smap *= dist_half > max(8.0, 0.16 * r_base)
    if float(smap.max()) <= 0.0:
        return None
    py, px = np.unravel_index(np.argmax(smap), smap.shape)
    return float(px * 2.0), float(py * 2.0)


def _flat_top_blob_seed(gray: np.ndarray, dist: np.ndarray, r_base: float) -> tuple[float, float] | None:
    """使用小尺度 DoG 在锥面内部寻找磨平小平台亮斑亚像素峰值。"""
    inner = dist > max(8.0, 0.22 * r_base)
    if not np.any(inner):
        return None
    blob = (cv2.GaussianBlur(gray, (0, 0), 2.2) - cv2.GaussianBlur(gray, (0, 0), 5.5)) * inner
    if float(blob.max()) <= 3.0:
        return None
    by, bx = np.unravel_index(np.argmax(blob), blob.shape)
    return _subpixel_peak(blob, bx, by)


def _subpixel_peak(blob: np.ndarray, bx: int, by: int) -> tuple[float, float]:
    """用相邻像素的二次曲线估计峰值位置。"""
    h, w = blob.shape
    dx = dy = 0.0
    if 1 <= bx < w - 1 and 1 <= by < h - 1:
        sub = blob[by - 1:by + 2, bx - 1:bx + 2]
        denom_x = 2.0 * (sub[1, 0] - 2.0 * sub[1, 1] + sub[1, 2])
        denom_y = 2.0 * (sub[0, 1] - 2.0 * sub[1, 1] + sub[2, 1])
        if abs(denom_x) > 1e-6:
            dx = float(np.clip((sub[1, 0] - sub[1, 2]) / denom_x, -0.5, 0.5))
        if abs(denom_y) > 1e-6:
            dy = float(np.clip((sub[0, 1] - sub[2, 1]) / denom_y, -0.5, 0.5))
    return float(bx + dx), float(by + dy)


def _apex_from_sector_edges(
    crop: np.ndarray, gray: np.ndarray, center: tuple[float, float], radius: float,
) -> tuple[float, float] | None:
    """用跨扇区的径向明暗分界验证小尺度亮斑，区分锥尖和碎屑。"""
    blue = crop if crop.ndim == 2 else crop[:, :, 0]
    blue = blue.astype(np.float32)
    fine = cv2.GaussianBlur(blue, (0, 0), 1.6)
    contrast = fine - cv2.GaussianBlur(blue, (0, 0), 5.0)
    xx = cv2.Sobel(fine, cv2.CV_32F, 2, 0)
    xy = cv2.Sobel(fine, cv2.CV_32F, 1, 1)
    yy = cv2.Sobel(fine, cv2.CV_32F, 0, 2)
    # 两个方向都需要有负曲率，长直反光带的响应低。
    response = np.maximum(0, (-xx - yy - np.hypot(xx - yy, 2 * xy)) / 2) * np.maximum(0, contrast)
    y, x = np.ogrid[:blue.shape[0], :blue.shape[1]]
    response[(x - center[0]) ** 2 + (y - center[1]) ** 2 > min(radius, 95.0) ** 2] = 0
    response[:5] = response[-5:] = 0
    response[:, :5] = response[:, -5:] = 0

    # 色差保留橙色反射边界，同时减轻车削纹对分界定位的干扰。
    signal = blue if crop.ndim == 2 else crop[:, :, 2].astype(np.float32) - blue
    smooth = cv2.GaussianBlur(signal, (0, 0), 3.5)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    py, px = np.where(mag > 23)
    weights = np.minimum(mag[py, px], 140)
    nx = gx[py, px] / mag[py, px]
    ny = gy[py, px] / mag[py, px]
    peaks = response.copy()
    best_score = 0.0
    best = None
    for _ in range(8):
        v, u = np.unravel_index(peaks.argmax(), peaks.shape)
        if peaks[v, u] <= 0:
            break
        dx, dy = px - u, py - v
        distance = np.hypot(dx, dy)
        offset = np.abs(dx * nx + dy * ny)
        keep = (distance > 15) & (distance < 83) & (offset < 6)
        angle = np.arctan2(dy[keep], dx[keep]) % (2 * np.pi)
        sectors = np.bincount(
            (angle * (16 / (2 * np.pi))).astype(int),
            weights=weights[keep] * np.exp(-0.5 * (offset[keep] / 2.5) ** 2),
            minlength=16,
        )
        # 截断每个方向的票数，避免一条很长的毛丝代替多条分界。
        support = np.minimum(np.sort(sectors)[-4:], 16000).sum() / 16000
        score = support ** 2 * math.sqrt(float(peaks[v, u]))
        if support >= 1.8 and score > best_score:
            best_score, best = score, (u, v)
        cv2.circle(peaks, (u, v), 9, 0, -1)
    if best is None:
        return None
    u, v = best
    # 灰度 DoG 精修已验证的小平台。曲率只用于选峰，避免高光
    # 在蓝通道的单像素峰值跳动传递给最终位置。
    blob = cv2.GaussianBlur(gray, (0, 0), 2.2) - cv2.GaussianBlur(gray, (0, 0), 5.5)
    local = blob[v - 4:v + 5, u - 4:u + 5]
    iy, ix = np.unravel_index(local.argmax(), local.shape)
    return _subpixel_peak(blob, u - 4 + ix, v - 4 + iy)


def _sector_base_seeds(
    ndog: np.ndarray, apex: tuple[float, float], center: tuple[float, float], radius: float,
) -> list[tuple[float, float]]:
    """在固定锥尖下比较基圆中心，使暗侧的纹路同样参与粗对齐。"""
    angles = np.linspace(0, 2 * np.pi, 3 * _RING_SECTORS, endpoint=False, dtype=np.float32)
    radii = np.linspace(0.15 * radius, min(0.85 * radius, 105), 76, dtype=np.float32)
    along = (radii / radius)[None, :, None]
    span = min(24, max(12, round(0.18 * radius)))
    grid = np.arange(-span, span + 1, 3, dtype=np.float32)
    dy, dx = np.meshgrid(grid, grid, indexing="ij")
    bx = dx.ravel() + center[0]
    by = dy.ravel() + center[1]
    x = (1 - along) * apex[0] + along * bx[:, None, None] + radii[None, :, None] * np.cos(angles)
    y = (1 - along) * apex[1] + along * by[:, None, None] + radii[None, :, None] * np.sin(angles)
    h, w = ndog.shape
    sampled = ndog[np.clip(np.rint(y).astype(int), 0, h - 1), np.clip(np.rint(x).astype(int), 0, w - 1)]
    sectors = np.median(sampled.reshape(len(bx), len(radii), _RING_SECTORS, 3), axis=-1)
    energy = np.sqrt(np.mean(np.minimum(sectors ** 2, 0.25), axis=1, keepdims=True))
    normalized = sectors / np.maximum(energy, 0.09)
    profile = normalized.mean(axis=-1)
    score = np.mean(profile ** 2, axis=1)
    seeds = []
    for _ in range(2):
        i = int(score.argmax())
        seeds.append((float(bx[i]), float(by[i])))
        score[(bx - bx[i]) ** 2 + (by - by[i]) ** 2 < 36] = -1
    return seeds


def _ring_gradients(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """平滑局部梯度张量，在纹路极值处也能判断相邻边缘的方向。"""
    g = cv2.GaussianBlur(luma, (0, 0), 0.7)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    xx, xy, yy = (cv2.GaussianBlur(a, (0, 0), 1.2) for a in (gx * gx, gx * gy, gy * gy))
    return xx, xy, yy


def _sector_ring_signal(
    polar: np.ndarray, gradients: tuple[np.ndarray, np.ndarray, np.ndarray],
    mx: np.ndarray, my: np.ndarray, ct: np.ndarray, st: np.ndarray,
) -> np.ndarray:
    """滤除切向梯度，并均衡 20 个扇区对径向车削纹轮廓的贡献。"""
    xx, xy, yy = (cv2.remap(a, mx, my, cv2.INTER_LINEAR) for a in gradients)
    radial = xx * ct ** 2 + 2 * xy * ct * st + yy * st ** 2
    # 对于单一方向的梯度，等价于 |cos(梯度, 径向)| >= 0.5。
    ring = np.where(radial >= 0.25 * (xx + yy), polar, 0.0)
    sectors = np.array_split(np.arange(len(ct)), min(len(ct), _RING_SECTORS))
    centers = [cols.mean() for cols in sectors]
    energy = np.array([
        np.sqrt(np.mean(np.minimum(ring[:, cols] ** 2, 0.25)))
        for cols in sectors
    ])
    gain = np.clip(np.median(energy) / np.maximum(energy, 0.05), 0.5, 3.0)
    gain = np.interp(np.arange(len(ct)), centers, gain, period=len(ct))
    return ring * gain.astype(np.float32)


def _refine_base_center(
    ndog: np.ndarray,
    tx: float,
    ty: float,
    bx_mask: float,
    by_mask: float,
    r_base: float,
) -> tuple[float, float]:
    """用外圈四象限同心度在掩膜中心附近精修锥底椭圆参考中心。"""
    h, w = ndog.shape
    r_out = np.linspace(0.45 * r_base, 0.88 * r_base, 36)[None, :, None]
    s_out = r_out / r_base
    th36 = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)[None, None, :]
    ct36, st36 = np.cos(th36), np.sin(th36)
    span = int(min(16, max(8, round(0.14 * r_base))))
    offs = np.arange(-span, span + 1, 2)
    oy, ox = np.meshgrid(offs, offs, indexing="ij")
    cands_b = np.column_stack((bx_mask + ox.ravel(), by_mask + oy.ravel())).astype(np.float32)
    ix = np.clip(np.rint((1.0 - s_out) * tx + s_out * cands_b[:, 0][:, None, None] + r_out * ct36).astype(int), 0, w - 1)
    iy = np.clip(np.rint((1.0 - s_out) * ty + s_out * cands_b[:, 1][:, None, None] + r_out * st36).astype(int), 0, h - 1)
    vals = ndog[iy, ix]
    med = np.median(vals, axis=2)
    ac = med - cv2.GaussianBlur(med, (7, 1), 2.0)
    sc = np.ones(len(cands_b), dtype=np.float32)
    for q in range(4):
        qm = np.median(vals[:, :, q * 9:(q + 1) * 9], axis=2)
        sc *= np.maximum(0.0, np.mean(qm * ac, axis=1))
    bi = int(np.argmax(sc))
    if float(sc[bi]) <= 0.0:
        return bx_mask, by_mask
    return float(cands_b[bi, 0]), float(cands_b[bi, 1])


def _ring_coherence_score(
    ndog: np.ndarray,
    tx: float,
    ty: float,
    bx: float,
    by: float,
    r_base: float,
    e1: float = 0.0,
    e2: float = 0.0,
) -> float:
    """评估参数化同心纹模型的四象限解释方差得分（越大越同心）。"""
    rs = np.linspace(max(6.0, 0.10 * r_base), min(0.85 * r_base, 85.0), 40)[:, None]
    ths = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)[None, :]
    ct, st = np.cos(ths), np.sin(ths)
    sr = rs / r_base
    mx = ((1.0 - sr) * tx + sr * bx + rs * ((1.0 - e1) * ct - e2 * st)).astype(np.float32)
    my = ((1.0 - sr) * ty + sr * by + rs * (-e2 * ct + (1.0 + e1) * st)).astype(np.float32)
    vals = cv2.remap(ndog, mx, my, cv2.INTER_LINEAR)
    med = np.median(vals, axis=1)
    ac = med - cv2.GaussianBlur(med.reshape(-1, 1), (1, 7), 2.0).ravel()
    q_corrs = [max(0.0, float(np.mean(np.median(vals[:, q * 9:(q + 1) * 9], axis=1) * ac))) for q in range(4)]
    return float(math.pow(max(1e-12, np.prod(q_corrs)), 0.25))


def _joint_align_cone(
    ndog: np.ndarray,
    smooth: np.ndarray,
    tx0: float,
    ty0: float,
    bx0: float,
    by0: float,
    r_base: float,
    cfg: RefTipTopRingsConfig,
    *,
    n_passes: int = 3,
    max_nfev: int = 60,
    gradients: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    apex: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float, float, int, float]:
    """多轮联合非线性最小二乘对齐锥尖、轴向偏移与共椭圆度。"""
    tx, ty, bx, by = tx0, ty0, bx0, by0
    e1 = e2 = 0.0
    n_rings = 0
    fit_rms = 0.0
    ths = np.linspace(0.0, 2.0 * math.pi, cfg.n_angles, endpoint=False, dtype=np.float32)
    ct, st = np.cos(ths), np.sin(ths)
    r_hi = min(cfg.r_max_px, 0.94 * r_base)
    rs = np.arange(cfg.r_min_px, r_hi, 0.5, dtype=np.float32)
    if len(rs) < 10:
        return tx, ty, bx, by, e1, e2, 0, fit_rms

    half_bands = (5, 4, 3)[:n_passes]
    for half_b in half_bands:
        sr = rs[:, None] / r_base
        rx_off = rs[:, None] * ((1.0 - e1) * ct[None, :] - e2 * st[None, :])
        ry_off = rs[:, None] * (-e2 * ct[None, :] + (1.0 + e1) * st[None, :])
        mx = ((1.0 - sr) * tx + sr * bx + rx_off).astype(np.float32)
        my = ((1.0 - sr) * ty + sr * by + ry_off).astype(np.float32)
        polar = cv2.remap(ndog, mx, my, cv2.INTER_LINEAR)
        polar_sm = cv2.remap(smooth, mx, my, cv2.INTER_LINEAR)
        if gradients is not None:
            polar = _sector_ring_signal(polar, gradients, mx, my, ct, st)
        prof = np.median(polar, axis=1)

        all_px: list[np.ndarray] = []
        all_py: list[np.ndarray] = []
        ring_ids: list[np.ndarray] = []
        r_inits: list[float] = []
        rid = 0
        min_pts = max(30, cfg.min_ring_points)
        for sign in (1.0, -1.0):
            ps = sign * prof
            pks = np.where((ps[1:-1] > ps[:-2]) & (ps[1:-1] > ps[2:]) & (ps[1:-1] > 0.08))[0] + 1
            for pk in pks:
                px_pt, py_pt = _extract_ring_points_vectorized(
                    polar, polar_sm, rs, ct, st, int(pk), half_b, sign,
                    tx, ty, bx, by, e1, e2, r_base,
                )
                if len(px_pt) >= min_pts:
                    all_px.append(px_pt)
                    all_py.append(py_pt)
                    ring_ids.append(np.full(len(px_pt), rid, dtype=np.int32))
                    r_inits.append(float(rs[pk]))
                    rid += 1
        if len(r_inits) < 3:
            break
        pts_arr = np.column_stack((np.concatenate(all_px), np.concatenate(all_py)))
        rids = np.concatenate(ring_ids)
        p0 = np.array([tx, ty, (bx - tx) / r_base, (by - ty) / r_base, e1, e2, *r_inits], dtype=np.float64)

        def geometry(p: np.ndarray):
            rk = p[6:][rids]
            dx = pts_arr[:, 0] - (p[0] + p[2] * rk)
            dy = pts_arr[:, 1] - (p[1] + p[3] * rk)
            ux = (1.0 + p[4]) * dx + p[5] * dy
            vy = p[5] * dx + (1.0 - p[4]) * dy
            return rk, dx, dy, ux, vy, np.hypot(ux, vy)

        def resid(p: np.ndarray) -> np.ndarray:
            rk, _, _, _, _, norm = geometry(p)
            residuals = norm - rk
            if apex is not None:
                # 锥尖约束在环覆盖不均、中心与斜率相互补偿时仍可定位。
                return np.concatenate((residuals, 2 * (p[:2] - apex)))
            return residuals

        row = np.arange(len(rids))

        def jacobian(p: np.ndarray) -> np.ndarray:
            rk, dx, dy, ux, vy, norm = geometry(p)
            safe_norm = np.maximum(norm, 1e-9)
            u, v = ux / safe_norm, vy / safe_norm
            ddx = u * (1 + p[4]) + v * p[5]
            ddy = u * p[5] + v * (1 - p[4])
            jac = np.zeros((len(row) + (2 if apex is not None else 0), len(p)))
            jac[row, 0] = -ddx
            jac[row, 1] = -ddy
            jac[row, 2] = -rk * ddx
            jac[row, 3] = -rk * ddy
            jac[row, 4] = dx * u - dy * v
            jac[row, 5] = dy * u + dx * v
            jac[row, 6 + rids] = -1 - p[2] * ddx - p[3] * ddy
            if apex is not None:
                jac[-2, 0] = jac[-1, 1] = 2
            return jac

        opt = least_squares(resid, p0, jac=jacobian, loss="soft_l1", f_scale=0.35, max_nfev=max_nfev)
        tx, ty, kx, ky, e1, e2 = [float(v) for v in opt.x[:6]]
        e1 = float(np.clip(e1, -0.18, 0.18))
        e2 = float(np.clip(e2, -0.18, 0.18))
        bx, by = tx + kx * r_base, ty + ky * r_base
        n_rings = len(r_inits)
        fit_rms = math.sqrt(2 * opt.cost / len(rids))
    return tx, ty, bx, by, e1, e2, n_rings, fit_rms


def _ellipse_radial_residuals(pts: np.ndarray, cx: float, cy: float, ew: float, eh: float, ang_deg: float) -> np.ndarray:
    """计算二维点集到拟合椭圆的近似法向像素残差。"""
    rad = math.radians(ang_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    rx = max(ew * 0.5, 1e-3)
    ry = max(eh * 0.5, 1e-3)
    norm_r = np.hypot((dx * ca + dy * sa) / rx, (-dx * sa + dy * ca) / ry)
    return np.abs(norm_r - 1.0) * math.sqrt(rx * ry)


def _fit_individual_rings_and_extrapolate(
    ndog: np.ndarray,
    smooth: np.ndarray,
    tx: float,
    ty: float,
    bx: float,
    by: float,
    e1: float,
    e2: float,
    r_base: float,
    offset_xy: tuple[float, float],
    cfg: RefTipTopRingsConfig,
    gradients: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[tuple[float, float], float, tuple[float, float], list[RingEllipse]] | None:
    """在对齐后的锥体坐标系中逐圈独立拟合椭圆并将椭圆中心线性外推至半径 0。"""
    ths = np.linspace(0.0, 2.0 * math.pi, cfg.n_angles, endpoint=False, dtype=np.float32)
    ct, st = np.cos(ths), np.sin(ths)
    r_hi = min(cfg.r_max_px, 0.94 * r_base)
    rs = np.arange(cfg.r_min_px, r_hi, 0.5, dtype=np.float32)
    if len(rs) < 10:
        return None
    sr = rs[:, None] / r_base
    rx_off = rs[:, None] * ((1.0 - e1) * ct[None, :] - e2 * st[None, :])
    ry_off = rs[:, None] * (-e2 * ct[None, :] + (1.0 + e1) * st[None, :])
    mx = ((1.0 - sr) * tx + sr * bx + rx_off).astype(np.float32)
    my = ((1.0 - sr) * ty + sr * by + ry_off).astype(np.float32)
    polar = cv2.remap(ndog, mx, my, cv2.INTER_LINEAR)
    polar_sm = cv2.remap(smooth, mx, my, cv2.INTER_LINEAR)
    if gradients is not None:
        polar = _sector_ring_signal(polar, gradients, mx, my, ct, st)
    prof = np.median(polar, axis=1)

    x0, y0 = offset_xy
    candidates: list[RingEllipse] = []
    half_b = 4
    for polarity in (1, -1):
        ps = float(polarity) * prof
        pks = np.where((ps[1:-1] > ps[:-2]) & (ps[1:-1] > ps[2:]) & (ps[1:-1] > 0.08))[0] + 1
        for pk in pks:
            px_pt, py_pt = _extract_ring_points_vectorized(
                polar, polar_sm, rs, ct, st, int(pk), half_b, float(polarity),
                tx, ty, bx, by, e1, e2, r_base,
            )
            if len(px_pt) < cfg.min_ring_points:
                continue

            pts_arr = np.column_stack((px_pt, py_pt)).astype(np.float32)
            (cx, cy), (ew, eh), ang = cv2.fitEllipse(pts_arr)
            for _ in range(3):
                res = _ellipse_radial_residuals(pts_arr, cx, cy, ew, eh, ang)
                thr = max(0.65, 2.2 * float(np.median(res)))
                inl = res < thr
                if np.count_nonzero(inl) < max(20, cfg.min_ring_points - 10):
                    break
                if np.all(inl):
                    break
                pts_arr = pts_arr[inl]
                (cx, cy), (ew, eh), ang = cv2.fitEllipse(pts_arr)
            res = _ellipse_radial_residuals(pts_arr, cx, cy, ew, eh, ang)
            rms = float(np.sqrt(np.mean(res * res)))
            a_maj = max(ew, eh) * 0.5
            b_min = min(ew, eh) * 0.5
            if not (math.isfinite(rms) and math.isfinite(a_maj) and a_maj > 0):
                continue
            if rms <= cfg.max_ring_rms_px and (b_min / a_maj) >= cfg.min_axis_ratio and len(pts_arr) >= cfg.min_ring_points:
                candidates.append(
                    RingEllipse(
                        center_uv=(float(cx + x0), float(cy + y0)),
                        semi_major_px=float(a_maj),
                        semi_minor_px=float(b_min),
                        angle_deg=float(ang),
                        fit_rms_px=rms,
                        n_points=int(len(pts_arr)),
                        polarity=polarity,
                    )
                )

    candidates.sort(key=lambda r: r.semi_major_px)
    dedup: list[RingEllipse] = []
    for ring in candidates:
        if dedup and abs(ring.semi_major_px - dedup[-1].semi_major_px) < 1.5 and ring.polarity == dedup[-1].polarity:
            if ring.fit_rms_px < dedup[-1].fit_rms_px:
                dedup[-1] = ring
        else:
            dedup.append(ring)

    if len(dedup) < cfg.min_rings:
        return None

    r_eq = np.array([math.sqrt(r.semi_major_px * r.semi_minor_px) for r in dedup], dtype=np.float64)
    cx_e = np.array([r.center_uv[0] for r in dedup], dtype=np.float64)
    cy_e = np.array([r.center_uv[1] for r in dedup], dtype=np.float64)
    base_w = np.array([1.0 / (r.fit_rms_px + 0.1) for r in dedup], dtype=np.float64)
    w_fit = base_w.copy()
    kx = ky = 0.0
    cx0 = cy0 = 0.0
    err = np.zeros_like(r_eq)
    for _ in range(5):
        kx, cx0 = [float(v) for v in np.polyfit(r_eq, cx_e, 1, w=w_fit)]
        ky, cy0 = [float(v) for v in np.polyfit(r_eq, cy_e, 1, w=w_fit)]
        err = np.hypot(cx_e - (kx * r_eq + cx0), cy_e - (ky * r_eq + cy0))
        mad = max(0.12, 1.4826 * float(np.median(err)))
        # Tukey 截断：排除明显跳环或畸变的外推异常环
        u = err / (3.8 * mad + 1e-6)
        tukey = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        if np.count_nonzero(tukey > 0.05) >= max(3, cfg.min_rings):
            w_fit = base_w * tukey
        else:
            w_fit = base_w * np.minimum(1.0, 2.5 * mad / (err + 1e-6))

    inliers = w_fit > 0.05 * base_w
    if np.count_nonzero(inliers) >= 3:
        extrap_rms = float(np.sqrt(np.mean(err[inliers] ** 2)))
        kept_rings = [ring for ring, keep in zip(dedup, inliers) if keep]
    else:
        extrap_rms = float(np.sqrt(np.mean(err * err)))
        kept_rings = dedup
    return (cx0, cy0), extrap_rms, (kx, ky), kept_rings


def _candidate_score(
    rings: tuple[RingEllipse, ...] | list[RingEllipse],
    extrap_rms: float, coherence: float, tip: tuple[float, float],
    apex: tuple[float, float] | None,
) -> float:
    """使用有效环的数量、圆度、相干性及拟合残差在同一尺度下比较候选。"""
    circularity = sum(r.semi_minor_px / r.semi_major_px for r in rings) / len(rings)
    agreement = 1.0 if apex is None else 2.0 / (1.0 + (math.dist(tip, apex) / 5.0) ** 2)
    return len(rings) * circularity * (1.0 + coherence) * agreement / (1.0 + extrap_rms)


class RefTipTopRingsDetector:
    """主相机斜视标定锥尖同心纹椭圆外推检测器。"""

    def __init__(self, config: RefTipTopRingsConfig | dict | None = None) -> None:
        if isinstance(config, RefTipTopRingsConfig):
            self.config = config
        elif isinstance(config, dict):
            fields = RefTipTopRingsConfig.__dataclass_fields__
            self.config = RefTipTopRingsConfig(**{k: v for k, v in config.items() if k in fields})
        else:
            self.config = RefTipTopRingsConfig()

    def detect(
        self,
        image: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
    ) -> RefTipTopRingsResult:
        """从彩色或灰度主相机图像中自动定位标定锥并用同心纹外推锥尖亚像素位置。"""
        with _single_thread_blas():
            return self._detect_impl(image, roi=roi)

    def _detect_impl(
        self,
        image: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
    ) -> RefTipTopRingsResult:
        started = perf_counter()

        def done(**kw) -> RefTipTopRingsResult:
            return RefTipTopRingsResult(elapsed_ms=(perf_counter() - started) * 1000.0, **kw)

        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError("需要二维灰度图或三通道 BGR 图像")
        if arr.dtype != np.uint8 or not arr.size:
            raise ValueError("需要非空 uint8 图像")

        cfg = self.config
        h_full, w_full = arr.shape[:2]
        rx0, ry0, rx1, ry1 = (0, 0, w_full, h_full) if roi is None else roi
        rx0 = max(0, int(rx0))
        ry0 = max(0, int(ry0))
        rx1 = min(w_full, int(rx1))
        ry1 = min(h_full, int(ry1))
        if rx1 - rx0 < 48 or ry1 - ry0 < 48:
            return done(diagnostic="搜索 ROI 尺寸过小")

        # 仅对覆盖 ROI 及候选扩边的区域做 BGR->GRAY，避免局部跟踪时转换全图（像素逐位一致）。
        margin = max(200, 2 * cfg.crop_half_px)
        gx0 = max(0, rx0 - margin)
        gy0 = max(0, ry0 - margin)
        gx1 = min(w_full, rx1 + margin)
        gy1 = min(h_full, ry1 + margin)
        if arr.ndim == 3:
            if (gx1 - gx0) * (gy1 - gy0) < int(0.75 * w_full * h_full):
                gray_region = cv2.cvtColor(arr[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2GRAY)
            else:
                gx0, gy0, gx1, gy1 = 0, 0, w_full, h_full
                gray_region = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            gx0, gy0, gx1, gy1 = 0, 0, w_full, h_full
            gray_region = arr

        def _gray_slice(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
            if x0 >= gx0 and y0 >= gy0 and x1 <= gx1 and y1 <= gy1:
                return gray_region[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
            sub = arr[y0:y1, x0:x1]
            return cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub

        sub_gray = _gray_slice(rx0, ry0, rx1, ry1)
        sh, sw = sub_gray.shape

        def _collect_and_fit(centers_list: list[tuple[float, float]]) -> RefTipTopRingsResult | None:
            crop_candidates: list[tuple[int, int, int, int]] = []
            if min(sh, sw) > 520:
                for cx_c, cy_c in centers_list:
                    half = cfg.crop_half_px
                    gx_c = rx0 + cx_c
                    gy_c = ry0 + cy_c
                    cx0 = max(0, min(w_full - 2 * half, int(round(gx_c)) - half))
                    cy0 = max(0, min(h_full - 2 * half, int(round(gy_c)) - half))
                    cx1 = min(w_full, cx0 + 2 * half)
                    cy1 = min(h_full, cy0 + 2 * half)
                    crop_candidates.append((cx0, cy0, cx1, cy1))
            if not crop_candidates:
                crop_candidates = [(rx0, ry0, rx1, ry1)]

            cones = []
            for cx0, cy0, cx1, cy1 in crop_candidates:
                crop = arr[cy0:cy1, cx0:cx1]
                g = _gray_slice(cx0, cy0, cx1, cy1).astype(np.float32)
                if crop.ndim == 3:
                    rw = float(np.clip(cfg.red_weight, 0.0, 1.0))
                    luma = (1.0 - rw) * g + rw * crop[:, :, 2].astype(np.float32)
                else:
                    luma = g
                ndog, smooth, osc = _compute_ndog_and_osc(luma)
                extracted = _extract_cone_mask(osc, smooth, cfg)
                if extracted is None:
                    continue
                cmask, area, _ = extracted
                if cfg.dark_window:
                    ys_c, xs_c = np.where(cmask > 0)
                    bx_mask, by_mask = float(xs_c.mean()), float(ys_c.mean())
                    r_base = float(np.clip(math.sqrt(area / math.pi) - 10.0, 35.0, 140.0))
                    yy, xx = np.ogrid[:g.shape[0], :g.shape[1]]
                    radius = np.hypot(xx - bx_mask, yy - by_mask)
                    core = g[radius < min(70.0, 0.7 * r_base)]
                    r_out_lo = max(120.0, 1.25 * r_base)
                    r_out_hi = min(185.0, 1.65 * r_base)
                    surround = g[(radius >= r_out_lo) & (radius <= r_out_hi)]
                    if surround.size >= 50 and core.size > 0 and np.median(surround) >= cfg.dark_surround_ratio * np.median(core):
                        continue
                cones.append((cx0, cy0, g, luma, ndog, smooth, cmask, area, crop))

            if not cones:
                return None
            scored = []
            for cone in cones:
                result = self._fit_candidate(cone, done)
                if result.point_uv is None:
                    continue
                u, v = result.point_uv
                if not (rx0 <= u < rx1 and ry0 <= v < ry1):
                    continue
                score = _candidate_score(
                    result.rings, result.extrap_rms_px, result.coherence, result.point_uv, result.apex_uv,
                )
                distance = math.inf if result.apex_uv is None else math.dist(result.point_uv, result.apex_uv)
                scored.append((score, distance, result))
            if not scored:
                return None
            best_score = max(s[0] for s in scored)
            return min(
                (s for s in scored if s[0] >= 0.998 * best_score),
                key=lambda s: (s[1], -s[0], s[2].point_uv),
            )[2]

        # 定位包含完整标定锥的局部裁剪窗（对 ROI 适当扩边做 0.25 尺度粗搜以消除边界截断，但严格只保留落在 ROI 内的候选）
        if min(sh, sw) > 520:
            px0 = max(0, (rx0 - 200) // 4 * 4)
            py0 = max(0, (ry0 - 200) // 4 * 4)
            px1 = min(w_full, rx1 + 200)
            py1 = min(h_full, ry1 + 200)
            pad_gray = _gray_slice(px0, py0, px1, py1)
            coarse_centers = [
                (px0 + x - rx0, py0 + y - ry0)
                for x, y in _coarse_cone_candidates(pad_gray)
                if rx0 <= px0 + x < rx1 and ry0 <= py0 + y < ry1
            ]
            best = _collect_and_fit(coarse_centers) if coarse_centers else None
            if best is None and cfg.dark_window:
                dw_centers = _dark_window_candidates(sub_gray)
                if dw_centers:
                    best = _collect_and_fit(dw_centers)
        else:
            best = _collect_and_fit([])

        if best is None:
            return done(diagnostic="未识别到标定锥：候选未通过暗背景及同心纹质量检查")
        best.elapsed_ms = (perf_counter() - started) * 1000.0
        return best

    def _fit_candidate(self, cone, done) -> RefTipTopRingsResult:
        cfg = self.config
        ox, oy, g_raw, luma, ndog, smooth, cmask, area, crop = cone
        dist = cv2.distanceTransform(cmask, cv2.DIST_L2, 5)
        ys_c, xs_c = np.where(cmask > 0)
        bx_mask, by_mask = float(xs_c.mean()), float(ys_c.mean())
        r_base = float(np.clip(math.sqrt(area / math.pi) - 10.0, 35.0, 140.0))

        # 构造初始种子：内圈多扇区梯度投票 + 磨平小平台 DoG 亮斑
        g1g = cv2.GaussianBlur(g_raw, (0, 0), 0.7)
        g2g = cv2.GaussianBlur(g_raw, (0, 0), 2.0)
        dg = g1g - g2g
        ndog_g = dg / (np.sqrt(cv2.GaussianBlur(dg * dg, (0, 0), 6.0) + 1e-3) + 2.5)
        vote_seed = _inner_ring_vote_seed(ndog_g, dist, r_base)
        blob_seed = _flat_top_blob_seed(g_raw, dist, r_base)

        refined_seeds: list[tuple[float, float, float, float]] = []
        if vote_seed is not None:
            bx_r, by_r = _refine_base_center(ndog, vote_seed[0], vote_seed[1], bx_mask, by_mask, r_base)
            # 在投票种子邻域 ±6px 做小范围局部四象限同心度搜索，修正斜视偏置
            best_vs = vote_seed
            best_vc = -1.0
            for dx in range(-6, 7, 2):
                for dy in range(-6, 7, 2):
                    sx, sy = vote_seed[0] + dx, vote_seed[1] + dy
                    c = _ring_coherence_score(ndog, sx, sy, bx_r, by_r, r_base)
                    if c > best_vc:
                        best_vc = c
                        best_vs = (sx, sy)
            refined_seeds.append((best_vs[0], best_vs[1], bx_mask, by_mask))
            if math.hypot(bx_r - bx_mask, by_r - by_mask) > 3.0:
                refined_seeds.append((best_vs[0], best_vs[1], bx_r, by_r))
        if blob_seed is not None:
            bx_r, by_r = _refine_base_center(ndog, blob_seed[0], blob_seed[1], bx_mask, by_mask, r_base)
            refined_seeds.append((blob_seed[0], blob_seed[1], bx_mask, by_mask))
            if math.hypot(bx_r - bx_mask, by_r - by_mask) > 3.0:
                refined_seeds.append((blob_seed[0], blob_seed[1], bx_r, by_r))
        if not refined_seeds:
            refined_seeds.append((bx_mask, by_mask, bx_mask, by_mask))

        apex = _apex_from_sector_edges(crop, g_raw, (bx_mask, by_mask), r_base)
        apex_uv = None if apex is None else (apex[0] + ox, apex[1] + oy)
        alignments = []
        for sx, sy, bx_r, by_r in refined_seeds:
            tx_a, ty_a, bx_a, by_a, e1_a, e2_a, nr_a, fit_rms = _joint_align_cone(
                ndog, smooth, sx, sy, bx_r, by_r, r_base, cfg, n_passes=2, max_nfev=35,
            )
            coh = _ring_coherence_score(ndog, tx_a, ty_a, bx_a, by_a, r_base, e1=e1_a, e2=e2_a)
            score = coh * math.sqrt(nr_a) / (1 + 0.025 * fit_rms)
            distance = 0.0 if apex is None else math.dist((tx_a, ty_a), apex)
            alignments.append((nr_a >= cfg.min_rings, score, distance, (tx_a, ty_a, bx_a, by_a, e1_a, e2_a)))
        qualified = [a for a in alignments if a[0]] or alignments
        best_align_score = max(a[1] for a in qualified)
        # 跨种子的得分微差容易随噪声翻转。近似同分时选择更接近锥尖的解。
        _, _, _, best_align = min(
            (a for a in qualified if a[1] >= 0.998 * best_align_score),
            key=lambda a: (a[2], -a[1], a[3]),
        )
        tx_a, ty_a, bx_a, by_a, e1_a, e2_a, _, _ = _joint_align_cone(
            ndog, smooth, *best_align[:4], r_base, cfg, n_passes=3, max_nfev=60,
        )

        extrap = _fit_individual_rings_and_extrapolate(
            ndog, smooth, tx_a, ty_a, bx_a, by_a, e1_a, e2_a, r_base, (ox, oy), cfg,
        )
        disagreement = math.inf if extrap is None or apex_uv is None else math.dist(extrap[0], apex_uv)
        if apex is not None and disagreement > _APEX_AGREEMENT_PX:
            gradients = _ring_gradients(luma)
            recovery_score = -1.0
            recovery_options = _sector_base_seeds(ndog, apex, (bx_mask, by_mask), r_base)
            for bx_seed, by_seed in recovery_options:
                aligned = _joint_align_cone(
                    ndog, smooth, *apex, bx_seed, by_seed, r_base, cfg, gradients=gradients, apex=apex,
                )
                recovered = _fit_individual_rings_and_extrapolate(
                    ndog, smooth, *aligned[:6], r_base, (ox, oy), cfg, gradients=gradients,
                )
                if recovered is None:
                    continue
                uv, rms, slope, ellipses = recovered
                if (len(ellipses) < cfg.min_rings or rms > cfg.max_extrap_rms_px
                        or math.dist(uv, apex_uv) > _APEX_AGREEMENT_PX):
                    continue
                coherence = _ring_coherence_score(ndog, *aligned[:4], r_base, *aligned[4:6])
                score = _candidate_score(ellipses, rms, coherence, uv, apex_uv)
                if score > recovery_score:
                    recovery_score = score
                    # 结合灰度小平台与外推，减小不完整环点对截距的影响。
                    uv = tuple(0.25 * np.asarray(uv) + 0.75 * np.asarray(apex_uv))
                    extrap = (uv, rms, slope, ellipses)
                    tx_a, ty_a, bx_a, by_a, e1_a, e2_a = aligned[:6]
        elif 1.0 < disagreement <= _APEX_AGREEMENT_PX:
            # 两个估计相符时保留环外推为主，只减弱高光引起的微小偏移。
            uv, rms, slope, ellipses = extrap
            delta = np.asarray(apex_uv) - uv
            fraction = min(0.25, 0.75 / disagreement)
            extrap = (tuple(np.asarray(uv) + fraction * delta), rms, slope, ellipses)
        flat_top_uv = apex_uv
        if flat_top_uv is None and blob_seed is not None:
            flat_top_uv = (blob_seed[0] + ox, blob_seed[1] + oy)
        cone_center_uv = (float(bx_a + ox), float(by_a + oy))
        coherence = _ring_coherence_score(ndog, tx_a, ty_a, bx_a, by_a, r_base, e1_a, e2_a)
        if extrap is None:
            return done(
                flat_top_uv=flat_top_uv,
                cone_center_uv=cone_center_uv,
                cone_radius_px=r_base,
                diagnostic=f"有效拟合同心环数不足 {cfg.min_rings} 圈",
            )

        tip_uv, extrap_rms, slope_uv, rings = extrap
        reasons: list[str] = []
        if len(rings) < cfg.min_rings:
            reasons.append(f"有效拟合圈数 {len(rings)} 少于阈值 {cfg.min_rings}")
        if extrap_rms > cfg.max_extrap_rms_px:
            reasons.append(f"椭圆中心外推残差 {extrap_rms:.3f} px 超过阈值 {cfg.max_extrap_rms_px:g} px")

        if cfg.flat_top_clamp_px is not None and len(rings) >= cfg.min_rings and flat_top_uv is not None:
            # 斜视反光会让外推跨到相邻圈。用同一锥体的小平台峰约束外推。
            delta = np.asarray(tip_uv) - np.asarray(flat_top_uv)
            shift = float(np.linalg.norm(delta))
            if shift > cfg.flat_top_clamp_px:
                tip_uv = tuple(np.asarray(flat_top_uv) + delta * (cfg.flat_top_clamp_px / shift))

        mean_ring_rms = float(np.mean([r.fit_rms_px for r in rings]))
        if reasons:
            return done(
                point_uv=None,
                ring_count=len(rings),
                rings=tuple(rings),
                extrap_rms_px=extrap_rms,
                slope_uv_per_px=slope_uv,
                quality=0.0,
                focused=False,
                diagnostic="；".join(reasons),
                flat_top_uv=flat_top_uv,
                cone_center_uv=cone_center_uv,
                cone_radius_px=r_base,
            )

        extrap_score = max(0.0, 1.0 - extrap_rms / max(cfg.max_extrap_rms_px, 1e-6))
        ring_score = min(1.0, len(rings) / 18.0)
        fit_score = max(0.0, 1.0 - mean_ring_rms / max(cfg.max_ring_rms_px, 1e-6))
        quality = float(np.clip(0.45 * extrap_score + 0.30 * ring_score + 0.25 * fit_score, 0.05, 1.0))

        return done(
            point_uv=(float(tip_uv[0]), float(tip_uv[1])),
            ring_count=len(rings),
            rings=tuple(rings),
            extrap_rms_px=extrap_rms,
            slope_uv_per_px=slope_uv,
            quality=quality,
            focused=True,
            diagnostic="同心车削纹标定锥尖识别成功",
            apex_uv=apex_uv,
            coherence=coherence,
            flat_top_uv=flat_top_uv,
            cone_center_uv=cone_center_uv,
            cone_radius_px=r_base,
        )


def render_ref_tip_top_rings_overlay(
    image: np.ndarray,
    result: RefTipTopRingsResult,
    *,
    legacy_point_uv: tuple[float, float] | None = None,
    title: str | None = None,
    crop_size: int = 600,
    show_legacy: bool = True,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """绘制锥区域放大图（含各圈拟合椭圆、外推锥尖与全图缩略定位框）。"""
    arr = np.asarray(image)
    base_bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else arr.copy()
    rendered = base_bgr.copy()
    h, w = rendered.shape[:2]

    # 绘制拟合椭圆与检测点
    for idx, ring in enumerate(result.rings):
        color = (0, 210, 255) if ring.polarity > 0 else (255, 190, 60)
        center = (int(round(ring.center_uv[0])), int(round(ring.center_uv[1])))
        axes = (int(round(ring.semi_major_px)), int(round(ring.semi_minor_px)))
        if idx % 2 == 0 or len(result.rings) <= 12:
            cv2.ellipse(rendered, center, axes, ring.angle_deg, 0, 360, color, 2, cv2.LINE_AA)
        cv2.circle(rendered, center, 2, (255, 120, 255), -1, cv2.LINE_AA)

    if legacy_point_uv is not None:
        lp = (int(round(legacy_point_uv[0])), int(round(legacy_point_uv[1])))
        cv2.drawMarker(rendered, lp, (0, 140, 255), cv2.MARKER_TILTED_CROSS, 24, 2, cv2.LINE_AA)

    if result.point_uv is not None:
        tp = (int(round(result.point_uv[0])), int(round(result.point_uv[1])))
        cv2.circle(rendered, tp, 9, (0, 255, 80), 2, cv2.LINE_AA)
        cv2.drawMarker(rendered, tp, (0, 255, 80), cv2.MARKER_CROSS, 36, 2, cv2.LINE_AA)

    # 裁剪放大区域
    anchor = result.cone_center_uv or result.point_uv or (w * 0.5, h * 0.5)
    half = crop_size // 2
    x0 = max(0, min(w - crop_size, int(round(anchor[0])) - half))
    y0 = max(0, min(h - crop_size, int(round(anchor[1])) - half))
    x1 = min(w, x0 + crop_size)
    y1 = min(h, y0 + crop_size)
    crop = rendered[y0:y1, x0:x1].copy()

    # 右下角嵌入全图缩略图，标出搜索区、放大裁剪区与锥尖位置，便于确认整体取景
    ch, cw = crop.shape[:2]
    thumb_w = min(180, max(80, cw // 3))
    thumb_h = max(1, round(thumb_w * h / max(1, w)))
    if thumb_h <= ch - 70 and thumb_w <= cw - 20:
        thumb = cv2.resize(base_bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        sx, sy = thumb_w / max(1, w), thumb_h / max(1, h)
        if roi is not None:
            rx0, ry0, rx1, ry1 = roi
            cv2.rectangle(
                thumb,
                (int(round(rx0 * sx)), int(round(ry0 * sy))),
                (max(0, int(round(rx1 * sx)) - 1), max(0, int(round(ry1 * sy)) - 1)),
                (255, 160, 40),
                1,
            )
        cv2.rectangle(
            thumb,
            (int(round(x0 * sx)), int(round(y0 * sy))),
            (max(0, int(round(x1 * sx)) - 1), max(0, int(round(y1 * sy)) - 1)),
            (0, 230, 255),
            2,
        )
        if result.point_uv is not None:
            tu = int(round(result.point_uv[0] * sx))
            tv = int(round(result.point_uv[1] * sy))
            cv2.circle(thumb, (tu, tv), 4, (0, 255, 80), 1, cv2.LINE_AA)
            cv2.drawMarker(thumb, (tu, tv), (0, 255, 80), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        cv2.rectangle(thumb, (0, 0), (thumb_w - 1, thumb_h - 1), (220, 220, 220), 1)
        pad = 8
        crop[ch - thumb_h - pad:ch - pad, cw - thumb_w - pad:cw - pad] = thumb

    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    font = next(
        (
            ImageFont.truetype(str(p), 16)
            for p in (
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
            )
            if p.is_file()
        ),
        ImageFont.load_default(),
    )
    header = f"{title}  " if title else ""
    if result.point_uv is not None:
        lines = [
            f"{header}新锥尖 ({result.point_uv[0]:.2f}, {result.point_uv[1]:.2f}) px",
            f"圈数={result.ring_count}  外推RMS={result.extrap_rms_px:.3f}px  质量={result.quality:.2f}",
        ]
    else:
        lines = [f"{header}识别失败：{result.diagnostic}"]
    if show_legacy and legacy_point_uv is None:
        lines.append("旧RefTipTopDetector: 失败 (候选不唯一/未检出)")
    elif show_legacy:
        lines.append(f"旧RefTipTopDetector: ({legacy_point_uv[0]:.2f}, {legacy_point_uv[1]:.2f})")
    for i, text in enumerate(lines):
        draw.text((10, 10 + i * 22), text, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
