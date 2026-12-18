"""Gen1 hair detection primitives, ported from pluck-hair detect.py."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import chain
import math
from threading import Lock
from dataclasses import dataclass, field, replace
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from . import _kernels
HAIR_TYPE = "hair"
CRUMB_TYPE = "crumb"

_KERNEL_CACHE: dict[tuple[str, int], np.ndarray] = {}
_POOLS: dict[int, ThreadPoolExecutor] = {}
_POOL_LOCK = Lock()


def _get_pool(workers: int) -> ThreadPoolExecutor:
    workers = min(8, max(1, workers))
    with _POOL_LOCK:
        if workers not in _POOLS:
            _POOLS[workers] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hair-core")
        return _POOLS[workers]


def _parallel_map_chunks(fn, items: list, *, min_items: int = 16, workers: int = 4) -> list:
    """将独立任务按块分派到线程池，按原顺序合并返回。"""
    n = len(items)
    if n < min_items or workers <= 1:
        return [fn(item) for item in items]
    pool = _get_pool(workers)
    step = (n + workers - 1) // workers
    futures = [pool.submit(lambda chunk: [fn(x) for x in chunk], items[i:i + step])
               for i in range(0, n, step)]
    return [result for future in futures for result in future.result()]


def _ones_kernel(k: int) -> np.ndarray:
    key = ("ones", k)
    ker = _KERNEL_CACHE.get(key)
    if ker is None:
        ker = np.ones((k, k), np.uint8)
        _KERNEL_CACHE[key] = ker
    return ker


def _ellipse_kernel(k: int) -> np.ndarray:
    key = ("ellipse", k)
    ker = _KERNEL_CACHE.get(key)
    if ker is None:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        _KERNEL_CACHE[key] = ker
    return ker


def _percentile_u8(arr: np.ndarray, q: float) -> float:
    """对 uint8 数组精确计算分位数，结果与 np.percentile 等价。"""
    n = arr.size
    if n == 0:
        raise ValueError("empty array")
    if n == 1:
        return float(arr.flat[0])
    if _kernels.njit is not None and arr.ndim == 1 and n <= 4096:
        return _kernels.percentile_u8_flat(arr, float(q))
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    if n < 256:
        flat = arr.ravel()
        if lo == hi:
            return float(np.partition(flat, lo)[lo])
        p = np.partition(flat, (lo, hi))
        v_lo, v_hi = float(p[lo]), float(p[hi])
        if frac >= 0.5:
            return v_hi - (v_hi - v_lo) * (1.0 - frac)
        return v_lo + (v_hi - v_lo) * frac
    if _kernels.njit is not None and arr.ndim == 2 and not arr.flags.c_contiguous and n < 2**24:
        return _kernels.percentile_u8_roi(arr, float(q))
    if not arr.flags.c_contiguous and arr.ndim == 2:
        hist = cv2.calcHist([arr], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    else:
        hist = np.bincount(arr.ravel(), minlength=256)
    cs = np.cumsum(hist)
    v_lo = int(np.searchsorted(cs, lo, side="right"))
    if lo == hi:
        return float(v_lo)
    v_hi = int(np.searchsorted(cs, hi, side="right"))
    if frac >= 0.5:
        return v_hi - (v_hi - v_lo) * (1.0 - frac)
    return v_lo + (v_hi - v_lo) * frac


def _median_u8(arr: np.ndarray) -> float:
    return _percentile_u8(arr, 50.0)

def clump_paleness(det, gray_full, *, cfg) -> tuple:
    """回 ``(中位灰/局部背景, 外接框内偏暗占比)``; 算不出来回 ``(None, None)``。

    **逐字复刻** ``src/workers/vision.py`` 的 ``_target_darkness``: 局部背景取轮廓**外**、
    padded ROI **内**那一圈的中位灰; 偏暗占比量的是**外接框内**(不是轮廓内 —— 轮廓本来
    就是沿着暗区画的, 算在里面会饱和)。两处定义必须一致, 见上方 ⚠️。

    算不出来一律回 ``(None, None)`` 而不是抛 —— 判据那边把 ``None`` 当"这道门不表态",
    也就是**放行**。失效方向选放行: 一个算不出暗度的目标去戳一下, 代价是一针; 而拒绝
    启动或静默丢弃, 代价是整轮。
    """
    try:
        arr = getattr(det, 'polygon_arr', None)
        if arr is not None:
            if len(arr) < 3:
                return (None, None, 'polygon has fewer than three points')
        else:
            poly = getattr(det, 'polygon_xy', None) or []
            if len(poly) < 3:
                return (None, None, 'polygon has fewer than three points')
            arr = np.asarray(poly, np.int32)
        h, w = gray_full.shape[:2]
        x, y, bw, bh = cv2.boundingRect(arr)
        if bw <= 0 or bh <= 0:
            return (None, None, 'empty bounding box')
        pad = max(cfg.pale_min_pad, int(0.25 * max(bw, bh)))
        x1, y1 = (max(0, x - pad), max(0, y - pad))
        x2, y2 = (min(w, x + bw + pad), min(h, y + bh + pad))
        if x2 - x1 < 3 or y2 - y1 < 3:
            return (None, None, 'padded region too small')
        gray = gray_full[y1:y2, x1:x2]
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, [arr], 255, offset=(-x1, -y1))
        inside = gray[mask > 0]
        outside = gray[mask == 0]
        if inside.size < 8 or outside.size < 8:
            return (None, None, 'insufficient inside or background pixels')
        if inside.size > cfg.pale_sample_max:
            inside = inside[::max(1, inside.size // cfg.pale_sample_max)]
        if outside.size > cfg.pale_sample_max:
            outside = outside[::max(1, outside.size // cfg.pale_sample_max)]
        bg = _median_u8(outside) if outside.dtype == np.uint8 else float(np.median(outside))
        if bg <= 1e-06:
            return (None, None, 'background is too dark')
        ratio = (_median_u8(inside) if inside.dtype == np.uint8 else float(np.median(inside.astype(np.float32)))) / bg
        bx1, by1 = (max(0, x - x1), max(0, y - y1))
        bx2, by2 = (min(gray.shape[1], bx1 + bw), min(gray.shape[0], by1 + bh))
        dfrac = None
        if bx2 > bx1 + 2 and by2 > by1 + 2:
            thresh = bg - cfg.pale_dark_margin
            dfrac = float((gray[by1:by2, bx1:bx2] < thresh).mean())
        return (ratio, dfrac, None if dfrac is not None else 'bounding box too small for dark fraction')
    except (ValueError, TypeError, OverflowError, FloatingPointError, ArithmeticError, cv2.error):
        return (None, None, 'numeric measurement error')

def _blur_background(gray: np.ndarray, *, cfg) -> np.ndarray:
    """The σ15 local-background estimate for the line / fiber-density passes.

    A σ15 Gaussian keeps only the low-frequency background, so we can estimate it at
    ``_LINE_BLUR_SCALE`` resolution (INTER_AREA downscale -> σ15*scale blur -> INTER_LINEAR
    upscale) instead of full res, cutting the ~12ms full-res Gaussian roughly in half with a
    near-identical result. ``_LINE_BLUR_SCALE >= 1.0`` runs the exact full-res blur (baseline)."""
    s = cfg.line_blur_scale
    if s >= 1.0:
        return cv2.GaussianBlur(gray, (0, 0), cfg.line_blur_sigma)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bg = cv2.GaussianBlur(small, (0, 0), cfg.line_blur_sigma * s)
    return cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)

@dataclass(frozen=True)
class _BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def intersects(self, other: _BBox) -> bool:
        return self.x1 < other.x2 and self.y1 < other.y2 and self.x2 > other.x1 and self.y2 > other.y1

    def padded(self, pad: float) -> _BBox:
        return _BBox(self.x1 - pad, self.y1 - pad, self.x2 + pad, self.y2 + pad)

@dataclass(frozen=True)
class HairClump:
    """A detected hair blob. Duck-typed to the SegDetection surface so
    ``render_pipeline`` draws it (polygon fill + bbox + pick cross) unchanged.

    ``eligible_for_pick`` controls robot action only: all clumps are rendered, but only
    eligible clumps are returned as Hair targets to the pluck loop.
    """
    pick_point_xy: tuple[float, float]
    bbox: _BBox
    polygon_xy: list
    confidence: float
    mask_area: int
    object_type: str = 'hair'
    pick_angle_deg: float | None = None
    pick_method: str = 'cv-dark'
    eligible_for_pick: bool = True
    reject_reason: str | None = None
    thick_radius: float = 0.0
    length_px: float = 0.0
    polygon_arr: np.ndarray | None = field(default=None, repr=False, compare=False)


def _has_poly(c: HairClump) -> bool:
    """判断毛团是否已有非空轮廓（优先读取延迟转列表的 polygon_arr）。"""
    return (c.polygon_arr is not None and len(c.polygon_arr) > 0) or bool(c.polygon_xy)


def _poly_len(c: HairClump) -> int:
    """返回毛团轮廓顶点数（优先读取 polygon_arr）。"""
    return len(c.polygon_arr) if c.polygon_arr is not None else len(c.polygon_xy)


def _poly_i32(c: HairClump) -> np.ndarray:
    """以 int32 数组形式返回轮廓坐标，等价替代 np.asarray(c.polygon_xy, np.int32)。"""
    if c.polygon_arr is not None:
        return c.polygon_arr
    return np.asarray(c.polygon_xy, np.int32)


def _contour_arr(contour: np.ndarray, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """把 OpenCV 轮廓直接展平为连续 int32 Nx2 数组，推迟或省去 .tolist() 转换。"""
    xy = np.ascontiguousarray(contour[:, 0], dtype=np.int32)
    if offset != (0, 0):
        xy = xy + np.asarray(offset, dtype=np.int32)
    return xy


def _polygon_xy(contour, offset=(0, 0)):
    xy = contour[:, 0]
    if offset != (0, 0):
        xy = xy + offset
    return list(map(tuple, xy.tolist()))


def _hair_pick_point(filled: np.ndarray, dist: np.ndarray | None=None, *, cfg,
                     coords: tuple[np.ndarray, np.ndarray] | None = None,
                     pts: np.ndarray | None = None) -> tuple[int, int, float, float]:
    """A grasp point ON the blob: the THICKEST pixel of the MID-LENGTH slice.

    The contour centroid lands in the concave bay of a C-curved hair (off the hair),
    which is the bug this fixes. Instead: PCA major axis -> take the middle slice along
    its length -> pick the distance-transform-thickest pixel there (mid-section, on the
    hair, with the most material). If that mid point is too thin, fall back to the
    thickest pixel overall (most material / usually the anchored root).
    Returns (px, py, thickness_px, angle_deg) in the ``filled`` image's local coords.

    ``dist`` is the L2 distance transform of ``filled``; pass the one the caller already
    computed for its median-thickness gate so it isn't recomputed here (it was, on every blob).
    """
    if dist is None:
        dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    if pts is None:
        if _kernels.njit is not None:
            if coords is None:
                pts = _kernels.mask_points_f32(filled)
            else:
                pts = _kernels.coords_to_points_f32(coords[0], coords[1])
        else:
            ys, xs = np.nonzero(filled) if coords is None else coords
            pts = np.column_stack([xs, ys]).astype(np.float32)
    if _kernels.njit is not None and len(pts) <= 128:
        cen = _kernels.center_points_f32(pts)
    else:
        cen = pts - pts.mean(axis=0)
    svd_in = cen[::-(-len(cen) // cfg.geom_subsample_target)] if len(cen) > cfg.geom_subsample_over else cen
    _, _, vt = np.linalg.svd(svd_in, full_matrices=False)
    axis = vt[0]
    if _kernels.njit is not None and dist.dtype == np.float32:
        px, py, thick = _kernels.pick_from_axis(
            pts, cen, axis, float(cfg.hair_mid_band), float(cfg.hair_min_thick), dist)
    else:
        proj = cen @ axis
        span = float(proj.max() - proj.min()) or 1.0
        band = np.abs(proj - float(np.median(proj))) <= cfg.hair_mid_band * span
        if not band.any():
            band = np.ones(len(proj), dtype=bool)
        cand = pts[band].astype(int)
        d_cand = dist[cand[:, 1], cand[:, 0]]
        j = int(np.argmax(d_cand))
        px, py, thick = (int(cand[j, 0]), int(cand[j, 1]), float(d_cand[j]))
        if thick < cfg.hair_min_thick:
            py, px = (int(v) for v in np.unravel_index(int(np.argmax(dist)), dist.shape))
            thick = float(dist[py, px])
    return (px, py, thick, float(np.degrees(np.arctan2(axis[1], axis[0]))))

def _component_gates(lab, stats, ids, dark, covered, *, cfg, fine=None, density=None, area=0):
    ids = np.asarray(ids, np.int64)
    results = np.zeros(len(ids), np.uint8)
    # The line pass has no density or fine-pixel condition.
    if fine is None:
        fine = dark
        density = np.empty((0, 0), np.uint16)
    workers = getattr(cfg, "worker_threads", 1)
    if workers > 1 and len(ids) >= 16:
        step = max(1, (len(ids) + workers - 1) // workers)

        def check(start):
            _kernels.component_gate(lab, stats, ids, dark, covered, fine, density, int(area),
                                    float(cfg.fiber_mean_dens_min), float(cfg.comp_p90_min),
                                    results, start, min(len(ids), start + step))

        _parallel_map_chunks(check, list(range(0, len(ids), step)), min_items=2, workers=workers)
    else:
        _kernels.component_gate(lab, stats, ids, dark, covered, fine, density, int(area),
                                float(cfg.fiber_mean_dens_min), float(cfg.comp_p90_min),
                                results, 0, len(ids))
    return results


def _prepare_line_mask(gray: np.ndarray, dark: np.ndarray, bg_ceiling: int | None, cfg):
    """计算局部线对比度二值掩膜并执行 8 连通域标记，便于与暗核轮廓步骤并行。"""
    bg_cap = bg_ceiling if bg_ceiling is not None else cfg.line_dark_max
    mask = cv2.compare(dark, cfg.line_contrast, cv2.CMP_GE)
    cv2.bitwise_and(mask, cv2.compare(gray, bg_cap, cv2.CMP_LT), mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse_kernel(cfg.line_close_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse_kernel(cfg.line_open_k))
    return cv2.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)


def _line_hairs(gray: np.ndarray, covered: np.ndarray, dark: np.ndarray | None=None, *, bg_ceiling: int | None=None, cfg, measure_thickness: bool = True, precomputed=None) -> list[HairClump]:
    """Local-contrast LINE pathway -> a list of HairClump to OR-union with the dark-core
    clumps. Catches thin/faint hairs that are darker than their LOCAL neighbourhood but
    not below the absolute dark-core band (see the ``_LINE_*`` note). ``covered`` is a
    bool mask of the dark-core clumps (filled + dilated); a candidate whose body mostly
    (>=50%) falls inside it is a fragment of an already-found dark blob and is skipped —
    so this path only ADDS what dark-core missed (a true union, not a double count).
    Each candidate is emitted with default eligibility/object_type; the FINAL length/area
    relabel in ``detect_hairs_cv`` decides pluckability for every clump (a long thin wisp now
    qualifies by length rather than being pre-rejected as "thin").

    ``dark`` is the local-darkness map ``subtract(σ15 blur, gray)``; pass the one the caller
    already computed (the fiber-density pass shares the same σ15 blur) so it isn't recomputed.
    """
    if dark is None:
        dark = cv2.subtract(cv2.GaussianBlur(gray, (0, 0), cfg.line_blur_sigma), gray)
    if precomputed is not None:
        n, lab, stats, _c = precomputed
    else:
        n, lab, stats, _c = _prepare_line_mask(gray, dark, bg_ceiling, cfg)
    if n <= 1:
        return []
    # 骨架像素是连通域的子集，面积不足时必定达不到现有骨架长度门槛。
    min_area = max(cfg.line_min_area, cfg.line_skel_min)
    valid_ids = [int(i) for i in (np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area) + 1)]
    if not valid_ids:
        return []
    dark_is_u8 = dark.dtype == np.uint8
    fast_gate = _kernels.njit is not None and dark_is_u8
    if fast_gate:
        valid_ids = [i for i, keep in zip(valid_ids, _component_gates(lab, stats, valid_ids, dark, covered, cfg=cfg))
                     if keep]

    def process(i: int) -> HairClump | None:
        area = int(stats[i, cv2.CC_STAT_AREA])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        comp = lab[y:y + h, x:x + w] == i
        if not fast_gate:
            # 先用 p90 快速淘汰约七成低对比噪点，再检查 covered，避免无效布尔掩膜开销。
            dvals = dark[y:y + h, x:x + w][comp]
            if dark_is_u8:
                if int(dvals.max()) < cfg.comp_p90_min or _percentile_u8(dvals, 90) < cfg.comp_p90_min:
                    return None
            elif float(np.percentile(dvals, 90)) < cfg.comp_p90_min:
                return None
            cov_sub = covered[y:y + h, x:x + w]
            if cov_sub.any() and np.count_nonzero(cov_sub & comp) * 2 >= area:
                return None
        skel_len = int(np.count_nonzero(skeletonize(comp)))
        if skel_len < cfg.line_skel_min:
            return None
        if area / skel_len > cfg.line_width_max:
            return None
        sub = comp.astype(np.uint8) * 255
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        if measure_thickness:
            coords = np.nonzero(comp)
            thick_radius = float(np.median(dist[coords]))
            lpx, lpy, _thick, angle = _hair_pick_point(sub, dist, cfg=cfg, coords=coords)
        else:
            thick_radius = 0.0
            lpx, lpy, _thick, angle = _hair_pick_point(sub, dist, cfg=cfg)
        px, py = (float(lpx + x), float(lpy + y))
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = max(cnts, key=cv2.contourArea) if cnts else None
        polygon_arr = _contour_arr(poly, (x, y)) if poly is not None else None
        return HairClump(pick_point_xy=(px, py), bbox=_BBox(float(x), float(y), float(x + w), float(y + h)),
                         polygon_xy=[], confidence=float(min(1.0, area / cfg.hair_area_norm)),
                         mask_area=area, pick_angle_deg=angle, pick_method='cv-line',
                         object_type=HAIR_TYPE, eligible_for_pick=True, reject_reason=None, thick_radius=thick_radius,
                         polygon_arr=polygon_arr)

    return [c for c in _parallel_map_chunks(process, valid_ids, workers=getattr(cfg, "worker_threads", 1)) if c is not None]

def _prepare_fiber_mask(gray: np.ndarray, dark: np.ndarray, bg_ceiling: int | None, cfg):
    """生成纤毛密度掩膜与连通域（同分辨率无边界风险时用 uint16 盒滤波替代 float32）。"""
    h, w = gray.shape
    ds = cfg.fiber_ds
    hs, ws = (h // ds, w // ds)
    fine_cap = bg_ceiling if bg_ceiling is not None else cfg.fiber_fine_gray_max
    if _kernels.njit is not None and gray.dtype == dark.dtype == np.uint8:
        fine_u8 = _kernels.threshold_pair(gray, dark, fine_cap, cfg.fiber_fine_dark, False)
    else:
        fine_u8 = ((dark >= cfg.fiber_fine_dark) & (gray < fine_cap)).astype(np.uint8)
    k = cfg.fiber_dens_win_ds
    area_k = k * k
    same_res = (ds == 1 and hs == h and ws == w)
    dens = None
    fine_sum = None
    if same_res and area_k < 65535:
        # 优先用 uint16 整数盒滤波避免整图 float32；仅当离散均值贴近阈值边界时回退 float32。
        fine_sum = cv2.boxFilter(fine_u8, cv2.CV_16U, (k, k), normalize=False)
        target = cfg.fiber_dens_th * area_k
        nearest_int = int(round(target))
        if abs(nearest_int / area_k - cfg.fiber_dens_th) > 1e-5:
            min_pass = int(math.floor(target)) + 1
            mask = cv2.compare(fine_sum, min_pass, cv2.CMP_GE)
        else:
            dens = cv2.boxFilter(fine_u8.astype(np.float32), -1, (k, k))
            mask = (dens > cfg.fiber_dens_th).astype(np.uint8)
    else:
        fine = fine_u8.astype(np.float32)
        fine_h = fine if same_res else cv2.resize(fine, (ws, hs), interpolation=cv2.INTER_AREA)
        dens = cv2.boxFilter(fine_h, -1, (k, k))
        mask = (dens > cfg.fiber_dens_th).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse_kernel(cfg.fiber_open_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse_kernel(cfg.fiber_close_k_ds))
    n, lab, stats, _c = cv2.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
    return fine_u8, dens, fine_sum, same_res, n, lab, stats


def _fiber_density_clumps(gray: np.ndarray, dark: np.ndarray, covered: np.ndarray, bg_ceiling: int | None=None, *, cfg, measure_thickness: bool = True, precomputed=None) -> list[HairClump]:
    """Fiber-density pathway -> HairClump list for the radiating FEATHER SPRAY the dark-core and
    line/bridge passes miss (sparse, non-collinear barbs). Density = a 31px box-count of the
    fine-dark mask ``(dark>=10)&(gray<120)``; a region thresholded at ``dens>_FIBER_DENS_TH`` and
    morph-cleaned is accepted only if it clears the area floor, has a feather's DARK FRACTION (>=
    ``_FIBER_DARK_FRAC_MIN`` of it is gray<``_FIBER_DARK_GRAY_MAX`` — genuinely-dark barbs, NOT bright
    gel-fold ridges) AND its mean density clears the gel ceiling (``_FIBER_MEAN_DENS_MIN``). ``dark``
    is REUSED from the line path (same σ15 blur). ``covered`` is the filled+dilated dark-core/line
    coverage mask; a region mostly (>=50%) inside it is a fragment of an already-found clump and is
    skipped, so this only ADDS the feather (no double count). Accepted regions are pluckable by the
    same area gate the dark-core path uses (method ``cv-fiber``).

    COST: the density box-mean + OPEN/CLOSE morphology + connected-components scale with pixel count
    and dominate the pass (~36ms full-frame). A feather is a LARGE-SCALE texture, so all of that runs
    at HALF resolution (``_FIBER_DS``, 4x fewer pixels); ``INTER_AREA`` makes each half-pixel the
    fine-fraction of its ds×ds block, so a half-res box-mean is the SAME "fraction of fine pixels in
    the window" the full-res boxFilter computed (window/CLOSE kernels scaled by ds). The area + mean-
    density guards run on the half-res cues; each surviving component is then upscaled (NEAREST) ON
    ITS OWN BBOX for the BRIGHTNESS guards (covered overlap + dark-barb fraction) and the outline /
    pick — so a no-candidate frame never touches a full-res array and a rejected candidate costs only
    its own bbox, yet a real candidate is still judged on its REAL full-res pixels and its clump is
    extracted exactly as before — same detection, a few px of bbox jitter from the ds grid."""
    h, w = gray.shape
    ds = cfg.fiber_ds
    k = cfg.fiber_dens_win_ds
    area_k = k * k
    if precomputed is not None:
        fine_u8, dens, fine_sum, same_res, n, lab, stats = precomputed
    else:
        fine_u8, dens, fine_sum, same_res, n, lab, stats = _prepare_fiber_mask(gray, dark, bg_ceiling, cfg)
    if n <= 1:
        return []
    valid_ids = [int(i) for i in (np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] * ds * ds >= cfg.fiber_min_area) + 1)]
    if not valid_ids:
        return []
    dark_is_u8 = dark.dtype == np.uint8
    fast_gate = _kernels.njit is not None and dark_is_u8 and dens is None and same_res
    gates = {}
    if fast_gate:
        gates = dict(zip(valid_ids, _component_gates(lab, stats, valid_ids, dark, covered, cfg=cfg,
                                                     fine=fine_u8, density=fine_sum, area=area_k)))
        valid_ids = [i for i in valid_ids if gates[i]]

    def process(i: int) -> HairClump | None:
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        comp = lab[y:y + hh, x:x + ww] == i
        if dens is not None:
            if float(dens[y:y + hh, x:x + ww][comp].mean()) < cfg.fiber_mean_dens_min:
                return None
        elif not fast_gate or gates[i] == 2:
            mean_d = float(fine_sum[y:y + hh, x:x + ww][comp].mean()) / area_k
            if abs(mean_d - cfg.fiber_mean_dens_min) <= 1e-5:
                pad = k // 2
                py0, px0 = max(0, y - pad), max(0, x - pad)
                py1, px1 = min(h, y + hh + pad), min(w, x + ww + pad)
                local_d = cv2.boxFilter(fine_u8[py0:py1, px0:px1].astype(np.float32), -1, (k, k))
                mean_d = float(local_d[y - py0:y - py0 + hh, x - px0:x - px0 + ww][comp].mean())
            if mean_d < cfg.fiber_mean_dens_min:
                return None
        if ds == 1:
            fx, fy, fww, fhh = x, y, ww, hh
            m = comp
            sub = comp.astype(np.uint8) * 255
        else:
            fx, fy, fww, fhh = (x * ds, y * ds, ww * ds, hh * ds)
            sub = cv2.resize(comp.astype(np.uint8) * 255, (fww, fhh), interpolation=cv2.INTER_NEAREST)
            m = sub > 0
            if not m.any():
                return None
        area = int(stats[i, cv2.CC_STAT_AREA]) if fast_gate else int(np.count_nonzero(m))
        if not fast_gate:
            cov_sub = covered[fy:fy + fhh, fx:fx + fww]
            if cov_sub.any() and np.count_nonzero(cov_sub & m) * 2 >= area:
                return None
            fsub = (fine_u8[fy:fy + fhh, fx:fx + fww] > 0) & m
            if not fsub.any():
                return None
            dvals = dark[fy:fy + fhh, fx:fx + fww][fsub]
            if dark_is_u8:
                if int(dvals.max()) < cfg.comp_p90_min or _percentile_u8(dvals, 90) < cfg.comp_p90_min:
                    return None
            elif float(np.percentile(dvals, 90)) < cfg.comp_p90_min:
                return None
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        if measure_thickness:
            coords = np.nonzero(m)
            thick_radius = float(np.median(dist[coords]))
            lpx, lpy, _thick, angle = _hair_pick_point(sub, dist, cfg=cfg, coords=coords)
        else:
            thick_radius = 0.0
            lpx, lpy, _thick, angle = _hair_pick_point(sub, dist, cfg=cfg)
        px, py = (float(lpx + fx), float(lpy + fy))
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = max(cnts, key=cv2.contourArea) if cnts else None
        polygon_arr = _contour_arr(poly, (fx, fy)) if poly is not None else None
        return HairClump(pick_point_xy=(px, py), bbox=_BBox(float(fx), float(fy), float(fx + fww), float(fy + fhh)),
                         polygon_xy=[], confidence=float(min(1.0, area / cfg.hair_area_norm)),
                         mask_area=area, pick_angle_deg=angle, pick_method='cv-fiber',
                         object_type=HAIR_TYPE, eligible_for_pick=True, reject_reason=None, thick_radius=thick_radius,
                         polygon_arr=polygon_arr)

    return [c for c in _parallel_map_chunks(process, valid_ids, workers=getattr(cfg, "worker_threads", 1)) if c is not None]

def _rebuild_merged_clumps(local: np.ndarray, members: list[HairClump], ox: int, oy: int, *, cfg) -> list[HairClump]:
    """Rebuild clumps from a fused LOCAL-crop mask of >=2 members (``ox,oy`` = crop origin in
    full-frame px). Emits ONE clump PER connected contour in the union — NOT just the largest:
    grouping (cheap, half-res) is deliberately a touch more eager than the local CLOSE bridge, so a
    bucket can contain members that don't actually fuse into one shape; keeping only the largest
    contour would silently DROP the others (a real bug — it lost a whole detected feather). Each
    contour recomputes its own outline/area; pick/angle/thickness are NOT recomputed here — the
    fused mask is filled-polygon ∪ CLOSE fill ∪ bridge corridors (GEOMETRY, not hair), so a
    thickest-pixel pick on it can land on morphological fill / mid-corridor. Picks are decided
    ONCE, at the end of the pipeline, by ``_refine_pick_points``; until then each contour just
    inherits its largest inside-member's seed pick/angle/thickness (a real-material point that
    keeps the downstream location probes and the low-evidence fallback sane). pick_method carries
    over from whether any member falling inside it was a dark-core (has_dark). Eligibility/
    object_type are left as defaults here — the FINAL length/area relabel sets them."""
    cnts, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[HairClump] = []
    for c in cnts:
        area = int(cv2.contourArea(c))
        if area < cfg.crumb_min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        mem = [m for m in members if cv2.pointPolygonTest(c, (float(m.pick_point_xy[0] - ox), float(m.pick_point_xy[1] - oy)), False) >= 0]
        if not mem:
            mem = members
        if mem:
            lead = max(mem, key=lambda m: m.mask_area)
            pick_xy, pick_angle, thick = (lead.pick_point_xy, lead.pick_angle_deg, lead.thick_radius)
            has_dark = any((m.pick_method == 'cv-dark' for m in mem))
        else:
            sub = np.zeros((h, w), np.uint8)
            cv2.drawContours(sub, [c - [x, y]], -1, 255, -1)
            dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
            thick = float(np.median(dist[sub > 0])) if np.any(sub) else 0.0
            lpx, lpy, _t, pick_angle = _hair_pick_point(sub, dist, cfg=cfg)
            pick_xy = (float(lpx + x + ox), float(lpy + y + oy))
            has_dark = False
        out.append(HairClump(pick_point_xy=pick_xy, bbox=_BBox(float(x + ox), float(y + oy), float(x + w + ox), float(y + h + oy)), polygon_xy=[], confidence=float(min(1.0, area / cfg.hair_area_norm)), mask_area=area, pick_angle_deg=pick_angle, pick_method='cv-dark' if has_dark else 'cv-line', object_type=HAIR_TYPE, eligible_for_pick=True, reject_reason=None, thick_radius=thick, polygon_arr=_contour_arr(c, (ox, oy))))
    return out

def _close_local_bounded(local: np.ndarray, gap: int, *, cfg) -> np.ndarray:
    """BIT-IDENTICAL replacement for ``cv2.morphologyEx(local, MORPH_CLOSE, ELLIPSE(gap|1))``.
    When a bucket's members are far apart the crop is huge but mostly EMPTY, so closing the whole
    sparse array wastes ~28ms. A closing = dilate(r) then erode(r) with r = (gap|1)//2, so its output
    is contained in the r-dilation of the foreground: any output pixel lies within ``r`` of some
    foreground pixel, and two foreground regions can only interact when they are within ~3r of each
    other. We therefore split the foreground into clusters (connected components grouped when their
    bboxes, padded by the SE size, overlap — a conservative >3r separation guarantee), run the SAME
    closing on each cluster's own tight crop (padded by 3r so morphology sees the identical
    neighbourhood, matching cv2's default border), and OR the per-cluster results back. Clusters that
    are actually within ``gap`` collapse into one group whose crop equals the old combined bbox, so
    the dense case is unchanged; only the sparse case is spared the empty area. Result is provably the
    same array as the full-crop closing."""
    se = gap | 1
    r = se // 2
    ker = _ellipse_kernel(se)
    hc, wc = local.shape
    if local.size <= cfg.merge_close_bound_min_px:
        return cv2.morphologyEx(local, cv2.MORPH_CLOSE, ker)
    ncomp, _lbl, cstats, _cent = cv2.connectedComponentsWithStatsWithAlgorithm(local, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
    if ncomp <= 1:
        return local
    tight = []
    pad = se
    padded = []
    for i in range(1, ncomp):
        x, y, bw, bh, _ar = cstats[i]
        tight.append((x, y, x + bw, y + bh))
        padded.append((x - pad, y - pad, x + bw + pad, y + bh + pad))
    parent = list(range(len(tight)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(len(padded)):
        ax1, ay1, ax2, ay2 = padded[i]
        for j in range(i + 1, len(padded)):
            bx1, by1, bx2, by2 = padded[j]
            if ax1 < bx2 and bx1 < ax2 and (ay1 < by2) and (by1 < ay2):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(tight)):
        groups.setdefault(find(i), []).append(i)
    out = np.zeros_like(local)
    for members in groups.values():
        gx1 = min((tight[i][0] for i in members))
        gy1 = min((tight[i][1] for i in members))
        gx2 = max((tight[i][2] for i in members))
        gy2 = max((tight[i][3] for i in members))
        ix1, iy1 = (max(0, gx1 - r), max(0, gy1 - r))
        ix2, iy2 = (min(wc, gx2 + r), min(hc, gy2 + r))
        cx1, cy1 = (max(0, ix1 - 2 * r), max(0, iy1 - 2 * r))
        cx2, cy2 = (min(wc, ix2 + 2 * r), min(hc, iy2 + 2 * r))
        sub_closed = cv2.morphologyEx(local[cy1:cy2, cx1:cx2], cv2.MORPH_CLOSE, ker)
        np.maximum(out[iy1:iy2, ix1:ix2], sub_closed[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1], out=out[iy1:iy2, ix1:ix2])
    return out

def _merge_nearby_clumps(clumps: list[HairClump], shape: tuple[int, int], gap: int=None, *, cfg) -> list[HairClump]:
    if gap is None:
        gap = cfg.merge_gap_px
    'Fuse clumps whose filled masks lie within ``gap`` px into one. GROUPING is cheap: fill every\n    polygon full-res (so thin wisps survive), downscale (INTER_AREA keeps any nonzero), DILATE by\n    gap/2 so within-gap masks touch, connected-components, and bucket each clump by which component\n    its body falls in. Single-member buckets pass through UNCHANGED; each multi-member bucket is\n    rebuilt on a LOCAL bbox crop (not full-frame — that was the cost) by _rebuild_merged_clump.'
    if gap <= 0:
        return clumps
    polyd = [(c, _poly_i32(c)) for c in clumps if _has_poly(c)]
    if len(polyd) < 2:
        return clumps
    h, w = shape
    s = cfg.merge_group_scale
    r = max(1, gap // (2 * s))
    buckets: dict[int, list[HairClump]] = {}
    if s == 1:
        # 先按多边形外接框距离粗筛，互相不靠近的连通域直接原样透传，仅在局部裁片上做膨胀和 CCL。
        pboxes = np.array([cv2.boundingRect(poly) for _c, poly in polyd], dtype=np.int32)
        pboxes[:, 2:] += pboxes[:, :2]
        reach = 2 * r + 2
        if _kernels.njit is not None:
            roots = _kernels.nearby_box_roots(pboxes, reach).tolist()
        else:
            uf = _UnionFind(len(polyd))
            for i in range(len(polyd) - 1):
                tail = pboxes[i + 1:]
                gap_xy = np.maximum(tail[:, :2] - pboxes[i, 2:], pboxes[i, :2] - tail[:, 2:])
                for j in np.flatnonzero(np.all(gap_xy <= reach, axis=1)):
                    uf.union(i, i + 1 + int(j))
            roots = [uf.find(i) for i in range(len(polyd))]
        uf_groups: dict[int, list[int]] = {}
        for i, root in enumerate(roots):
            uf_groups.setdefault(root, []).append(i)
        ordered_buckets: list[tuple[int, list[HairClump]]] = []
        pad_c = r + 2
        ker = _ellipse_kernel(2 * r + 1)
        def group_local(idxs):
            if len(idxs) == 1:
                i0 = idxs[0]
                return [(i0, [polyd[i0][0]])]
            gx1 = max(0, int(pboxes[idxs, 0].min()) - pad_c)
            gy1 = max(0, int(pboxes[idxs, 1].min()) - pad_c)
            gx2 = min(w, int(pboxes[idxs, 2].max()) + pad_c)
            gy2 = min(h, int(pboxes[idxs, 3].max()) + pad_c)
            local_s = np.zeros((gy2 - gy1, gx2 - gx1), np.uint8)
            for idx in idxs:
                cv2.fillPoly(local_s, [polyd[idx][1]], 1, offset=(-gx1, -gy1))
            grown = cv2.dilate(local_s, ker)
            _n, comp = cv2.connectedComponentsWithAlgorithm(grown, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
            l_h, l_w = comp.shape
            local_buckets: dict[int, tuple[int, list[HairClump]]] = {}
            for idx in idxs:
                c, poly = polyd[idx]
                cid = 0
                sx, sy = int(c.pick_point_xy[0]) - gx1, int(c.pick_point_xy[1]) - gy1
                if 0 <= sy < l_h and 0 <= sx < l_w and comp[sy, sx]:
                    cid = int(comp[sy, sx])
                else:
                    for p in poly:
                        px, py = int(p[0]) - gx1, int(p[1]) - gy1
                        if 0 <= py < l_h and 0 <= px < l_w and comp[py, px]:
                            cid = int(comp[py, px])
                            break
                key_b = cid if cid else -(idx + 1)
                entry = local_buckets.get(key_b)
                if entry is None:
                    local_buckets[key_b] = (idx, [c])
                else:
                    entry[1].append(c)
            return list(local_buckets.values())
        for entries in _parallel_map_chunks(group_local, list(uf_groups.values()), min_items=8,
                                            workers=getattr(cfg, "worker_threads", 1)):
            ordered_buckets.extend(entries)
        ordered_buckets.sort(key=lambda item: item[0])
        buckets = {idx: members for idx, members in ordered_buckets}
        out: list[HairClump] = []
    else:
        fill = np.zeros((h, w), np.uint8)
        for _c, poly in polyd:
            cv2.fillPoly(fill, [poly], 255)
        small = (cv2.resize(fill, (w // s, h // s), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        hs, ws = small.shape
        grown = cv2.dilate(small, _ellipse_kernel(2 * r + 1))
        _n, comp = cv2.connectedComponentsWithAlgorithm(grown, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
        out = [c for c in clumps if not _has_poly(c)]
        for i, (c, poly) in enumerate(polyd):
            cid = 0
            sx, sy = (int(c.pick_point_xy[0]) // s, int(c.pick_point_xy[1]) // s)
            for px, py in [(sx, sy), *((int(p[0]) // s, int(p[1]) // s) for p in poly)]:
                if 0 <= py < hs and 0 <= px < ws and comp[py, px]:
                    cid = int(comp[py, px])
                    break
            buckets.setdefault(cid if cid else -(i + 1), []).append(c)
    def close_bucket(members):
        if len(members) == 1:
            return members
        pad = gap + cfg.merge_pad_extra
        x1 = max(0, min((int(m.bbox.x1) for m in members)) - pad)
        y1 = max(0, min((int(m.bbox.y1) for m in members)) - pad)
        x2 = min(w, max((int(m.bbox.x2) for m in members)) + pad)
        y2 = min(h, max((int(m.bbox.y2) for m in members)) + pad)
        if _kernels.njit is not None and (x2 - x1) * (y2 - y1) > cfg.merge_close_bound_min_px:
            mboxes = np.array([(int(m.bbox.x1), int(m.bbox.y1), int(m.bbox.x2), int(m.bbox.y2))
                               for m in members], dtype=np.int32)
            roots = _kernels.nearby_box_roots(mboxes, 2 * (gap | 1)).tolist()
            clusters: dict[int, list[HairClump]] = {}
            for m, root in zip(members, roots):
                clusters.setdefault(root, []).append(m)
            if len(clusters) > 1:
                ker = _ellipse_kernel(gap | 1)
                rebuilt_all: list[HairClump] = []
                for c_members in clusters.values():
                    cx1 = max(0, min((int(m.bbox.x1) for m in c_members)) - pad)
                    cy1 = max(0, min((int(m.bbox.y1) for m in c_members)) - pad)
                    cx2 = min(w, max((int(m.bbox.x2) for m in c_members)) + pad)
                    cy2 = min(h, max((int(m.bbox.y2) for m in c_members)) + pad)
                    sub = np.zeros((cy2 - cy1, cx2 - cx1), np.uint8)
                    for m in c_members:
                        cv2.fillPoly(sub, [_poly_i32(m)], 255, offset=(-cx1, -cy1))
                    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, ker)
                    rebuilt = _rebuild_merged_clumps(sub, c_members, cx1, cy1, cfg=cfg)
                    rebuilt_all.extend(rebuilt or c_members)
                return rebuilt_all
        local = np.zeros((y2 - y1, x2 - x1), np.uint8)
        for m in members:
            cv2.fillPoly(local, [_poly_i32(m)], 255, offset=(-x1, -y1))
        local = _close_local_bounded(local, gap, cfg=cfg)
        rebuilt = _rebuild_merged_clumps(local, members, x1, y1, cfg=cfg)
        return rebuilt or members
    for closed in _parallel_map_chunks(close_bucket, list(buckets.values()), min_items=8,
                                       workers=getattr(cfg, "worker_threads", 1)):
        out.extend(closed)
    return out

def _densify_poly(poly: np.ndarray, step: float=None, max_pts: int=None, *, cfg) -> np.ndarray:
    if max_pts is None:
        max_pts = cfg.bridge_peri_max_pts
    "Resample a polygon's PERIMETER to ~``step``-px spacing (float Nx2), capped at ``max_pts``\n    evenly-spaced points. The stored polygons are CHAIN_APPROX_SIMPLE (sparse vertices), so a raw\n    nearest-vertex search between two clumps can miss the true closest boundary points by tens of px;\n    densifying makes the nearest-point hop accurate, and the cap keeps the pairwise search cheap."
    if step is None:
        step = cfg.densify_step
    pts = np.asarray(poly, np.float32)
    if len(pts) < 2:
        return pts.reshape(-1, 2)
    if _kernels.njit is not None:
        seg, subdivisions, any_sub = _kernels.densify_subdiv(pts, float(step))
        if any_sub:
            return _kernels.densify(pts, seg, subdivisions, max_pts)
        if len(pts) > max_pts:
            return pts[np.linspace(0, len(pts) - 1, max_pts).astype(int)]
        return pts
    closed = np.vstack([pts, pts[:1]])
    seg = closed[1:] - closed[:-1]
    out = [pts]
    for i in range(len(seg)):
        n = int(np.hypot(seg[i, 0], seg[i, 1]) // step)
        if n > 1:
            ts = np.linspace(0.0, 1.0, n, endpoint=False)[1:, None]
            out.append(closed[i] + ts * seg[i])
    dense = np.vstack(out)
    if len(dense) > max_pts:
        dense = dense[np.linspace(0, len(dense) - 1, max_pts).astype(int)]
    return dense

def _bbox_gap(a: _BBox, b: _BBox, *, cfg) -> float:
    """L-inf-ish rectangle gap between two bboxes (0 if they overlap). Cheap pair prefilter."""
    dx = max(0.0, a.x1 - b.x2, b.x1 - a.x2)
    dy = max(0.0, a.y1 - b.y2, b.y1 - a.y2)
    return float(max(dx, dy))

def _clump_axis_deg(c: HairClump, *, cfg) -> float | None:
    """The clump's trusted long-axis angle (deg) for the collinearity test, or None if the blob is
    too round for its axis to be meaningful (a stepping-stone stone — exempt from the test)."""
    if c.pick_angle_deg is None:
        return None
    w = max(1.0, c.bbox.x2 - c.bbox.x1)
    h = max(1.0, c.bbox.y2 - c.bbox.y1)
    if max(w, h) / min(w, h) < cfg.bridge_elongation_min:
        return None
    return float(c.pick_angle_deg)

def _angle_gap_deg(a: float, b: float, *, cfg) -> float:
    """Smallest unsigned difference between two undirected line angles (deg), in [0, 90]."""
    d = abs(a - b) % 180.0
    return d if d <= 90.0 else 180.0 - d

def _bridge_eval(p: np.ndarray, q: np.ndarray, g: np.ndarray, bg_cap: float, *, cfg) -> tuple[float, bool]:
    """Measure the straight segment p->q as a candidate hair trail. Returns ``(margin, over_cap)``:
    ``margin`` = how much DARKER the centre line is than its two flank lines (flank median - line
    median, gray; larger = more hair-like, brightness-invariant — an embedded segment at gray~85 still
    scores high as long as its flanks are brighter); ``over_cap`` = the line's max climbed above
    ``bg_cap`` (it rode across a bright gel highlight — disqualifying regardless of margin).

    The caller decides: a normal hop needs ``margin >= _BRIDGE_MARGIN`` and not ``over_cap``; a
    strongly-dark hop (``margin >= _BRIDGE_STRONG_MARGIN``) waives the collinearity guard; the FIX-B
    core-chain accepts a weak margin on a short tightly-collinear hop between two genuine dark cores —
    but ALL paths still reject ``over_cap`` (never run a corridor across a bright highlight)."""
    h, w = g.shape
    L = int(max(abs(p[0] - q[0]), abs(p[1] - q[1])))
    if L < 2:
        return (float(cfg.bridge_strong_margin), False)
    if _kernels.njit is not None and g.dtype == np.uint8:
        delta = q - p
        margin, over_cap, uncertain = _kernels.bridge_margin(
            g, float(p[0]), float(p[1]), float(delta[0]), float(delta[1]), L, float(bg_cap),
            tuple(map(float, cfg.bridge_flank_w)))
        if not uncertain:
            return margin, over_cap
    t = np.linspace(0.0, 1.0, L)
    xs = p[0] + t * (q[0] - p[0])
    ys = p[1] + t * (q[1] - p[1])
    d = np.array([q[1] - p[1], -(q[0] - p[0])], float)
    d /= np.linalg.norm(d) + 1e-06

    def samp(off: float) -> np.ndarray:
        X = np.clip(xs + off * d[0], 0, w - 1).astype(int)
        Y = np.clip(ys + off * d[1], 0, h - 1).astype(int)
        return g[Y, X]

    line = samp(0.0)
    over_cap = float(line.max()) > bg_cap
    if over_cap:
        return (0.0, True)
    flank = np.concatenate([samp(o) for W in cfg.bridge_flank_w for o in (W, -W)])
    med_fn = _median_u8 if g.dtype == np.uint8 else lambda a: float(np.median(a))
    margin = med_fn(flank) - med_fn(line)
    return (margin, False)

class _UnionFind:

    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i: int, j: int) -> None:
        self.p[self.find(i)] = self.find(j)

def _bridge_hops(gray, neighbors, geometry, node_count, bg_cap, cfg):
    if _kernels.njit is None or gray.dtype != np.uint8:
        for i, j in neighbors:
            ai, axis_i = geometry(i)
            aj, axis_j = geometry(j)
            d2 = ((ai[:, None, :] - aj[None, :, :]) ** 2).sum(-1)
            fi, fj = np.unravel_index(int(np.argmin(d2)), d2.shape)
            yield i, j, ai[fi], aj[fj], axis_i, axis_j, None
        return

    if not neighbors:
        return
    pairs = np.array(neighbors, np.int64)
    points = np.empty((node_count, cfg.bridge_peri_max_pts, 2), np.float64)
    sizes = np.zeros(node_count, np.int64)
    single_precision = np.zeros(node_count, bool)
    for i in np.unique(pairs):
        dense, _ = geometry(int(i))
        points[i, :len(dense)] = dense
        sizes[i] = len(dense)
        single_precision[i] = dense.dtype == np.float32
    first, second = np.empty(len(pairs), np.int64), np.empty(len(pairs), np.int64)
    margins, status = np.empty(len(pairs), np.float64), np.zeros(len(pairs), np.uint8)
    flanks = tuple(map(float, cfg.bridge_flank_w))
    workers = getattr(cfg, "worker_threads", 1)
    if workers > 1 and len(pairs) >= 64:
        step = max(1, (len(pairs) + workers - 1) // workers)

        def score(start):
            _kernels.bridge_pairs(gray, points, sizes, single_precision, pairs, first, second, margins, status,
                                  start, min(start + step, len(pairs)), float(cfg.bridge_max_hop),
                                  float(bg_cap), float(cfg.bridge_strong_margin), flanks)

        _parallel_map_chunks(score, list(range(0, len(pairs), step)), min_items=2, workers=workers)
    else:
        _kernels.bridge_pairs(gray, points, sizes, single_precision, pairs, first, second, margins, status,
                              0, len(pairs), float(cfg.bridge_max_hop),
                              float(bg_cap), float(cfg.bridge_strong_margin), flanks)
    for k in np.flatnonzero(status):
        i, j = neighbors[k]
        ai, axis_i = geometry(i)
        aj, axis_j = geometry(j)
        yield i, j, ai[first[k]], aj[second[k]], axis_i, axis_j, margins[k] if status[k] == 1 else None


def _bridge_link_clumps(clumps: list[HairClump], gray: np.ndarray, shape: tuple[int, int], *,
                        cfg, bg60: float | None = None) -> list[HairClump]:
    """Link dark cores that lie along one darker-than-flanking hair trail into single clumps.

    Nodes = clumps with a polygon and area >= ``_BRIDGE_NODE_MIN_AREA`` (small crumb cores INCLUDED
    as stepping stones). For every near pair, find the nearest boundary points and measure the hop with
    ``_bridge_eval`` (its darker-than-flanks margin + whether it crosses a bright highlight). A hop is
    accepted when it never crosses a highlight AND either: (FIX A) the centre line is DARKER than its
    flanks by ``_BRIDGE_MARGIN`` and agrees with any elongated endpoint's long axis within
    ``_BRIDGE_COLLINEAR_DEG`` — the collinearity guard WAIVED when the margin is strong
    (``_BRIDGE_STRONG_MARGIN``), since real hairs bend; or (FIX B core-chain) the contrast cue is blind
    (weak margin in a deeply-embedded gap) but BOTH endpoints are genuine dark cores (``cv-dark``), the
    hop is short (``_BRIDGE_CHAIN_HOP``) and tightly collinear (``_BRIDGE_CHAIN_COLLINEAR_DEG``).
    Union-find the accepted hops; each multi-node group is fused (member masks + the accepted corridor
    segments) and rebuilt into one clump. Non-grouped clumps pass through UNCHANGED, so with no accepted
    hop the output equals the input."""
    h, w = shape
    nodes = [c for c in clumps if _has_poly(c) and c.mask_area >= cfg.bridge_node_min_area]
    passthrough = [c for c in clumps if not (_has_poly(c) and c.mask_area >= cfg.bridge_node_min_area)]
    if len(nodes) < 2:
        return clumps
    bg_cap = (_percentile_u8(gray[::4, ::4], 60) if (bg60 is None and gray.dtype == np.uint8)
              else (float(np.percentile(gray[::4, ::4], 60)) if bg60 is None else bg60)) + cfg.bridge_line_max_over_bg
    @cache
    def geometry(i):
        node = nodes[i]
        return (_densify_poly(_poly_i32(node).astype(np.float32), cfg=cfg),
                _clump_axis_deg(node, cfg=cfg))

    uf = _UnionFind(len(nodes))
    edges: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    bboxes = np.array([(c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2) for c in nodes], dtype=np.float64)
    if _kernels.njit is not None:
        pairs = _kernels.nearby_bridge_pairs(bboxes, float(cfg.bridge_max_hop)).tolist()
    else:
        pairs = []
        for i in range(len(nodes) - 1):
            tail = bboxes[i + 1:]
            gap = np.maximum(tail[:, :2] - bboxes[i, 2:], bboxes[i, :2] - tail[:, 2:])
            neighbors = np.flatnonzero(np.all(gap <= cfg.bridge_max_hop, axis=1)) + i + 1
            pairs.extend((i, int(j)) for j in neighbors)
    for i, j, p, q, axis_i, axis_j, margin in _bridge_hops(gray, pairs, geometry, len(nodes), bg_cap, cfg):
        if float(np.hypot(*p - q)) > cfg.bridge_max_hop:
            continue
        hop_deg = float(np.degrees(np.arctan2(q[1] - p[1], q[0] - p[0])))
        ends = [a for a in (axis_i, axis_j) if a is not None]
        collinear_gap = min((_angle_gap_deg(hop_deg, a, cfg=cfg) for a in ends)) if ends else None
        if margin is None:
            margin, over_cap = _bridge_eval(p, q, gray, bg_cap, cfg=cfg)
            if over_cap:
                continue
        strong = margin >= cfg.bridge_strong_margin
        if collinear_gap is not None and collinear_gap > cfg.bridge_collinear_deg and (not strong):
            continue
        link = margin >= cfg.bridge_margin
        if not link:
            both_dark = nodes[i].pick_method == 'cv-dark' and nodes[int(j)].pick_method == 'cv-dark'
            tight = collinear_gap is not None and collinear_gap <= cfg.bridge_chain_collinear_deg
            short = float(np.hypot(*p - q)) <= cfg.bridge_chain_hop
            link = both_dark and tight and short
        if not link:
            continue
        uf.union(i, int(j))
        edges.append((i, int(j), p, q))
    if not edges:
        return clumps
    groups: dict[int, list[int]] = {}
    for idx in range(len(nodes)):
        groups.setdefault(uf.find(idx), []).append(idx)
    out: list[HairClump] = list(passthrough)
    for members_idx in groups.values():
        if len(members_idx) == 1:
            out.append(nodes[members_idx[0]])
            continue
        members = [nodes[k] for k in members_idx]
        pad = cfg.bridge_corridor_th + cfg.bridge_pad_extra
        x1 = max(0, min((int(m.bbox.x1) for m in members)) - pad)
        y1 = max(0, min((int(m.bbox.y1) for m in members)) - pad)
        x2 = min(w, max((int(m.bbox.x2) for m in members)) + pad)
        y2 = min(h, max((int(m.bbox.y2) for m in members)) + pad)
        local = np.zeros((y2 - y1, x2 - x1), np.uint8)
        for m in members:
            cv2.fillPoly(local, [_poly_i32(m) - [x1, y1]], 255)
        mset = set(members_idx)
        for i, j, p, q in edges:
            if i in mset and j in mset:
                cv2.line(local, (int(p[0] - x1), int(p[1] - y1)), (int(q[0] - x1), int(q[1] - y1)), 255, cfg.bridge_corridor_th)
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, _ellipse_kernel(cfg.link_close_k))
        rebuilt = _rebuild_merged_clumps(local, members, x1, y1, cfg=cfg)
        out.extend(rebuilt if rebuilt else members)
    return out

def _best_line_numpy(Pa, cfg, search_radius, anchors):
    best_cnt, best_pair = (0, None)
    for ii in anchors:
        anchor = Pa[ii]
        dx, dy = np.abs(Pa.T - anchor[:, None])
        neighbors = np.flatnonzero((dx[ii + 1:] <= cfg.line_seed_max) &
                                   (dy[ii + 1:] <= cfg.line_seed_max)) + ii + 1
        if not len(neighbors):
            continue
        Pa_loc = Pa[(dx <= search_radius) & (dy <= search_radius)]
        if len(Pa_loc) <= best_cnt:
            continue
        rel_loc = Pa_loc - anchor
        # 批量计算带宽与投影计数，限制每批临时矩阵的大小。
        # 每段保留原来的 hypot 与矩阵-向量乘法，平局保留最早的端点。
        for start in range(0, len(neighbors), 64):
            ends = neighbors[start:start + 64]
            segments = Pa[ends] - anchor
            lengths = np.array([np.hypot(x, y) for x, y in segments])
            valid = (lengths >= 1.0) & (lengths <= cfg.line_seed_max)
            if not valid.any():
                continue
            ends, segments, lengths = ends[valid], segments[valid], lengths[valid]
            directions = segments / lengths[:, None]
            proj = np.stack([rel_loc @ direction for direction in directions])
            perp = np.abs(rel_loc[:, 0] * -directions[:, 1:] + rel_loc[:, 1] * directions[:, :1])
            counts = np.count_nonzero((perp <= cfg.line_band) & (proj >= -1.0) &
                                      (proj <= lengths[:, None] + 1.0), axis=1)
            winner = int(np.argmax(counts))
            if counts[winner] > best_cnt:
                best_cnt, best_pair = (int(counts[winner]), (ii, int(ends[winner])))
    return best_cnt, best_pair


def _best_line(Pa, cfg, search_radius):
    if _kernels.njit is None:
        return _best_line_numpy(Pa, cfg, search_radius, range(len(Pa)))
    n = len(Pa)
    counts = np.zeros(n, np.int64)
    ends = np.zeros(n, np.int64)
    uncertain = np.zeros(n, np.int64)
    order = np.argsort(Pa[:, 0], kind='mergesort')
    pts_s = np.ascontiguousarray(Pa[order])
    workers = min(8, getattr(cfg, "worker_threads", 1), n)
    if workers > 1 and n >= 128:
        step = (n + workers - 1) // workers

        def score(start):
            _kernels.linefit_scores_sorted(Pa, order, pts_s, start, min(n, start + step),
                                           float(cfg.line_seed_max), float(cfg.line_band),
                                           float(search_radius), counts, ends, uncertain)

        _parallel_map_chunks(score, list(range(0, n, step)), min_items=2, workers=workers)
    else:
        _kernels.linefit_scores_sorted(Pa, order, pts_s, 0, n, float(cfg.line_seed_max), float(cfg.line_band),
                                       float(search_radius), counts, ends, uncertain)
    best_i = int(counts.argmax())
    best = int(counts[best_i])
    contenders = np.flatnonzero((uncertain > best) |
                                ((uncertain == best) & (best > 0) & (np.arange(n) <= best_i)))
    if len(contenders):
        exact, pair = _best_line_numpy(Pa, cfg, search_radius, contenders)
        if exact > best or (exact == best and pair is not None and pair < (best_i, ends[best_i])):
            return exact, pair
    return (best, (best_i, int(ends[best_i]))) if best else (0, None)


def _bridge_crosses_cap(p, q, gray, bg_cap, *, cfg):
    if _kernels.njit is None or gray.dtype != np.uint8:
        return _bridge_eval(p, q, gray, bg_cap, cfg=cfg)[1]
    dx, dy = map(float, q - p)
    return _kernels.bridge_over_cap(gray, float(p[0]), float(p[1]), dx, dy,
                                    int(max(abs(dx), abs(dy))), float(bg_cap))


def _polygon_overlaps_mask(polygon, mask, x0, y0):
    """只光栅化走廊和多边形外接框相交的像素，保留走廊原边界。"""
    x, y, w, h = cv2.boundingRect(polygon)
    left, top = max(x, x0), max(y, y0)
    right, bottom = min(x + w, x0 + mask.shape[1]), min(y + h, y0 + mask.shape[0])
    if left >= right or top >= bottom:
        return False
    local = np.zeros((bottom - top, right - left), np.uint8)
    cv2.fillPoly(local, [polygon], 255, offset=(-left, -top))
    corridor = mask[top - y0:bottom - y0, left - x0:right - x0]
    return cv2.countNonZero(cv2.bitwise_and(local, corridor)) > 0


def _linefit_link_clumps(clumps: list[HairClump], gray: np.ndarray, shape: tuple[int, int], dark_max: int=None, *,
                         cfg, bg60: float | None = None, dark_mask=None, dark_ccl=None) -> list[HairClump]:
    if dark_max is None:
        dark_max = cfg.hair_dark_max
    "Fuse a dense collinear STRING of tiny dark cores (each below the bridge node floor) into one\n    hair clump. Candidate points = centroids of every ``gray < _HAIR_DARK_MAX`` connected component\n    with area >= ``_LINE_CC_MIN_AREA``. RANSAC-fit lines; accept one only with >= ``_LINE_N_MIN``\n    inliers that SPREAD over >= ``_LINE_MIN_SPAN`` with no gap > ``_LINE_MAX_GAP`` and no bright-\n    highlight crossing between consecutive cores. Each accepted line's core pixels + a thin corridor\n    (extended ``_LINE_EXT_PX`` past the ends, clipped at highlights) + any existing clump the corridor\n    overlaps are unioned and rebuilt into one clump. No accepted line -> input returned UNCHANGED."
    h, w = shape
    if dark_ccl is not None:
        ncc, labels, stats, cents = dark_ccl
    else:
        dark = (gray < dark_max).astype(np.uint8) if dark_mask is None else dark_mask
        ncc, labels, stats, cents = cv2.connectedComponentsWithStatsWithAlgorithm(dark, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
    labs = np.flatnonzero(stats[1:ncc, cv2.CC_STAT_AREA] >= cfg.line_cc_min_area) + 1
    if len(labs) < cfg.line_n_min:
        return clumps
    P = cents[labs]
    bg_cap = (_percentile_u8(gray[::4, ::4], 60) if (bg60 is None and gray.dtype == np.uint8)
              else (float(np.percentile(gray[::4, ::4], 60)) if bg60 is None else bg60)) + cfg.bridge_line_max_over_bg
    used = np.zeros(len(labs), bool)
    accepted: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    search_radius = cfg.line_seed_max + 1.0 + cfg.line_band + 1e-6
    for _line in range(cfg.line_max_lines):
        avail = np.where(~used)[0]
        if len(avail) < cfg.line_n_min:
            break
        Pa = P[avail]
        best_cnt, best_pair = _best_line(Pa, cfg, search_radius)
        if best_cnt < cfg.line_n_min or best_pair is None:
            break
        ii, jj = best_pair
        seg = Pa[jj] - Pa[ii]
        L = float(np.hypot(seg[0], seg[1]))
        d = seg / L
        rel_full = Pa - Pa[ii]
        proj_full = rel_full @ d
        perp_full = np.abs(rel_full[:, 0] * -d[1] + rel_full[:, 1] * d[0])
        best_mask = (perp_full <= cfg.line_band) & (proj_full >= -1.0) & (proj_full <= L + 1.0)
        inl = avail[best_mask]
        cen = P[inl].mean(0)
        _u, _s, vt = np.linalg.svd(P[inl] - cen, full_matrices=False)
        d = vt[0]
        rel = P[avail] - cen
        proj_in = (P[inl] - cen) @ d
        lo0, hi0 = (float(proj_in.min()), float(proj_in.max()))
        m2 = (np.abs(rel[:, 0] * -d[1] + rel[:, 1] * d[0]) <= cfg.line_band) & (rel @ d >= lo0 - 1.0) & (rel @ d <= hi0 + 1.0)
        inl = avail[m2]
        used[inl] = True
        if len(inl) < cfg.line_n_min:
            continue
        proj = (P[inl] - cen) @ d
        order = np.argsort(proj)
        inl, proj = (inl[order], proj[order])
        if float(proj[-1] - proj[0]) < cfg.line_min_span:
            continue
        if float(np.diff(proj).max()) > cfg.line_max_gap:
            continue
        if any((_bridge_crosses_cap(P[inl[k]], P[inl[k + 1]], gray, bg_cap, cfg=cfg) for k in range(len(inl) - 1))):
            continue
        accepted.append((inl, cen, d, float(proj[0]), float(proj[-1])))
    if not accepted:
        return clumps
    out = list(clumps)
    included = np.zeros(ncc, dtype=np.uint8)
    for inl, cen, d, lo, hi in accepted:
        e_lo, e_hi = (cen + lo * d, cen + hi * d)
        x_lo = e_lo if _bridge_crosses_cap(e_lo, cen + (lo - cfg.line_ext_px) * d, gray, bg_cap, cfg=cfg) else cen + (lo - cfg.line_ext_px) * d
        x_hi = e_hi if _bridge_crosses_cap(e_hi, cen + (hi + cfg.line_ext_px) * d, gray, bg_cap, cfg=cfg) else cen + (hi + cfg.line_ext_px) * d
        path = np.vstack([x_lo, P[inl], x_hi])
        pad = cfg.bridge_corridor_th + cfg.linefit_pad_extra
        lx1 = max(0, int(path[:, 0].min()) - pad)
        ly1 = max(0, int(path[:, 1].min()) - pad)
        lx2 = min(w, int(path[:, 0].max()) + pad)
        ly2 = min(h, int(path[:, 1].max()) + pad)
        if lx2 <= lx1 or ly2 <= ly1:
            continue
        chosen = labs[inl]
        included[chosen] = 255
        linemask = included[labels[ly1:ly2, lx1:lx2]]
        included[chosen] = 0
        for k in range(len(path) - 1):
            cv2.line(linemask, (int(path[k, 0] - lx1), int(path[k, 1] - ly1)), (int(path[k + 1, 0] - lx1), int(path[k + 1, 1] - ly1)), 255, cfg.bridge_corridor_th)
        members, rest = ([], [])
        for c in out:
            b = c.bbox
            if not _has_poly(c) or b.x2 < lx1 or b.x1 > lx2 or (b.y2 < ly1) or (b.y1 > ly2):
                rest.append(c)
                continue
            polygon = _poly_i32(c)
            (members if _polygon_overlaps_mask(polygon, linemask, lx1, ly1) else rest).append(c)
        fx1 = max(0, min([lx1] + [int(m.bbox.x1) for m in members]) - pad)
        fy1 = max(0, min([ly1] + [int(m.bbox.y1) for m in members]) - pad)
        fx2 = min(w, max([lx2] + [int(m.bbox.x2) for m in members]) + pad)
        fy2 = min(h, max([ly2] + [int(m.bbox.y2) for m in members]) + pad)
        local = np.zeros((fy2 - fy1, fx2 - fx1), np.uint8)
        local[ly1 - fy1:ly2 - fy1, lx1 - fx1:lx2 - fx1] = linemask
        for m in members:
            cv2.fillPoly(local, [_poly_i32(m)], 255, offset=(-fx1, -fy1))
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, _ellipse_kernel(cfg.link_close_k))
        rebuilt = _rebuild_merged_clumps(local, members, fx1, fy1, cfg=cfg)
        rebuilt = [replace(rc, pick_method='cv-dark') for rc in rebuilt]
        out = rest + (rebuilt if rebuilt else members)
    return out

def _suppress_contained(clumps: list[HairClump], overlap: float=None, *, cfg) -> list[HairClump]:
    if overlap is None:
        overlap = cfg.contain_overlap
    "Drop any clump with >= ``overlap`` of its bbox AREA inside a strictly-LARGER clump's bbox\n    (containment-NMS). Such a box is redundant: picking goes biggest-first, so a box (mostly) wrapped\n    inside a bigger one is never this round's target; if it's a genuinely separate object it reappears\n    once the big one is picked and the next recognize frame is taken — so this DEFERS, never\n    permanently loses. Strict area inequality means equal-area clumps don't mutually suppress."
    n = len(clumps)
    if n < 2:
        return clumps
    if _kernels.njit is not None:
        boxes = np.asarray([(c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2) for c in clumps], dtype=np.float64)
        areas = np.asarray([c.mask_area for c in clumps], dtype=np.int64)
        return [c for c, keep in zip(clumps, _kernels.contained_boxes(boxes, areas, float(overlap))) if keep]
    x1 = np.array([c.bbox.x1 for c in clumps], dtype=np.float64)
    y1 = np.array([c.bbox.y1 for c in clumps], dtype=np.float64)
    x2 = np.array([c.bbox.x2 for c in clumps], dtype=np.float64)
    y2 = np.array([c.bbox.y2 for c in clumps], dtype=np.float64)
    areas = np.array([c.mask_area for c in clumps], dtype=np.float64)
    barea = np.maximum(1.0, (x2 - x1) * (y2 - y1))
    keep: list[HairClump] = []
    for i in range(n):
        larger = areas > areas[i]
        if larger.any():
            ix = np.maximum(0.0, np.minimum(x2[i], x2[larger]) - np.maximum(x1[i], x1[larger]))
            iy = np.maximum(0.0, np.minimum(y2[i], y2[larger]) - np.maximum(y1[i], y1[larger]))
            if np.any(ix * iy >= overlap * barea[i]):
                continue
        keep.append(clumps[i])
    return keep

def _skeleton_geodesic_px(poly_arr, *, cfg) -> float:
    """CURVE (arc) length px of a clump: the longest end-to-end (geodesic) path along the
    skeleton of the clump's FILLED polygon, computed on its bbox-crop (like ``_line_hairs``,
    so cost scales with the clump, not the frame). Diagonal skeleton steps are weighted sqrt(2)
    so the path length matches true pixel distance.

    Why the LONGEST-GEODESIC and not the total-skeleton-pixel-SUM: a curved hair's skeleton is a
    single strand whose sum ≈ its arc, but a BRANCHY / bushy blob's skeleton sprouts side twigs, and
    summing every twig OVER-counts — a compact tuft could sum past 200px and false-pick. The
    endpoint-to-endpoint path ignores side branches (it only walks the two farthest tips), so a real
    curved hair reads its arc while a bushy blob reads only its longest span (short) -> no false pick.
    """
    arr = poly_arr if isinstance(poly_arr, np.ndarray) else np.asarray(poly_arr, np.int32)
    x, y, w, h = cv2.boundingRect(arr)
    if w <= 0 or h <= 0:
        return 0.0
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [arr], 255, offset=(-x, -y))
    skel = skeletonize(m > 0)
    pixels = np.flatnonzero(skel)
    if _kernels.njit is not None:
        return _kernels.skeleton_length(skel, pixels)
    n = len(pixels)
    if n <= 1:
        return float(n)

    columns = pixels % w
    sources, targets, weights = [], [], []
    diagonal = 2.0 ** 0.5
    # 构建每条无向边一次，扁平坐标的左右越界不与相邻行相连。
    for dy, dx, weight in ((0, 1, 1.0), (1, -1, diagonal), (1, 0, 1.0), (1, 1, diagonal)):
        neighbors = pixels + dy * w + dx
        indices = np.searchsorted(pixels, neighbors)
        matches = ((columns + dx >= 0) & (columns + dx < w) &
                   (pixels[np.minimum(indices, n - 1)] == neighbors))
        sources.append(np.flatnonzero(matches))
        targets.append(indices[matches])
        weights.append(np.full(np.count_nonzero(matches), weight))

    source, target, weight = map(np.concatenate, (sources, targets, weights))
    graph = csr_matrix((np.tile(weight, 2), (np.r_[source, target], np.r_[target, source])),
                       shape=(n, n))
    distances = dijkstra(graph, indices=0)
    distances[np.isinf(distances)] = -1
    # 行主序的第一个最远点与原先 (距离, 节点序号) 堆的平局顺序相同。
    farthest = int(np.argmax(distances))
    distances = dijkstra(graph, indices=farthest)
    distances[np.isinf(distances)] = -1
    return float(distances.max())


def _clump_length_px(clump: HairClump, *, cfg) -> float:
    """The clump's 'length' px for the >=2mm pick standard = its true CURVE (arc) length, taken as
    ``max(straight chord, skeleton geodesic)``. The minAreaRect chord (old metric) is the straight
    end-to-end EXTENT: for a CURVED hair it under-reads the real length, so a hair whose arc is >=2mm
    but bends gets a sub-_PICK_MIN_LEN_PX chord and is wrongly skipped. The skeleton geodesic recovers the arc; the
    ``max`` keeps a STRAIGHT hair at its chord unchanged (its medial axis retracts a bit at the ends,
    so arc<=chord there) and guarantees length only ever GROWS (arc>=chord) — so no hair that picked on
    chord can drop. Falls back to the bbox diagonal for a degenerate (<3 pt) polygon.

    COST GATE: final eligibility is ``length >= _PICK_MIN_LEN_PX AND mask_area >= _PICK_MIN_AREA_PX``
    with ``length = max(chord, geodesic)``. Since arc>=chord only ever GROWS length, the geodesic can
    flip a clump skip->pick ONLY when it ALREADY passes area (``mask_area >= _PICK_MIN_AREA_PX``) but
    is still short on chord (``chord < _PICK_MIN_LEN_PX``) — only then does recovering the arc matter.
    A clump that already meets the chord length, or that fails area (never pluckable however long), gets
    its chord returned directly (skipping skeletonize — the costly part on big/long/bulky clumps).
    Eligibility is bit-identical; only the L=..mm label on such a box may read chord."""
    if _has_poly(clump) and _poly_len(clump) >= 3:
        arr = _poly_i32(clump)
        _c, (w, h), _a = cv2.minAreaRect(arr.astype(np.float32))
        chord = float(max(w, h))
        if cfg.um_per_px != cfg.reference_um_per_px and chord >= 0.7 * cfg.min_length_mm * 1000.0 / cfg.um_per_px:
            return max(chord, _skeleton_geodesic_px(arr, cfg=cfg))
        if chord >= round(cfg.min_length_mm * 1000.0 / cfg.um_per_px) or clump.mask_area < round(cfg.min_area_mm2 * (1000.0 / cfg.um_per_px) ** 2):
            return chord
        return max(chord, _skeleton_geodesic_px(arr, cfg=cfg))
    b = clump.bbox
    return float(((b.x2 - b.x1) ** 2 + (b.y2 - b.y1) ** 2) ** 0.5)

def _trace_ridge(gray: np.ndarray, start: np.ndarray, direction: np.ndarray, bg_cap: float, *, cfg) -> list[tuple[float, float]]:
    """Walk from ``start`` along ``direction``, following a darker-than-both-flanks ridge that sits
    between two bright gel flanks. Returns the accepted ridge points (full-frame float x,y). Stops when
    the ridge fades (``_TRACE_MAX_MISS`` weak steps), bends past ``_TRACE_BEND_MAX``, or hits the step
    cap. Selective by construction: gel texture with no continuing bright-flanked ridge is not followed."""
    if _kernels.njit is not None and gray.dtype == np.uint8:
        points, uncertain = _kernels.trace_ridge(
            gray, float(start[0]), float(start[1]), float(direction[0]), float(direction[1]),
            float(bg_cap), int(cfg.trace_half_win), tuple(map(float, cfg.trace_flank)),
            float(cfg.trace_step), float(cfg.trace_margin), float(cfg.trace_flank_min),
            float(cfg.trace_ridge_max), float(cfg.trace_bend_max), float(cfg.trace_adapt),
            int(cfg.trace_max_miss), int(cfg.trace_max_steps))
        if not uncertain:
            return [tuple(point) for point in points.tolist()]
    h, w = gray.shape
    pos_x, pos_y = float(start[0]), float(start[1])
    d0, d1 = float(direction[0]), float(direction[1])
    norm0 = math.hypot(d0, d1) + 1e-09
    dx, dy = d0 / norm0, d1 / norm0
    pts: list[tuple[float, float]] = []
    misses = 0
    hw = int(cfg.trace_half_win)
    ts = [float(t) for t in range(-hw, hw + 1)]
    flank = [float(s) for s in cfg.trace_flank]
    n_flank = len(flank)
    fs_pos = flank
    fs_neg = [-s for s in flank]
    w_lim, h_lim = w - 1, h - 1
    fast_flank = (n_flank == 2)
    trace_step = float(cfg.trace_step)
    trace_margin = float(cfg.trace_margin)
    trace_flank_min = float(cfg.trace_flank_min)
    trace_ridge_max = float(cfg.trace_ridge_max)
    trace_bend_max = float(cfg.trace_bend_max)
    trace_adapt = float(cfg.trace_adapt)
    trace_max_miss = int(cfg.trace_max_miss)

    for _ in range(cfg.trace_max_steps):
        center_x = pos_x + trace_step * dx
        center_y = pos_y + trace_step * dy
        perp_x, perp_y = -dy, dx
        best_v = 10**9
        best_t = ts[0]
        for t in ts:
            ix = round(center_x + t * perp_x)
            iy = round(center_y + t * perp_y)
            if ix < 0:
                ix = 0
            elif ix > w_lim:
                ix = w_lim
            if iy < 0:
                iy = 0
            elif iy > h_lim:
                iy = h_lim
            v = int(gray[iy, ix])
            if v < best_v:
                best_v = v
                best_t = t
        ridge_x = center_x + best_t * perp_x
        ridge_y = center_y + best_t * perp_y

        def _sample_list(offs):
            out_v = []
            for s in offs:
                ix = round(ridge_x + s * perp_x)
                iy = round(ridge_y + s * perp_y)
                if ix < 0:
                    ix = 0
                elif ix > w_lim:
                    ix = w_lim
                if iy < 0:
                    iy = 0
                elif iy > h_lim:
                    iy = h_lim
                out_v.append(int(gray[iy, ix]))
            return out_v

        if fast_flank:
            vl = _sample_list(fs_pos)
            vr = _sample_list(fs_neg)
            fl = (vl[0] + vl[1]) * 0.5
            fr = (vr[0] + vr[1]) * 0.5
        else:
            vl = sorted(_sample_list(fs_pos))
            vr = sorted(_sample_list(fs_neg))
            mid = n_flank // 2
            fl = float(vl[mid]) if n_flank & 1 else (vl[mid - 1] + vl[mid]) * 0.5
            fr = float(vr[mid]) if n_flank & 1 else (vr[mid - 1] + vr[mid]) * 0.5
        fmin = fl if fl < fr else fr
        margin = fmin - best_v
        dx_step = ridge_x - pos_x
        dy_step = ridge_y - pos_y
        nn = math.hypot(dx_step, dy_step)
        if nn <= 1e-06:
            bend = 999.0
        else:
            dot = (dx_step * dx + dy_step * dy) / nn
            if dot > 1.0:
                dot = 1.0
            elif dot < -1.0:
                dot = -1.0
            bend = math.degrees(math.acos(dot))
        ok = (margin >= trace_margin and fmin >= trace_flank_min and
              best_v <= trace_ridge_max and best_v < bg_cap and bend <= trace_bend_max)
        if ok:
            pts.append((float(ridge_x), float(ridge_y)))
            nx = (1.0 - trace_adapt) * dx + trace_adapt * (dx_step / nn)
            ny = (1.0 - trace_adapt) * dy + trace_adapt * (dy_step / nn)
            norm = math.hypot(nx, ny) + 1e-09
            dx, dy = nx / norm, ny / norm
            pos_x, pos_y = ridge_x, ridge_y
            misses = 0
        else:
            misses += 1
            pos_x, pos_y = center_x, center_y
            if misses > trace_max_miss:
                break
    return pts

def _trace_context_indices(bounds: list[_BBox], roi: _BBox, *, cfg) -> list[int]:
    """保留可能追踪进入 ROI 的团，以及可能在最终包含去重时压掉这些团的外部团。"""
    if cfg.contain_overlap <= 0:
        return list(range(len(bounds)))
    step = math.hypot(cfg.trace_step, cfg.trace_half_win)
    pad = cfg.trace_max_steps * step + cfg.trace_crop_pad + cfg.trace_corridor_th + 2
    if not bounds:
        return []
    if _kernels.njit is not None:
        boxes = np.asarray([(b.x1, b.y1, b.x2, b.y2) for b in bounds], dtype=np.float64)
        query = tuple(map(float, (roi.x1, roi.y1, roi.x2, roi.y2)))
        return np.flatnonzero(_kernels.trace_context(boxes, query, pad)).tolist()
    expanded = [box.padded(pad) for box in bounds]
    local = [box for box in expanded if box.intersects(roi)]
    return [i for i, box in enumerate(expanded) if any(box.intersects(target) for target in local)]


def _growth_crop(component_box, members, sx, sy, w, h, pad):
    dx, dy, dcw, dch = component_box
    x0 = max(0, int(dx / sx) - pad)
    y0 = max(0, int(dy / sy) - pad)
    x1 = min(w, int(np.ceil((dx + dcw) / sx)) + pad)
    y1 = min(h, int(np.ceil((dy + dch) / sy)) + pad)
    for member in members:
        x, y, width, height = cv2.boundingRect(_poly_i32(member))
        x0 = min(x0, max(0, x - pad))
        y0 = min(y0, max(0, y - pad))
        x1 = max(x1, min(w, x + width - 1 + pad))
        y1 = max(y1, min(h, y + height - 1 + pad))
    return x0, y0, x1, y1


def _prepare_seed_grow(gray_full: np.ndarray, shape: tuple[int, int], dark_max: int, *, cfg, background=None):
    """预计算种子生长的宽松暗掩膜、连通域与深暗核标记，非 uint8 时回退至 NumPy 掩膜与 bincount。"""
    h, w = shape
    s = cfg.seed_grow_scale
    hs, ws = (max(1, int(round(h * s))), max(1, int(round(w * s))))
    gray_s = gray_full if (s == 1 and hs == h and ws == w) else cv2.resize(
        gray_full, (ws, hs), interpolation=cv2.INTER_AREA)
    bg60 = (_percentile_u8(gray_s[::2, ::2], 60) if gray_s.dtype == np.uint8
            else float(np.percentile(gray_s[::2, ::2], 60)))
    clip_at = min(255, round(bg60))
    if background is not None and s == 1 and cfg.line_blur_scale >= 1 and clip_at == background[0]:
        local_dark_s = background[1]
    else:
        clipped_s = np.minimum(gray_s, np.uint8(clip_at))
        local_dark_s = cv2.subtract(cv2.GaussianBlur(clipped_s, (0, 0), cfg.line_blur_sigma * s), gray_s)
    loose_max = bg60 - cfg.seed_grow_bg_margin
    if _kernels.njit is not None and gray_s.dtype == local_dark_s.dtype == np.uint8:
        # 对整数像素，x < t 与 x < ceil(t) 等价。
        limit = max(0, min(256, math.ceil(loose_max)))
        loose = _kernels.threshold_pair(gray_s, local_dark_s, limit, cfg.seed_grow_local, True)
    else:
        loose = ((gray_s < loose_max) | (local_dark_s >= cfg.seed_grow_local)).astype(np.uint8)
    if cfg.seed_grow_close > 0:
        k = max(1, int(round(cfg.seed_grow_close * s)))
        loose = cv2.morphologyEx(loose, cv2.MORPH_CLOSE, _ellipse_kernel(2 * k + 1))
    n, lab, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(loose, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
    if n <= 1:
        return n, lab, stats, None, ws, hs
    if _kernels.njit is not None and gray_s.dtype == np.uint8:
        keep = _kernels.label_markers(lab, gray_s, int(dark_max), n)
    else:
        keep = (np.bincount(lab[gray_s < dark_max], minlength=n) > 0).astype(np.uint8)
        keep[0] = 0
    return n, lab, stats, keep, ws, hs


def _seed_grow_clumps(clumps: list[HairClump], gray_full: np.ndarray, shape: tuple[int, int], dark_max: int=None, *,
                      cfg, roi: _BBox | None = None, background=None, measure_thickness: bool = True, precomputed=None) -> list[HairClump]:
    if dark_max is None:
        dark_max = cfg.hair_dark_max
    'Extend confident dark-core clumps to their seed-connected loose-dark reconstruction (feather\n    barbs attached to the core), without flooding gel. See the block comment above for the method.\n\n    marker = gray_full < _HAIR_DARK_MAX ; mask = (gray_full < _SEED_GROW_LOOSE) | (local-dark >= _SEED_\n    GROW_LOCAL). reconstructed = the loose-mask components that contain >=1 marker (seed) pixel. Each\n    cv-dark/cv-line clump is mapped to the reconstructed component covering it; same-component seeds fuse\n    into ONE rebuilt clump (grown polygon/bbox/area/length; pick kept from the largest seed member). Other\n    clumps and any component that fails the growth floor pass through unchanged. Nothing is dropped.'
    if not cfg.seed_grow_enable:
        return clumps
    h, w = shape

    def _seedable(c: HairClump) -> bool:
        return c.pick_method in ('cv-dark', 'cv-line') and _has_poly(c)
    seeds = [c for c in clumps if _seedable(c)]
    if not seeds:
        return clumps
    if precomputed is not None:
        n, lab, stats, keep, ws, hs = precomputed
    else:
        n, lab, stats, keep, ws, hs = _prepare_seed_grow(gray_full, shape, dark_max, cfg=cfg, background=background)
    if n <= 1 or keep is None:
        return clumps
    sx, sy = (ws / w, hs / h)
    same_res = (cfg.seed_grow_scale == 1 and ws == w and hs == h)
    buckets: dict[int, list[HairClump]] = {}
    passthrough: list[HairClump] = [c for c in clumps if not _seedable(c)]
    for c in seeds:
        lbl = 0
        px, py = (int(round(c.pick_point_xy[0])), int(round(c.pick_point_xy[1])))
        pts_iter = c.polygon_arr.tolist() if c.polygon_arr is not None else c.polygon_xy
        for qx, qy in chain(((px, py),), pts_iter):
            if 0 <= qy < h and 0 <= qx < w:
                dqx = min(ws - 1, int(qx * sx))
                dqy = min(hs - 1, int(qy * sy))
                L = int(lab[dqy, dqx])
                if L > 0 and keep[L]:
                    lbl = L
                    break
        if lbl == 0:
            passthrough.append(c)
        else:
            buckets.setdefault(lbl, []).append(c)
    pad = cfg.seed_grow_pad
    crops = {lbl: _growth_crop(tuple(map(int, stats[lbl, :4])), members, sx, sy, w, h, pad)
             for lbl, members in buckets.items()}
    if roi is not None:
        # 整图标记保留连通性。只给与 ROI 或去重有关的生长团重建掩膜。
        bounds = [c.bbox for c in passthrough]
        for lbl, members in buckets.items():
            x0, y0, x1, y1 = crops[lbl]
            bounds.append(_BBox(min(x0, *(c.bbox.x1 for c in members)),
                                min(y0, *(c.bbox.y1 for c in members)),
                                max(x1, *(c.bbox.x2 for c in members)),
                                max(y1, *(c.bbox.y2 for c in members))))
        keep_indices = set(_trace_context_indices(bounds, roi, cfg=cfg))
        buckets = {lbl: members for i, (lbl, members) in enumerate(buckets.items(), len(passthrough))
                   if i in keep_indices}
        passthrough = [c for i, c in enumerate(passthrough) if i in keep_indices]
    out: list[HairClump] = list(passthrough)

    def grow_bucket(item: tuple[int, list[HairClump]]) -> list[HairClump]:
        lbl, members = item
        fx0, fy0, fx1, fy1 = crops[lbl]
        if fx1 <= fx0 or fy1 <= fy0:
            return members
        if same_res:
            comp = (lab[fy0:fy1, fx0:fx1] == lbl).astype(np.uint8) * 255
        else:
            src_xs = np.minimum((np.arange(fx0, fx1) * sx).astype(np.intp), ws - 1)
            src_ys = np.minimum((np.arange(fy0, fy1) * sy).astype(np.intp), hs - 1)
            comp = (lab[np.ix_(src_ys, src_xs)] == lbl).astype(np.uint8) * 255
        for m in members:
            cv2.fillPoly(comp, [_poly_i32(m)], 255, offset=(-fx0, -fy0))
        if cfg.seed_grow_close > 0:
            k = max(1, cfg.seed_grow_close)
            comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, _ellipse_kernel(2 * k + 1))
        own_area = max((int(m.mask_area) for m in members))
        x, y, cw, ch = cv2.boundingRect(comp)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = max(cnts, key=cv2.contourArea) if cnts else None
        new_area = int(cv2.contourArea(big)) if big is not None else 0
        if big is None or new_area < own_area * cfg.seed_grow_min_growth or new_area > cfg.seed_grow_max_area:
            return members
        lead = max(members, key=lambda m: m.mask_area)
        thick = lead.thick_radius
        if measure_thickness:
            sub = np.zeros((ch, cw), np.uint8)
            cv2.drawContours(sub, [big - [x, y]], -1, 255, -1)
            dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
            thick = float(np.median(dist[sub > 0])) if np.any(sub) else lead.thick_radius
        new_arr = _contour_arr(big, (fx0, fy0))
        return [replace(lead, polygon_xy=[], polygon_arr=new_arr,
                        bbox=_BBox(float(x + fx0), float(y + fy0), float(x + fx0 + cw), float(y + fy0 + ch)),
                        confidence=float(min(1.0, new_area / cfg.hair_area_norm)),
                        mask_area=new_area, thick_radius=thick, pick_method='cv-dark')]

    for item in buckets.items():
        out.extend(grow_bucket(item))
    return out

def _axis_trace_extend(clumps: list[HairClump], gray: np.ndarray, shape: tuple[int, int], *,
                       cfg, bg60: float | None = None, measured_length=None) -> list[HairClump]:
    """Grow each would-be-SKIPPED fragment along its own axis by tracing the faint continuation
    (see the block comment). Already-pluckable clumps (>=2mm AND bulky) and non-CV / tiny clumps are
    returned UNCHANGED, so no existing target is touched. A traced fragment's polygon/bbox/area/length
    are rebuilt from its mask + the traced corridor; its pick point/angle are kept (still on the real
    core). Nothing is dropped."""
    h, w = shape
    bg_cap = (_percentile_u8(gray[::4, ::4], 60) if (bg60 is None and gray.dtype == np.uint8)
              else (float(np.percentile(gray[::4, ::4], 60)) if bg60 is None else bg60)) + cfg.bridge_line_max_over_bg
    min_len_px = round(cfg.min_length_mm * 1000.0 / cfg.um_per_px)
    min_area_px = round(cfg.min_area_mm2 * (1000.0 / cfg.um_per_px) ** 2)

    if measured_length is None:
        def measured_length(clump):
            return _clump_length_px(clump, cfg=cfg)

    def trace_one(c: HairClump) -> HairClump:
        seedable = (c.pick_method in ('cv-dark', 'cv-line') and c.pick_angle_deg is not None
                    and c.mask_area >= cfg.trace_seed_min_area and _poly_len(c) >= 3)
        if not seedable:
            return c
        clump_len = measured_length(c) if c.mask_area >= min_area_px else None
        if clump_len is not None and clump_len >= min_len_px:
            return c
        arr = _poly_i32(c)
        poly = arr.astype(float)
        cen = poly - poly.mean(axis=0)
        _u, _s, vt = np.linalg.svd(cen, full_matrices=False)
        axis = vt[0]
        proj = cen @ axis
        lo = poly[int(proj.argmin())]
        hi = poly[int(proj.argmax())]
        pts_hi = _trace_ridge(gray, hi, axis, bg_cap, cfg=cfg)
        pts_lo = _trace_ridge(gray, lo, -axis, bg_cap, cfg=cfg)
        if not pts_hi and not pts_lo:
            return c
        allpts = np.vstack([poly, np.asarray(pts_hi + pts_lo, float)])
        x1 = max(0, int(allpts[:, 0].min()) - cfg.trace_crop_pad)
        y1 = max(0, int(allpts[:, 1].min()) - cfg.trace_crop_pad)
        x2 = min(w, int(allpts[:, 0].max()) + cfg.trace_crop_pad)
        y2 = min(h, int(allpts[:, 1].max()) + cfg.trace_crop_pad)
        local = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.fillPoly(local, [arr], 255, offset=(-x1, -y1))
        for seed, chain in ((hi, pts_hi), (lo, pts_lo)):
            path = [seed] + chain
            for a, b in zip(path[:-1], path[1:]):
                cv2.line(local, (int(round(a[0])) - x1, int(round(a[1])) - y1),
                         (int(round(b[0])) - x1, int(round(b[1])) - y1), 255, cfg.trace_corridor_th)
        cnts, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return c
        big = max(cnts, key=cv2.contourArea)
        new_arr = _contour_arr(big, (x1, y1))
        _c, (rw, rh), _a = cv2.minAreaRect(new_arr.astype(np.float32))
        new_len = float(max(rw, rh))
        orig_len = clump_len if clump_len is not None else measured_length(c)
        if new_len <= orig_len:
            return c
        return replace(c, polygon_xy=[], polygon_arr=new_arr,
                       bbox=_BBox(float(x1), float(y1), float(x2), float(y2)),
                       mask_area=int(cv2.contourArea(big)), length_px=new_len)

    workers = getattr(cfg, "worker_threads", 1)
    if workers > 1 and len(clumps) >= 4:
        return _parallel_map_chunks(trace_one, clumps, min_items=4, workers=workers)
    return [trace_one(clump) for clump in clumps]

def _refine_pick_points(clumps: list[HairClump], gray_full: np.ndarray, line_dark_full: np.ndarray, *, cfg) -> list[HairClump]:
    """Move each final clump's pick point to the DENSEST real-hair-evidence pixel inside its
    final polygon (see the block comment above). Evidence = detection's own cues: absolute dark
    (``gray < _HAIR_DARK_MAX``) OR locally-dark fine fiber (``line_dark >= _FIBER_FINE_DARK`` and
    ``gray < _FIBER_FINE_GRAY_MAX``). Score = σ10 Gaussian density of the DARKNESS-GRADED
    evidence (each pixel weighted by how dark it is, 1.0 at gray<=55 → 0 at gray=120) × √(depth
    inside the clump polygon) — densest darkest material wins, but dense-hugging-the-outline
    loses to nearly-as-dense-in-the-body (a boundary pick is fragile: half the tool lands on
    gel). The
    argmax runs over evidence pixels sitting an ADAPTIVE MARGIN inside the evidence boundary;
    thin hairs shrink the margin (~1.5px = centerline) so they never empty out, and if the inner
    band still starves, the full evidence set is used. The pick angle is refit by PCA over the
    evidence pixels (same subsample rule as
    ``_hair_pick_point``). A clump with too little evidence keeps its existing pick unchanged;
    geometry/eligibility are untouched (the final length/area relabel keys on those alone).

    ⚠️ 上面那段描述的是 ``_PICK_SCORE_MODE == "legacy"`` 那条路。2026-08-19 起默认走
    ``"thick_central"``: **粗^1 x 中心^2**, 完整依据(49 个人工取点真值)见 该常量上方的 ★★。
    两条路都只动 pick_point_xy / pick_angle_deg, 不碰几何量与可挑性。"""
    if not cfg.pick_refine_enable:
        return clumps
    h, w = gray_full.shape[:2]
    pad = int(3 * cfg.pick_dens_sigma)
    use_dens = cfg.dens_pow > 0
    inv_span = 1.0 / float(cfg.fiber_fine_gray_max - cfg.hair_dark_max) if use_dens else 0.0

    def refine_one(c: HairClump) -> HairClump:
        if _poly_len(c) < 3:
            return c
        x1 = max(0, int(c.bbox.x1) - pad)
        y1 = max(0, int(c.bbox.y1) - pad)
        x2 = min(w, int(c.bbox.x2) + pad)
        y2 = min(h, int(c.bbox.y2) + pad)
        if x2 <= x1 or y2 <= y1:
            return c
        poly = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.fillPoly(poly, [_poly_i32(c)], 255, offset=(-x1, -y1))
        g = gray_full[y1:y2, x1:x2]
        ld = line_dark_full[y1:y2, x1:x2]
        ev = ((g < cfg.hair_dark_max) | (ld >= cfg.fiber_fine_dark) & (g < cfg.fiber_fine_gray_max)) & (poly > 0)
        if int(np.count_nonzero(ev)) < cfg.pick_evidence_min:
            return c
        dens = None
        if use_dens:
            wdark = np.where(ev, np.clip((cfg.fiber_fine_gray_max - g.astype(np.float32)) * inv_span, 0.0, 1.0), 0.0).astype(np.float32)
            dens = cv2.GaussianBlur(wdark, (0, 0), cfg.pick_dens_sigma)
        thick = cv2.distanceTransform(ev.astype(np.uint8), cv2.DIST_L2, 5)
        dmax = float(thick.max())
        ys_e, xs_e = np.nonzero(ev)
        cxe, cye = (float(xs_e.mean()), float(ys_e.mean()))
        rad_e = np.sqrt((xs_e.astype(np.float64) - cxe) ** 2 + (ys_e.astype(np.float64) - cye) ** 2).astype(np.float32)
        rmax = max(1.0, float(rad_e.max()))
        central_e = np.clip(np.float32(1.0) - rad_e / np.float32(rmax), np.float32(0.0), np.float32(1.0))
        tn_e = thick[ys_e, xs_e] / np.float32(max(1e-06, dmax))
        score_e = (np.power(tn_e, cfg.thick_pow) * np.power(central_e, cfg.central_pow)).astype(np.float32)
        if use_dens:
            dn_e = dens[ys_e, xs_e] / np.float32(max(1e-06, float(dens.max())))
            score_e = (score_e * np.power(dn_e, cfg.dens_pow)).astype(np.float32)
        best_idx = int(np.argmax(score_e))
        py, px = int(ys_e[best_idx]), int(xs_e[best_idx])
        pts = np.column_stack([xs_e, ys_e]).astype(np.float32)
        angle = c.pick_angle_deg
        if len(pts) >= 3:
            cen = pts - pts.mean(axis=0)
            svd_in = cen[::-(-len(cen) // cfg.geom_subsample_target)] if len(cen) > cfg.geom_subsample_over else cen
            _u, _s, vt = np.linalg.svd(svd_in, full_matrices=False)
            angle = float(np.degrees(np.arctan2(vt[0][1], vt[0][0])))
        return replace(c, pick_point_xy=(float(px + x1), float(py + y1)), pick_angle_deg=angle)

    return _parallel_map_chunks(refine_one, clumps, min_items=8, workers=getattr(cfg, "worker_threads", 1))
