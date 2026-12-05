"""通过 ArUco 定位打印靶，拟合圆环并以十字交叉检查。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from nest_clear.vision.geometry import pixel_to_module


@dataclass
class Target:
    index: int
    ring_uv: tuple
    cross_uv: tuple
    cross_error_mm: float
    ellipse: tuple
    marker: list

    @property
    def label(self):
        return f'T{self.index:02d}'


def detect(image, *, sheet="v2"):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    dictionary_id = cv2.aruco.DICT_4X4_100 if sheet == "v3" else cv2.aruco.DICT_4X4_50
    valid_ids = {
        "v3": range(1, 73),
        "v4": range(44),
        "v5": range(44),
        "v6": range(44),
    }.get(sheet, range(32))
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
    # 12-04：图像偏暗时默认自适应阈值窗口（≤23px）偶尔漏检约 150px 的大码（现场 T16 居中却未识别）；
    # 用大窗口再检一遍，只补第一遍没检到的 id，第一遍结果不变。
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax, params.adaptiveThreshWinSizeStep = 23, 83, 10
    corners2, ids2, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    if ids2 is not None:
        have = set() if ids is None else set(int(i) for i in ids.ravel())
        extra = [(c, int(i)) for c, i in zip(corners2, ids2.ravel()) if int(i) not in have]
        if extra:
            corners = list(corners if ids is not None else []) + [c for c, _ in extra]
            ids = np.array(([] if ids is None else [int(i) for i in ids.ravel()]) + [i for _, i in extra]).reshape(-1, 1)
    if ids is None:
        return []
    result = []
    for raw, marker_id in zip(corners, ids.ravel()):
        if marker_id not in valid_ids:
            continue
        c = raw.reshape(4, 2).astype(float)
        right = ((c[1] - c[0]) + (c[2] - c[3])) / 8
        down = ((c[3] - c[0]) + (c[2] - c[1])) / 8
        scale = (np.linalg.norm(right) + np.linalg.norm(down)) / 2
        if scale < 2:
            continue
        center = c.mean(axis=0) - 7 * right + 7 * down
        # 将局部靶面变换到每毫米 20 像素、十字水平垂直的坐标系。
        extent, ppmm = 6., 20
        side = int(2 * extent * ppmm + 1)
        basis = np.column_stack((right, down)) / ppmm
        origin = center - basis @ np.array([extent * ppmm, extent * ppmm])
        affine = np.column_stack((basis, origin)).astype(np.float32)
        patch = cv2.warpAffine(gray, affine, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
        edges = cv2.Canny(patch, 40, 120)
        yy, xx = np.indices(edges.shape)
        rad = np.hypot(xx - extent * ppmm, yy - extent * ppmm)
        mask = (edges > 0) & (rad > 1.48 * ppmm) & (rad < 2.22 * ppmm)
        # 排除十字与圆环的四个交点。
        mask &= (np.abs(xx - extent * ppmm) > .27 * ppmm) & (np.abs(yy - extent * ppmm) > .27 * ppmm)
        pts = np.column_stack((xx[mask], yy[mask])).astype(np.float32)
        if len(pts) < 30:
            continue
        ellipse = cv2.fitEllipse(pts.reshape(-1, 1, 2))
        (ex, ey), (a, b), angle = ellipse
        if not (3.0 * ppmm < a < 4.7 * ppmm and 3.0 * ppmm < b < 4.7 * ppmm):
            continue
        dark = 255 - patch.astype(float)
        def center_line(horizontal):
            # 十字臂位于圆环之外，取两侧积分以抑制印刷噪声。
            along = np.abs((xx if horizontal else yy) - extent * ppmm)
            across = (yy if horizontal else xx) - extent * ppmm
            values = []
            for delta in range(-int(.6 * ppmm), int(.6 * ppmm) + 1):
                values.append(dark[(along > 2.5 * ppmm) & (along < 4.8 * ppmm) & (across == delta)].mean())
            peak = int(np.argmax(values))
            indices = np.arange(max(0, peak-2), min(len(values), peak+3))
            weights = np.maximum(np.asarray(values)[indices] - np.median(values), 0)
            return (float(np.average(indices, weights=weights)) if weights.sum() else float(peak)) - int(.6 * ppmm)
        cx = extent * ppmm + center_line(False)
        cy = extent * ppmm + center_line(True)
        ring = origin + basis @ np.array([ex, ey])
        cross = origin + basis @ np.array([cx, cy])
        error = math.hypot(ex - cx, ey - cy) / ppmm
        result.append(Target(int(marker_id), tuple(map(float, ring)), tuple(map(float, cross)), float(error),
                             ((float(ex), float(ey)), (float(a), float(b)), float(angle)), c.tolist()))
    return result


def module_points(targets, pose, calibration):
    return {t.index: pixel_to_module(*t.ring_uv, pose, calibration) for t in targets}


def cross_rejection_reason(target, refined_uv, quality, *, gross_tol_mm, fit_tol_mm):
    """按挑取精度标定的判据检查精化结果。"""
    if refined_uv is None or not quality or not quality.get('ok'):
        return '十字识别质量差：请清洁或更换靶纸'
    ring_cross_mm = quality.get('ring_cross_mm')
    if ring_cross_mm is None:
        ring_cross_mm = target.cross_error_mm
    if ring_cross_mm > gross_tol_mm:
        return '目标识别质量差'
    rms_mm = quality.get('rms_mm')
    gap_mm = quality.get('gap_mm')
    if rms_mm is None or rms_mm > fit_tol_mm or (gap_mm is not None and gap_mm > fit_tol_mm):
        return '十字识别质量差：请清洁或更换靶纸'
    return None


def refine_cross_center(gray, target):
    """在原图上沿十字四段臂（圆环外侧约 2.4–4.6 mm）拟合直线并求交点。

    返回 ``(uv, quality)``；若有效点数不足或两臂近平行，``uv`` 为 ``None``。
    """
    img = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    dark = 255.0 - cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    h, w = dark.shape
    c = np.asarray(target.marker, dtype=float).reshape(4, 2)
    right = ((c[1] - c[0]) + (c[2] - c[3])) / 8.0
    down = ((c[3] - c[0]) + (c[2] - c[1])) / 8.0
    scale_x = float(np.linalg.norm(right))
    scale_y = float(np.linalg.norm(down))
    px_per_mm = 0.5 * (scale_x + scale_y)
    fail_quality = {
        'ok': False,
        'rms_h_mm': None,
        'rms_v_mm': None,
        'rms_mm': None,
        'gap_h_mm': None,
        'gap_v_mm': None,
        'gap_mm': None,
        'n_h': 0,
        'n_v': 0,
        'n_segments': {'left': 0, 'right': 0, 'up': 0, 'down': 0},
        'px_per_mm': px_per_mm,
        'ring_cross_mm': None,
    }
    if scale_x < 2.0 or scale_y < 2.0:
        return None, fail_quality

    ux = right / scale_x
    uy = down / scale_y
    anchor = np.asarray(target.cross_uv, dtype=float)

    def _fit_arm(along_dir, along_scale, perp_scale):
        perp_dir = np.array([-along_dir[1], along_dir[0]], dtype=float)
        lo = max(1, int(round(2.4 * along_scale)))
        hi = max(lo + 1, int(round(4.6 * along_scale)))
        half = max(6, int(round(0.40 * perp_scale)))
        bg_half = max(half + 10, int(round(1.1 * perp_scale)))
        t_bg = np.arange(-bg_half, bg_half + 1, dtype=float)
        core_sl = slice(bg_half - half, bg_half + half + 1)
        t_core = t_bg[core_sl]

        seg_pts = []
        for s_vals in (np.arange(-hi, -lo + 1, dtype=float), np.arange(lo, hi + 1, dtype=float)):
            u_grid = anchor[0] + s_vals[:, None] * along_dir[0] + t_bg[None, :] * perp_dir[0]
            v_grid = anchor[1] + s_vals[:, None] * along_dir[1] + t_bg[None, :] * perp_dir[1]
            in_bounds = (u_grid >= 0) & (u_grid <= w - 1) & (v_grid >= 0) & (v_grid <= h - 1)
            core_ok = in_bounds[:, core_sl].all(axis=1)
            if not np.any(core_ok):
                seg_pts.append(np.empty((0, 2), dtype=float))
                continue
            s_ok = s_vals[core_ok]
            prof = cv2.remap(
                dark,
                u_grid[core_ok].astype(np.float32),
                v_grid[core_ok].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            bg = np.nanmedian(np.where(in_bounds[core_ok], prof, np.nan), axis=1)
            core = prof[:, core_sl] - bg[:, None]
            peak_val = core.max(axis=1)
            good = np.isfinite(peak_val) & (peak_val >= 10.0)
            if not np.any(good):
                seg_pts.append(np.empty((0, 2), dtype=float))
                continue
            s_ok = s_ok[good]
            core = core[good]
            weights = np.maximum(core - 0.15 * core.max(axis=1, keepdims=True), 0.0)
            wsum = weights.sum(axis=1)
            valid = wsum > 0
            if not np.any(valid):
                seg_pts.append(np.empty((0, 2), dtype=float))
                continue
            t_cent = (weights[valid] @ t_core) / wsum[valid]
            seg_pts.append(np.column_stack((s_ok[valid], t_cent)))

        pts_all = np.vstack([p for p in seg_pts if len(p) > 0]) if any(len(p) > 0 for p in seg_pts) else np.empty((0, 2), dtype=float)
        if len(pts_all) < 10:
            return None
        k, b = np.polyfit(pts_all[:, 0], pts_all[:, 1], 1)
        resid = (pts_all[:, 1] - (k * pts_all[:, 0] + b)) / math.hypot(1.0, k)
        rms_mm = float(np.sqrt(np.mean(resid ** 2)) / perp_scale)

        min_seg_pts = max(10, int(round(0.8 * along_scale)))
        seg_lines = []
        # 两段共用整臂斜率，只比较截距：避免单段（约 2.2mm）斜率外推到中心时把噪声放大数倍
        for p in seg_pts:
            if len(p) >= min_seg_pts:
                bs = float(np.mean(p[:, 1] - k * p[:, 0]))
                seg_lines.append((float(k), bs))
            else:
                seg_lines.append(None)

        return {
            'along': along_dir,
            'perp': perp_dir,
            'perp_scale': perp_scale,
            'k': float(k),
            'b': float(b),
            'rms_mm': rms_mm,
            'n_neg': int(len(seg_pts[0])),
            'n_pos': int(len(seg_pts[1])),
            'n': int(len(pts_all)),
            'seg_lines': seg_lines,
        }

    arm_h = _fit_arm(ux, scale_x, scale_y)
    arm_v = _fit_arm(uy, scale_y, scale_x)
    if arm_h is None or arm_v is None:
        fail_quality['n_h'] = arm_h['n'] if arm_h else 0
        fail_quality['n_v'] = arm_v['n'] if arm_v else 0
        return None, fail_quality

    p0 = anchor + arm_h['b'] * arm_h['perp']
    dh = arm_h['along'] + arm_h['k'] * arm_h['perp']
    q0 = anchor + arm_v['b'] * arm_v['perp']
    dv = arm_v['along'] + arm_v['k'] * arm_v['perp']
    mat = np.column_stack((dh, -dv))
    if abs(float(np.linalg.det(mat))) < 1e-6:
        return None, fail_quality
    sol = np.linalg.solve(mat, q0 - p0)
    uv_arr = p0 + sol[0] * dh
    uv = (float(uv_arr[0]), float(uv_arr[1]))

    def _seg_gap_mm(arm):
        l0, l1 = arm['seg_lines']
        if l0 is None or l1 is None:
            return None
        s_int = float(np.dot(uv_arr - anchor, arm['along']))
        t0 = l0[0] * s_int + l0[1]
        t1 = l1[0] * s_int + l1[1]
        return float(abs(t0 - t1) / (math.hypot(1.0, arm['k']) * arm['perp_scale']))

    gap_h_mm = _seg_gap_mm(arm_h)
    gap_v_mm = _seg_gap_mm(arm_v)
    gaps = [g for g in (gap_h_mm, gap_v_mm) if g is not None]
    gap_mm = max(gaps) if gaps else None
    rms_mm = max(arm_h['rms_mm'], arm_v['rms_mm'])
    ring_cross_mm = float(math.hypot(uv[0] - target.ring_uv[0], uv[1] - target.ring_uv[1]) / px_per_mm)
    quality = {
        'ok': True,
        'rms_h_mm': arm_h['rms_mm'],
        'rms_v_mm': arm_v['rms_mm'],
        'rms_mm': rms_mm,
        'gap_h_mm': gap_h_mm,
        'gap_v_mm': gap_v_mm,
        'gap_mm': gap_mm,
        'n_h': arm_h['n'],
        'n_v': arm_v['n'],
        'n_segments': {
            'left': arm_h['n_neg'],
            'right': arm_h['n_pos'],
            'up': arm_v['n_neg'],
            'down': arm_v['n_pos'],
        },
        'px_per_mm': px_per_mm,
        'ring_cross_mm': ring_cross_mm,
    }
    return uv, quality
