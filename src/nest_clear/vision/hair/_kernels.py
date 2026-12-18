"""Numeric kernels shared by the hair and foreign-object detectors."""

from functools import cache
import heapq
import math
import os
from pathlib import Path

import numpy as np


def _cache_location(config):
    if os.environ.get("NUMBA_CACHE_DIR"):
        return
    source = Path(__file__).parent
    local = source / "__pycache__"
    if os.access(local if local.exists() else source, os.W_OK):
        return
    fallback = Path.home() / ".cache" / "nest-clear-numba"
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(fallback)
    config.CACHE_DIR = str(fallback)


try:
    from numba import config as numba_config, njit
except ImportError:
    njit = None
else:
    _cache_location(numba_config)


def kernel(function):
    return function if njit is None else njit(cache=True, nogil=True)(function)


@kernel
def _bsearch_lo(xs, val):
    """在有序数组 xs 中二分查找首个 >= val 的下标，等价于 np.searchsorted(xs, val, side='left')。"""
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) >> 1
        if xs[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@kernel
def _bsearch_hi(xs, val):
    """在有序数组 xs 中二分查找首个 > val 的下标，等价于 np.searchsorted(xs, val, side='right')。"""
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) >> 1
        if xs[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@kernel
def linefit_scores(points, start, stop, seed_max, band, radius, counts, ends, uncertain):
    """Score a contiguous range of anchors, retaining the first endpoint on ties."""
    relative = np.empty_like(points)
    endpoints = np.empty(len(points), np.int64)
    lower_bound = 0
    for i in range(start, stop):
        ax, ay = points[i]
        size = 0
        endpoint_count = 0
        for k in range(len(points)):
            x, y = points[k, 0] - ax, points[k, 1] - ay
            if abs(x) <= radius and abs(y) <= radius:
                relative[size, 0] = x
                relative[size, 1] = y
                size += 1
            if k > i and abs(x) <= seed_max and abs(y) <= seed_max:
                endpoints[endpoint_count] = k
                endpoint_count += 1
        # 该区间内更早的锚点在已知最高分处已占平局优势，无需再试。
        if size <= lower_bound:
            continue
        best, end, upper = 0, -1, 0
        for index in range(endpoint_count):
            j = endpoints[index]
            x, y = points[j, 0] - ax, points[j, 1] - ay
            length = math.hypot(x, y)
            # Preserve NumPy/BLAS decisions if a different rounding could cross a gate.
            tol = 1e-12 * max(1.0, length, radius)
            if length == 0 or length < 1.0 - tol or length > seed_max + tol:
                continue
            dx, dy = x / length, y / length
            count, borderline = 0, 0
            for k in range(size):
                rx, ry = relative[k]
                perp = abs(rx * -dy + ry * dx)
                if perp > band + tol:
                    continue
                proj = rx * dx + ry * dy
                limit = length + 1.0
                if proj < -1.0 - tol or proj > limit + tol:
                    continue
                if perp >= band - tol or proj <= -1.0 + tol or proj >= limit - tol:
                    borderline += 1
                else:
                    count += 1
            if borderline or abs(length - 1.0) <= tol or abs(length - seed_max) <= tol:
                upper = max(upper, count + borderline)
            elif count > best:
                best, end = count, j
        counts[i], ends[i], uncertain[i] = best, end, upper
        lower_bound = max(lower_bound, best)


@kernel
def linefit_scores_sorted(points, order, pts_s, start, stop, seed_max, band, radius, counts, ends, uncertain):
    """按 x 排序后用二分查找窗口对锚点打分，等价替代 _best_line_numpy 中的邻域与端点矩阵打分。

    对长度与带宽处于浮点容差边界的候选记录 uncertain；无 numba 时及存在 uncertain 竞争者时，
    由 core._best_line 回退至 _best_line_numpy 复核。
    """
    n = len(points)
    xs = pts_s[:, 0]
    rel_x = np.empty(n, np.float64)
    rel_y = np.empty(n, np.float64)
    endpoints = np.empty(n, np.int64)
    lower_bound = 0
    for i in range(start, stop):
        ax, ay = points[i]
        lo_r = _bsearch_lo(xs, ax - radius)
        hi_r = _bsearch_hi(xs, ax + radius)
        size = 0
        for idx in range(lo_r, hi_r):
            x, y = pts_s[idx, 0] - ax, pts_s[idx, 1] - ay
            if abs(x) <= radius and abs(y) <= radius:
                rel_x[size] = x
                rel_y[size] = y
                size += 1
        if size <= lower_bound:
            continue
        lo_s = _bsearch_lo(xs, ax - seed_max)
        hi_s = _bsearch_hi(xs, ax + seed_max)
        endpoint_count = 0
        for idx in range(lo_s, hi_s):
            k = order[idx]
            if k > i:
                x, y = pts_s[idx, 0] - ax, pts_s[idx, 1] - ay
                if abs(x) <= seed_max and abs(y) <= seed_max:
                    endpoints[endpoint_count] = k
                    endpoint_count += 1
        endpoints[:endpoint_count].sort()
        best, end, upper = 0, -1, 0
        rx_view = rel_x[:size]
        for index in range(endpoint_count):
            j = endpoints[index]
            x, y = points[j, 0] - ax, points[j, 1] - ay
            length = math.hypot(x, y)
            tol = 1e-12 * max(1.0, length, radius)
            if length == 0 or length < 1.0 - tol or length > seed_max + tol:
                continue
            dx, dy = x / length, y / length
            margin_x = abs(dy) * (band + tol) + abs(dx) * (1.0 + tol) + 1e-9
            k0 = _bsearch_lo(rx_view, min(0.0, x) - margin_x)
            k1 = _bsearch_hi(rx_view, max(0.0, x) + margin_x)
            count, borderline = 0, 0
            limit = length + 1.0
            for k in range(k0, k1):
                rx, ry = rel_x[k], rel_y[k]
                perp = abs(rx * -dy + ry * dx)
                if perp > band + tol:
                    continue
                proj = rx * dx + ry * dy
                if proj < -1.0 - tol or proj > limit + tol:
                    continue
                if perp >= band - tol or proj <= -1.0 + tol or proj >= limit - tol:
                    borderline += 1
                else:
                    count += 1
            if borderline or abs(length - 1.0) <= tol or abs(length - seed_max) <= tol:
                upper = max(upper, count + borderline)
            elif count > best:
                best, end = count, j
        counts[i], ends[i], uncertain[i] = best, end, upper
        lower_bound = max(lower_bound, best)


@kernel
def densify(points, segments, subdivisions, max_points):
    size = len(points)
    for n in subdivisions:
        size += max(0, n - 1)
    count = min(size, max_points)
    selected = np.empty((count, 2), np.float64)
    stride = (size - 1) / max(1, count - 1) if count < size else 1.0
    segment = 0
    begin = len(points)
    for k in range(count):
        index = size - 1 if k == count - 1 and k else int(k * stride)
        if index < len(points):
            selected[k] = points[index]
            continue
        while index >= begin + max(0, subdivisions[segment] - 1):
            begin += max(0, subdivisions[segment] - 1)
            segment += 1
        t = (index - begin + 1) * (1.0 / subdivisions[segment])
        selected[k, 0] = points[segment, 0] + t * segments[segment, 0]
        selected[k, 1] = points[segment, 1] + t * segments[segment, 1]
    return selected


@kernel
def nearest_perimeters(first, second):
    best = math.inf
    ii, jj = 0, 0
    for i in range(len(first)):
        for j in range(len(second)):
            dx = first[i, 0] - second[j, 0]
            dy = first[i, 1] - second[j, 1]
            distance = dx * dx + dy * dy
            if distance < best:
                best, ii, jj = distance, i, j
    return ii, jj


@kernel
def bridge_over_cap(gray, x, y, dx, dy, samples, cap):
    if samples < 2:
        return False
    last = samples - 1
    step = 1.0 / last
    height, width = gray.shape
    for k in range(samples):
        t = 1.0 if k == last else k * step
        sx = int(min(width - 1, max(0.0, x + t * dx)))
        sy = int(min(height - 1, max(0.0, y + t * dy)))
        if gray[sy, sx] > cap:
            return True
    return False


@kernel
def _hist_median(hist, size):
    first = (size - 1) // 2
    second = size // 2
    lower = -1
    seen = 0
    for value in range(len(hist)):
        seen += hist[value]
        if lower == -1 and seen > first:
            lower = value
        if seen > second:
            return (lower + value) * 0.5
    return 0.0


@kernel
def _hist_percentile(histogram, size, q):
    """根据 256 档 uint8 直方图按线性插值计算第 q 百分位数，等价于 np.percentile(..., q)。"""
    pos = (q / 100.0) * (size - 1)
    lo, hi = int(pos), math.ceil(pos)
    seen, low = 0, -1
    for value in range(256):
        seen += histogram[value]
        if lo < seen and low < 0:
            low = value
        if hi < seen:
            frac = pos - lo
            if frac >= 0.5:
                return value - (value - low) * (1.0 - frac)
            return low + (value - low) * frac
    return 0.0


@kernel
def percentile_u8_flat(values, q):
    """通过 256 档直方图计算一维 uint8 数组的第 q 百分位数，等价替代 np.percentile(values, q)。

    无 numba 或一维数组长度超过 4096 时，由 core._percentile_u8 回退至 np.partition / np.bincount。
    """
    histogram = np.zeros(256, np.int64)
    for value in values:
        histogram[value] += 1
    return _hist_percentile(histogram, len(values), q)


@kernel
def median_f32(values):
    """用 np.partition 计算非空有限 float32 向量的中位数，等价替代 np.median(values) 并保持 float32 精度。

    无 numba 时在 big_foreign 中回退至 np.median。
    """
    lo, hi = (len(values) - 1) // 2, len(values) // 2
    ordered = np.partition(values, (lo, hi))
    if lo == hi:
        return np.float32(0) + ordered[lo]
    total = (np.float32(0) + ordered[lo]) + ordered[hi]
    return total * np.float32(0.5)


@kernel
def percentile_f32(values, q):
    """用 np.partition 线性插值计算有限 float32 数组的第 q 百分位数，等价替代 np.percentile(values, q)。

    模拟旧版 NumPy 弱标量提升下的 float32 插值行为；无 numba 或运行环境 np.percentile 输出非 float32 时，
    在 big_foreign 中回退至 np.percentile。
    """
    pos = (q / 100.0) * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    ordered = np.partition(values, (lo, hi))
    a, b = ordered[lo], ordered[hi]
    frac = pos - lo
    diff = b - a
    if frac >= 0.5:
        return b - diff * np.float32(1.0 - frac)
    return a + diff * np.float32(frac)


@kernel
def mask_points_f32(mask):
    """按行主序提取二值掩膜非零像素的 (x, y) float32 坐标。

    等价替代 ys, xs = np.nonzero(mask); np.column_stack([xs, ys]).astype(np.float32)；
    无 numba 时在 core._hair_pick_point 与 steps.detect_candidates 中回退至上述 NumPy 计算。
    """
    h, w = mask.shape
    count = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                count += 1
    pts = np.empty((count, 2), np.float32)
    idx = 0
    for y in range(h):
        fy = np.float32(y)
        for x in range(w):
            if mask[y, x]:
                pts[idx, 0] = np.float32(x)
                pts[idx, 1] = fy
                idx += 1
    return pts


@kernel
def coords_to_points_f32(ys, xs):
    """将 np.nonzero 返回的 (ys, xs) 坐标序列合并为 Nx2 float32 (x, y) 数组。

    等价替代 np.column_stack([xs, ys]).astype(np.float32)；无 numba 时在 core._hair_pick_point 中回退。
    """
    n = len(xs)
    pts = np.empty((n, 2), np.float32)
    for i in range(n):
        pts[i, 0] = np.float32(xs[i])
        pts[i, 1] = np.float32(ys[i])
    return pts


@kernel
def center_points_f32(pts):
    """对小规模 Nx2 float32 坐标按顺序 float32 累加求均值并中心化，等价替代 pts - pts.mean(axis=0)。

    无 numba 或点数 > 128 时在 core._hair_pick_point 中回退至 NumPy 减均值。
    """
    n = len(pts)
    sx = np.float32(0.0)
    sy = np.float32(0.0)
    for i in range(n):
        sx += pts[i, 0]
        sy += pts[i, 1]
    inv = np.float32(n)
    mx = np.float32(sx / inv)
    my = np.float32(sy / inv)
    cen = np.empty_like(pts)
    for i in range(n):
        cen[i, 0] = pts[i, 0] - mx
        cen[i, 1] = pts[i, 1] - my
    return cen


@kernel
def pick_from_axis(pts, cen, axis, hair_mid_band, hair_min_thick, dist):
    """将中心化坐标投影至 PCA 主轴，在中段带宽内找距离变换最厚像素（过薄时回退全局最厚点）。

    等价替代 core._hair_pick_point 中的 cen @ axis 投影、带宽掩膜筛选及 np.argmax(dist) 计算；
    无 numba 或 dist 非 float32 时在 core._hair_pick_point 中回退至 NumPy 实现。
    """
    n = len(cen)
    ax0 = axis[0]
    ax1 = axis[1]
    proj = np.empty(n, np.float32)
    pmin = pmax = cen[0, 0] * ax0 + cen[0, 1] * ax1
    for i in range(n):
        v = cen[i, 0] * ax0 + cen[i, 1] * ax1
        proj[i] = v
        if v < pmin:
            pmin = v
        if v > pmax:
            pmax = v
    span = float(pmax - pmin) or 1.0
    middle = np.float32(median_f32(proj))
    band = np.float32(hair_mid_band * span)
    px, py, thick = thickest_in_band(pts, proj, middle, band, dist)
    if float(thick) < hair_min_thick:
        h, w = dist.shape
        best_val = dist[0, 0]
        best_y = 0
        best_x = 0
        for y in range(h):
            for x in range(w):
                val = dist[y, x]
                if val > best_val:
                    best_val = val
                    best_y = y
                    best_x = x
        return best_x, best_y, float(best_val)
    return px, py, float(thick)


@kernel
def densify_subdiv(pts, step):
    """计算闭合 float32 多边形各边向量、细分段数及是否存在细分。

    等价替代 core._densify_poly 中 np.vstack 闭合差分及 np.hypot / floor_divide 计算；
    无 numba 时回退至 NumPy 分段插值实现。
    """
    n = len(pts)
    seg = np.empty((n, 2), np.float32)
    subdiv = np.empty(n, np.int64)
    any_sub = False
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        sx = pts[j, 0] - pts[i, 0]
        sy = pts[j, 1] - pts[i, 1]
        seg[i, 0] = sx
        seg[i, 1] = sy
        dist = float(np.hypot(sx, sy))
        d = int(math.floor(dist / step))
        subdiv[i] = d
        if d > 1:
            any_sub = True
    return seg, subdiv, any_sub


@kernel
def nearby_bridge_pairs(bboxes, max_hop):
    """筛选 L-∞ 外接框间距不超过 max_hop 的簇对 (i, j) (i < j)。

    等价替代 core._bridge_link_clumps 中基于 NumPy 广播的外接框距离矩阵与 np.flatnonzero 筛选；
    无 numba 时回退至 NumPy 广播循环。
    """
    n = len(bboxes)
    cap = max(16, n * 4)
    out = np.empty((cap, 2), np.int64)
    count = 0
    for i in range(n - 1):
        x1, y1, x2, y2 = bboxes[i]
        for j in range(i + 1, n):
            ox1, oy1, ox2, oy2 = bboxes[j]
            dx = max(0.0, ox1 - x2, x1 - ox2)
            dy = max(0.0, oy1 - y2, y1 - oy2)
            if dx <= max_hop and dy <= max_hop:
                if count == cap:
                    new_cap = cap * 2
                    grown = np.empty((new_cap, 2), np.int64)
                    for m in range(count):
                        grown[m, 0] = out[m, 0]
                        grown[m, 1] = out[m, 1]
                    out = grown
                    cap = new_cap
                out[count, 0] = i
                out[count, 1] = j
                count += 1
    return out[:count]


@kernel
def thickest_in_band(points, projection, middle, band, dist):
    """在主轴投影中段带宽内找距离变换最大值像素（带宽为空时回退整块最大值，并列取首个）。

    等价替代 core._hair_pick_point 中 band 筛选与 cand[np.argmax(d_cand)] 查找。
    """
    best, best_all = -1, 0
    best_dist = best_all_dist = np.float32(-1)
    for i in range(len(projection)):
        x, y = int(points[i, 0]), int(points[i, 1])
        thickness = dist[y, x]
        if thickness > best_all_dist:
            best_all, best_all_dist = i, thickness
        if abs(projection[i] - middle) <= band and thickness > best_dist:
            best, best_dist = i, thickness
    if best < 0:
        best, best_dist = best_all, best_all_dist
    return int(points[best, 0]), int(points[best, 1]), best_dist


@kernel
def threshold_pair(gray, dark, gray_limit, dark_limit, either):
    """单趟融合灰度上限与局部暗度下限阈值判断，等价替代 (gray < gray_limit) | / & (dark >= dark_limit)。

    无 numba 或输入图像/局部暗度图非 uint8 时，在 _prepare_fiber_mask 与 _prepare_seed_grow 中回退至 NumPy 布尔运算。
    """
    result = np.empty_like(gray)
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            low = gray[y, x] < gray_limit
            high = dark[y, x] >= dark_limit
            result[y, x] = (low or high) if either else (low and high)
    return result


@kernel
def _box_root(parents, i):
    """带路径压缩的并查集根节点查找（供 nearby_box_roots 使用）。"""
    while parents[i] != i:
        parents[i] = parents[parents[i]]
        i = parents[i]
    return i


@kernel
def nearby_box_roots(boxes, reach):
    """按外接框 L-∞ 间距不超过 reach 逐对合并并输出每个下标的根节点。

    等价替代 core._merge_nearby_clumps 中基于 NumPy 广播与 _UnionFind 的分组逻辑；
    无 numba 或局部关闭框面积不超过 merge_close_bound_min_px 时回退至 Python _UnionFind / 单块闭运算。
    """
    parents = np.arange(len(boxes))
    for i in range(len(boxes) - 1):
        x1, y1, x2, y2 = boxes[i]
        for j in range(i + 1, len(boxes)):
            left, top, right, bottom = boxes[j]
            if (np.int32(left - x2) <= reach and np.int32(x1 - right) <= reach
                    and np.int32(top - y2) <= reach and np.int32(y1 - bottom) <= reach):
                parents[_box_root(parents, i)] = _box_root(parents, j)
    for i in range(len(boxes)):
        parents[i] = _box_root(parents, i)
    return parents


@kernel
def bridge_margin(gray, x, y, dx, dy, samples, cap, flanks):
    if bridge_over_cap(gray, x, y, dx, dy, samples, cap):
        return 0.0, True, False
    norm = math.sqrt(dx * dx + dy * dy) + 1e-6
    nx, ny = dy / norm, -dx / norm
    line_hist = np.zeros(256, np.int32)
    flank_hist = np.zeros(256, np.int32)
    last = samples - 1
    step = 1.0 / last
    height, width = gray.shape
    for k in range(samples):
        t = 1.0 if k == last else k * step
        cx, cy = x + t * dx, y + t * dy
        sx = int(min(width - 1, max(0.0, cx)))
        sy = int(min(height - 1, max(0.0, cy)))
        line_hist[gray[sy, sx]] += 1
        for flank in flanks:
            for sign in (1.0, -1.0):
                fx, fy = cx + sign * flank * nx, cy + sign * flank * ny
                # BLAS norm rounding matters only at an integer sampling boundary.
                if ((nx != 0 and 0 < fx < width - 1 and abs(fx - round(fx)) < 1e-10)
                        or (ny != 0 and 0 < fy < height - 1 and abs(fy - round(fy)) < 1e-10)):
                    return 0.0, False, True
                sx = int(min(width - 1, max(0.0, fx)))
                sy = int(min(height - 1, max(0.0, fy)))
                flank_hist[gray[sy, sx]] += 1
    return (_hist_median(flank_hist, samples * 2 * len(flanks))
            - _hist_median(line_hist, samples)), False, False


@kernel
def _farthest(neighbors, start):
    distances = np.full(len(neighbors), math.inf)
    distances[start] = 0.0
    queue = [(0.0, start)]
    diagonal = 2.0 ** 0.5
    farthest = start
    longest = 0.0
    while queue:
        distance, vertex = heapq.heappop(queue)
        if distance != distances[vertex]:
            continue
        if distance > longest or (distance == longest and vertex < farthest):
            farthest, longest = vertex, distance
        for k in range(8):
            neighbor = np.int64(neighbors[vertex, k])
            if neighbor < 0:
                continue
            new_distance = distance + (diagonal if k == 0 or k == 2 or k == 5 or k == 7 else 1.0)
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                heapq.heappush(queue, (new_distance, neighbor))
    return farthest, longest


@kernel
def skeleton_length(skeleton, pixels):
    height, width = skeleton.shape
    count = len(pixels)
    if count <= 1:
        return float(count)
    indexed = np.full((height, width), -1, np.int32)
    for i in range(count):
        point = pixels[i]
        indexed[point // width, point % width] = i
    neighbors = np.full((count, 8), -1, np.int32)
    for i in range(count):
        y, x = pixels[i] // width, pixels[i] % width
        k = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                if 0 <= y + dy < height and 0 <= x + dx < width:
                    neighbors[i, k] = indexed[y + dy, x + dx]
                k += 1
    vertex, _ = _farthest(neighbors, 0)
    _, length = _farthest(neighbors, vertex)
    return length


@kernel
def ridge_sample(gray, x, y):
    ix, iy = round(x), round(y)
    width, height = gray.shape[1], gray.shape[0]
    near = ((0 < x < width - 1 and abs(abs(x - ix) - 0.5) < 1e-8)
            or (0 < y < height - 1 and abs(abs(y - iy) - 0.5) < 1e-8))
    return int(gray[min(height - 1, max(0, iy)), min(width - 1, max(0, ix))]), near


@kernel
def trace_ridge(gray, pos_x, pos_y, d0, d1, bg_cap, hw, flank, step, margin_min,
                flank_min, ridge_max, bend_max, adapt, max_miss, max_steps):
    norm = math.hypot(d0, d1) + 1e-9
    dx, dy = d0 / norm, d1 / norm
    pts = np.empty((max_steps, 2), np.float64)
    count = misses = 0
    left = np.empty(len(flank), np.int64)
    right = np.empty(len(flank), np.int64)
    for _ in range(max_steps):
        center_x, center_y = pos_x + step * dx, pos_y + step * dy
        perp_x, perp_y = -dy, dx
        best_v = 10**9
        best_t = -hw
        for t in range(-hw, hw + 1):
            value, near = ridge_sample(gray, center_x + t * perp_x, center_y + t * perp_y)
            if near:
                return pts[:count], True
            if value < best_v:
                best_v, best_t = value, t
        ridge_x, ridge_y = center_x + best_t * perp_x, center_y + best_t * perp_y
        for i in range(len(flank)):
            offset = flank[i]
            left[i], near_left = ridge_sample(gray, ridge_x + offset * perp_x, ridge_y + offset * perp_y)
            right[i], near_right = ridge_sample(gray, ridge_x - offset * perp_x, ridge_y - offset * perp_y)
            if near_left or near_right:
                return pts[:count], True
        if len(flank) == 2:
            fmin = min((left[0] + left[1]) * 0.5, (right[0] + right[1]) * 0.5)
        else:
            fmin = min(np.median(left), np.median(right))
        dx_step, dy_step = ridge_x - pos_x, ridge_y - pos_y
        nn = math.hypot(dx_step, dy_step)
        if nn <= 1e-6:
            bend = 999.0
        else:
            dot = (dx_step * dx + dy_step * dy) / nn
            bend = math.degrees(math.acos(min(1.0, max(-1.0, dot))))
        if abs(bend - bend_max) <= 1e-8:
            return pts[:count], True
        if (fmin - best_v >= margin_min and fmin >= flank_min and best_v <= ridge_max
                and best_v < bg_cap and bend <= bend_max):
            pts[count, 0], pts[count, 1] = ridge_x, ridge_y
            count += 1
            nx = (1.0 - adapt) * dx + adapt * (dx_step / nn)
            ny = (1.0 - adapt) * dy + adapt * (dy_step / nn)
            norm = math.hypot(nx, ny) + 1e-9
            dx, dy = nx / norm, ny / norm
            pos_x, pos_y = ridge_x, ridge_y
            misses = 0
        else:
            misses += 1
            pos_x, pos_y = center_x, center_y
            if misses > max_miss:
                break
    return pts[:count], False


@kernel
def local_absorbance(fg, bg, lut):
    height, width = fg.shape[:2]
    blue = np.empty((height, width), np.float32)
    green = np.empty_like(blue)
    red = np.empty_like(blue)
    for y in range(height):
        for x in range(width):
            blue[y, x] = lut[fg[y, x, 0], bg[y, x, 0]]
            green[y, x] = lut[fg[y, x, 1], bg[y, x, 1]]
            red[y, x] = lut[fg[y, x, 2], bg[y, x, 2]]
    return blue, green, red


@kernel
def component_hull_points(pixels):
    """Retain the row-major support points of the component's convex hull."""
    height, width = pixels.shape
    points = np.empty((2 * height, 2), np.float32)
    count = 0
    for y in range(height):
        left = 0
        while left < width and not pixels[y, left]:
            left += 1
        if left == width:
            continue
        points[count, 0], points[count, 1] = left, y
        count += 1
        right = width - 1
        while right > left and not pixels[y, right]:
            right -= 1
        if right != left:
            points[count, 0], points[count, 1] = right, y
            count += 1
    return points[:count]


@kernel
def foreign_seeds(fg, bg, mask, brown, blue, black, lut, black_lut, seed, min_abs):
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if not mask[y, x]:
                continue
            bf, gf, rf = fg[y, x]
            bb, gb, rb = bg[y, x]
            bl, rd = lut[bf, bb], lut[rf, rb]
            chroma = bl - rd
            brown[y, x] = chroma > seed and bl > min_abs
            blue[y, x] = -chroma > seed and rd > min_abs
            black[y, x] = black_lut[bf, bb] and black_lut[gf, gb] and black_lut[rf, rb]


@kernel
def component_gate(labels, stats, ids, dark, covered, fine, density_sum, density_area,
                   min_density, min_contrast, result, start, stop):
    """Evaluate local label pixels in one pass, with the original p90 and coverage gates."""
    histogram = np.empty(256, np.int32)
    fiber = density_area > 0
    for k in range(start, stop):
        label = ids[k]
        x, y, width, height, area = stats[label]
        count = overlap = total = 0
        histogram.fill(0)
        for row in range(y, y + height):
            for col in range(x, x + width):
                if labels[row, col] != label:
                    continue
                overlap += covered[row, col]
                if fiber:
                    total += density_sum[row, col]
                    if not fine[row, col]:
                        continue
                count += 1
                histogram[dark[row, col]] += 1
        if not count or overlap * 2 >= area:
            continue
        if fiber:
            density = (total / area) / density_area
            if density < min_density and abs(density - min_density) > 1e-5:
                continue
        pos = (90.0 / 100.0) * (count - 1)
        lo, hi = int(pos), math.ceil(pos)
        cumulative = 0
        low_value = -1
        for value in range(256):
            cumulative += histogram[value]
            if cumulative > lo and low_value < 0:
                low_value = value
            if cumulative > hi:
                p90 = low_value + (value - low_value) * (pos - lo)
                if p90 >= min_contrast:
                    result[k] = 2 if fiber and abs(density - min_density) <= 1e-5 else 1
                break


@kernel
def contained_boxes(boxes, areas, overlap):
    keep = np.ones(len(areas), np.bool_)
    for i in range(len(areas)):
        x1, y1, x2, y2 = boxes[i]
        threshold = overlap * max(1.0, (x2 - x1) * (y2 - y1))
        for j in range(len(areas)):
            if areas[j] <= areas[i]:
                continue
            a1, b1, a2, b2 = boxes[j]
            ix = max(0.0, min(x2, a2) - max(x1, a1))
            iy = max(0.0, min(y2, b2) - max(y1, b1))
            if ix * iy >= threshold:
                keep[i] = False
                break
    return keep


@kernel
def trace_context(boxes, roi, pad):
    local = np.empty(len(boxes), np.int64)
    size = 0
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        if x1 - pad < roi[2] and y1 - pad < roi[3] and x2 + pad > roi[0] and y2 + pad > roi[1]:
            local[size] = i
            size += 1
    keep = np.zeros(len(boxes), np.bool_)
    for i in range(len(boxes)):
        a, b, c, d = boxes[i]
        for k in range(size):
            x1, y1, x2, y2 = boxes[local[k]]
            if a - pad < x2 + pad and b - pad < y2 + pad and c + pad > x1 - pad and d + pad > y1 - pad:
                keep[i] = True
                break
    return keep


@kernel
def percentile_u8_roi(gray, q):
    histogram = np.zeros(256, np.int64)
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            histogram[gray[y, x]] += 1
    return _hist_percentile(histogram, gray.size, q)


@kernel
def bridge_pairs(gray, points, sizes, single_precision, pairs, first, second,
                 margins, status, start, stop, max_hop, cap, strong_margin, flanks):
    for k in range(start, stop):
        i, j = pairs[k]
        ai = points[i, :sizes[i]]
        aj = points[j, :sizes[j]]
        both_single = single_precision[i] and single_precision[j]
        if both_single:
            best = math.inf
            fi, fj = 0, 0
            for a in range(len(ai)):
                for b in range(len(aj)):
                    dx = np.float32(ai[a, 0] - aj[b, 0])
                    dy = np.float32(ai[a, 1] - aj[b, 1])
                    distance = dx * dx + dy * dy
                    if distance < best:
                        best, fi, fj = distance, a, b
        else:
            fi, fj = nearest_perimeters(ai, aj)
        first[k], second[k] = fi, fj
        x, y = ai[fi]
        dx, dy = aj[fj, 0] - x, aj[fj, 1] - y
        if both_single:
            dx, dy = float(np.float32(dx)), float(np.float32(dy))
        length = math.hypot(dx, dy)
        # The caller uses the original NumPy distance at the inclusion boundary.
        hop_tolerance = (2e-7 if both_single else 1e-10) * max(1.0, max_hop)
        if length > max_hop + hop_tolerance:
            continue
        samples = int(max(abs(dx), abs(dy)))
        if samples < 2:
            margins[k], status[k] = strong_margin, 1
            continue
        margin, over_cap, uncertain = bridge_margin(gray, x, y, dx, dy, samples, cap, flanks)
        if not over_cap:
            margins[k], status[k] = margin, 2 if uncertain else 1


@kernel
def window_histograms(image, mask):
    histograms = np.zeros((3, 256), np.int64)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if mask[y, x]:
                histograms[0, image[y, x, 0]] += 1
                histograms[1, image[y, x, 1]] += 1
                histograms[2, image[y, x, 2]] += 1
    return histograms


@kernel
def window_histograms_rows(image, mask, start_row, stop_row):
    """按行区间统计掩膜内 BGR 三通道 256 档直方图，供 film_window._median 多线程并行汇总。

    等价替代分通道 cv2.calcHist(..., mask, [256], [0, 256])；
    无 numba、图像非三通道、掩膜像素不足 100_000 或超过 2**24，或高度不足 256 时回退至单线程直方图或 cv2.calcHist。
    """
    histograms = np.zeros((3, 256), np.int64)
    width = mask.shape[1]
    for y in range(start_row, stop_row):
        for x in range(width):
            if mask[y, x]:
                histograms[0, image[y, x, 0]] += 1
                histograms[1, image[y, x, 1]] += 1
                histograms[2, image[y, x, 2]] += 1
    return histograms


@kernel
def fill_gray_rows(gray_full, mask, x0, y0, fill_gray, out, start_row, stop_row):
    """按行区间将全图灰度裁剪并把掩膜外填充为 fill_gray，避免再做整张 BGR 裁剪与转灰度。

    等价替代 film_window.crop_window 的 BGR copyTo 裁剪后 cv2.cvtColor(..., COLOR_BGR2GRAY)；
    当 need_bgr=True、gray_full 为空、非 3 通道 uint8 或无 numba 时，回退至 cv2.copyTo / NumPy 掩膜拷贝。
    """
    width = mask.shape[1]
    for y in range(start_row, stop_row):
        gy = y0 + y
        for x in range(width):
            out[y, x] = gray_full[gy, x0 + x] if mask[y, x] else fill_gray


@kernel
def seed_grow_bfs(gray, local_dark, limit, local_min, dark_max, seed_pts, seed_offsets):
    """从种子点集出发在宽松暗像素掩膜上做 8 连通 BFS 并校验深暗核像素。

    等价替代整图 cv2.connectedComponentsWithStatsWithAlgorithm + label_markers 筛选；
    当前主流程因需支持闭运算与预计算而保留 OpenCV 整图 CCL 路径，本函数保留于预热与单测对比验证。
    """
    h, w = gray.shape
    n_seeds = len(seed_offsets) - 1
    lab = np.zeros((h, w), np.int32)
    seed_labels = np.zeros(n_seeds, np.int32)
    comp_boxes = np.empty((n_seeds + 1, 4), np.int32)
    next_id = 1
    cap = 16384
    qx_buf = np.empty(cap, np.int32)
    qy_buf = np.empty(cap, np.int32)
    for si in range(n_seeds):
        start_p = seed_offsets[si]
        stop_p = seed_offsets[si + 1]
        for pi in range(start_p, stop_p):
            sx = seed_pts[pi, 0]
            sy = seed_pts[pi, 1]
            if sy < 0 or sy >= h or sx < 0 or sx >= w:
                continue
            cur = lab[sy, sx]
            if cur < 0:
                continue
            if cur > 0:
                seed_labels[si] = cur
                break
            if not (gray[sy, sx] < limit or local_dark[sy, sx] >= local_min):
                continue
            comp_id = next_id
            lab[sy, sx] = comp_id
            qx_buf[0] = sx
            qy_buf[0] = sy
            head = 0
            tail = 1
            min_x = max_x = sx
            min_y = max_y = sy
            has_dark = gray[sy, sx] < dark_max
            while head < tail:
                cx = qx_buf[head]
                cy = qy_buf[head]
                head += 1
                y0 = cy - 1 if cy > 0 else 0
                y1 = cy + 2 if cy + 1 < h else h
                x0 = cx - 1 if cx > 0 else 0
                x1 = cx + 2 if cx + 1 < w else w
                for ny in range(y0, y1):
                    for nx in range(x0, x1):
                        if lab[ny, nx] == 0:
                            if gray[ny, nx] < limit or local_dark[ny, nx] >= local_min:
                                lab[ny, nx] = comp_id
                                if tail == cap:
                                    new_cap = cap * 2
                                    nqx = np.empty(new_cap, np.int32)
                                    nqy = np.empty(new_cap, np.int32)
                                    for k in range(tail):
                                        nqx[k] = qx_buf[k]
                                        nqy[k] = qy_buf[k]
                                    qx_buf = nqx
                                    qy_buf = nqy
                                    cap = new_cap
                                qx_buf[tail] = nx
                                qy_buf[tail] = ny
                                tail += 1
                                if nx < min_x:
                                    min_x = nx
                                elif nx > max_x:
                                    max_x = nx
                                if ny < min_y:
                                    min_y = ny
                                elif ny > max_y:
                                    max_y = ny
                                if not has_dark and gray[ny, nx] < dark_max:
                                    has_dark = True
            if has_dark:
                comp_boxes[comp_id, 0] = min_x
                comp_boxes[comp_id, 1] = min_y
                comp_boxes[comp_id, 2] = max_x - min_x + 1
                comp_boxes[comp_id, 3] = max_y - min_y + 1
                next_id += 1
                seed_labels[si] = comp_id
                break
            else:
                for k in range(tail):
                    lab[qy_buf[k], qx_buf[k]] = -1
    return lab, comp_boxes, seed_labels


@kernel
def _dilate_box_patch(pixels, px0, py0, out_h, out_w, r):
    """对偏移的 bool 掩膜执行精确的 (2*r+1)x(2*r+1) 矩形膨胀，输出到 (out_h, out_w) 窗口。

    等价替代在扩展区域构造 uint8 patch 后调用 cv2.dilate(..., np.ones((2*r+1, 2*r+1)))，供异物检测邻域核复用。
    """
    ph, pw = pixels.shape
    horiz = np.zeros((ph, out_w), np.uint8)
    for ry in range(ph):
        cnt = 0
        # 预填充 x=0 对应的像素窗口 [0 - r - px0, r - px0]
        w_start = -r - px0
        w_end = r - px0
        for fx in range(max(0, w_start), min(pw, w_end + 1)):
            if pixels[ry, fx]:
                cnt += 1
        if cnt > 0:
            horiz[ry, 0] = 1
        for x in range(1, out_w):
            rem = x - 1 - r - px0
            add = x + r - px0
            if 0 <= rem < pw and pixels[ry, rem]:
                cnt -= 1
            if 0 <= add < pw and pixels[ry, add]:
                cnt += 1
            if cnt > 0:
                horiz[ry, x] = 1
    out = np.zeros((out_h, out_w), np.uint8)
    for x in range(out_w):
        cnt = 0
        w_start = -r - py0
        w_end = r - py0
        for fy in range(max(0, w_start), min(ph, w_end + 1)):
            if horiz[fy, x]:
                cnt += 1
        if cnt > 0:
            out[0, x] = 1
        for y in range(1, out_h):
            rem = y - 1 - r - py0
            add = y + r - py0
            if 0 <= rem < ph and horiz[rem, x]:
                cnt -= 1
            if 0 <= add < ph and horiz[add, x]:
                cnt += 1
            if cnt > 0:
                out[y, x] = 1
    return out


@kernel
def foreign_edge_ratio(blurred, background, lut, pixels, gx, gy,
                       l_e, t_e, r_e, b_e, r_edge, brown, edge_min, min_sum):
    """在膨胀后的边缘邻域内直接查表累计反向/同向色度，计算异物边缘色度比 opposing / max(matching, min_sum)。

    等价替代 big_foreign._detect_foreign_u8 中 _local_abs_u8 + cv2.dilate(patch_e, k9) 邻域统计；
    无 numba 或比值与 max_color_edge_ratio 阈值相差 <= 1e-4 时，回退至原 NumPy + cv2.dilate 计算。
    """
    oh = b_e - t_e
    ow = r_e - l_e
    dil = _dilate_box_patch(pixels, gx - l_e, gy - t_e, oh, ow, r_edge)
    opposing = 0.0
    matching = 0.0
    for y in range(oh):
        iy = t_e + y
        for x in range(ow):
            if not dil[y, x]:
                continue
            ix = l_e + x
            bl = lut[blurred[iy, ix, 0], background[iy, ix, 0]]
            rd = lut[blurred[iy, ix, 2], background[iy, ix, 2]]
            ch = bl - rd if brown else rd - bl
            if ch < -edge_min:
                opposing += float(-ch)
            elif ch > edge_min:
                matching += float(ch)
    denom = matching if matching > min_sum else min_sum
    return opposing / denom


@kernel
def foreign_clutter(blurred, background, lut, pixels, gx, gy,
                    l_c, t_c, r_c, b_c, r_outer, r_inner,
                    is_black, brown, dark_thresh, seed_thresh):
    """在内外矩形膨胀环带（outer - inner）内直接查表统计杂斑比例，避免分配局部 float32 吸光度图。

    等价替代 big_foreign._detect_foreign_u8 中 _local_abs_u8 + cv2.dilate 环带掩膜与均值计算；
    无 numba 时回退至原 NumPy + cv2.dilate 环带实现。
    """
    oh = b_c - t_c
    ow = r_c - l_c
    px0 = gx - l_c
    py0 = gy - t_c
    outer = _dilate_box_patch(pixels, px0, py0, oh, ow, r_outer)
    inner = _dilate_box_patch(pixels, px0, py0, oh, ow, r_inner)
    ring_count = 0
    clutter_count = 0
    three = np.float32(3.0)
    for y in range(oh):
        iy = t_c + y
        for x in range(ow):
            if outer[y, x] and not inner[y, x]:
                ring_count += 1
                ix = l_c + x
                bl = lut[blurred[iy, ix, 0], background[iy, ix, 0]]
                gr = lut[blurred[iy, ix, 1], background[iy, ix, 1]]
                rd = lut[blurred[iy, ix, 2], background[iy, ix, 2]]
                dk = (bl + gr + rd) / three
                if is_black:
                    if abs(dk) > dark_thresh:
                        clutter_count += 1
                else:
                    ch = bl - rd if brown else rd - bl
                    if dk > dark_thresh and ch < seed_thresh:
                        clutter_count += 1
    if ring_count == 0:
        return math.nan
    return clutter_count / ring_count


@kernel
def label_markers(labels, gray, threshold, number):
    keep = np.zeros(number, np.uint8)
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            if gray[y, x] < threshold:
                keep[labels[y, x]] = 1
    keep[0] = 0
    return keep


@kernel
def component_colors(fg, bg, pixels, lut, area, brown):
    blue = np.empty(area, np.float32)
    red = np.empty_like(blue)
    chroma = np.empty_like(blue)
    highest = -math.inf
    n = 0
    for y in range(pixels.shape[0]):
        for x in range(pixels.shape[1]):
            if pixels[y, x]:
                bl = lut[fg[y, x, 0], bg[y, x, 0]]
                rd = lut[fg[y, x, 2], bg[y, x, 2]]
                delta = bl - rd if brown else rd - bl
                blue[n], red[n], chroma[n] = bl, rd, delta
                highest = max(highest, delta)
                n += 1
    return blue, red, chroma, highest


@kernel
def component_green(fg, bg, pixels, lut, area):
    green = np.empty(area, np.float32)
    n = 0
    for y in range(pixels.shape[0]):
        for x in range(pixels.shape[1]):
            if pixels[y, x]:
                green[n] = lut[fg[y, x, 1], bg[y, x, 1]]
                n += 1
    return green


@kernel
def polygon_inset_status(poly_xy, inset, min_dist):
    """判定多边形所有顶点到内框 inset 的带符号距离是否均 >= min_dist。

    等价替代 big_review.contour_in_window 中逐顶点调用 cv2.pointPolygonTest(inset, pt, True) >= min_dist。
    返回 1（全部 >= min_dist + 1e-2）、0（存在 < min_dist - 1e-2）或 2（处于容差边界内）；
    返回 2、无 numba 或 inset 顶点数 < 3 时，由调用方回退至 cv2.pointPolygonTest。
    """
    n_verts = len(inset)
    n_pts = len(poly_xy)
    uncertain = False
    tol = 1e-2
    for p_idx in range(n_pts):
        px = float(poly_xy[p_idx, 0])
        py = float(poly_xy[p_idx, 1])
        inside = False
        min_d2 = math.inf
        j = n_verts - 1
        for i in range(n_verts):
            ax = float(inset[j, 0])
            ay = float(inset[j, 1])
            bx = float(inset[i, 0])
            by = float(inset[i, 1])
            if ((ay > py) != (by > py)) and (px < (bx - ax) * (py - ay) / (by - ay) + ax):
                inside = not inside
            dx = bx - ax
            dy = by - ay
            l2 = dx * dx + dy * dy
            if l2 == 0.0:
                t = 0.0
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            cx = ax + t * dx - px
            cy = ay + t * dy - py
            d2 = cx * cx + cy * cy
            if d2 < min_d2:
                min_d2 = d2
            j = i
        dist = math.sqrt(min_d2)
        signed = dist if inside else -dist
        if signed < min_dist - tol:
            return 0
        if signed <= min_dist + tol:
            uncertain = True
    return 2 if uncertain else 1


@kernel
def saturation_median_u8(pixels):
    """计算 Nx3 uint8 像素的 HSV 饱和度 (peak - min) / peak 的精确 float64 中位数。

    等价替代 big_review._saturation_from_pixels 中的 NumPy max/min/divide 与 np.median；
    无 numba、输入为空或非 Nx3 uint8 时回退至 NumPy 实现。
    """
    n = len(pixels)
    sat = np.empty(n, np.float64)
    for i in range(n):
        b = int(pixels[i, 0])
        g = int(pixels[i, 1])
        r = int(pixels[i, 2])
        peak = b if b >= g else g
        if r > peak:
            peak = r
        if peak == 0:
            sat[i] = 0.0
        else:
            low = b if b <= g else g
            if r < low:
                low = r
            sat[i] = float(peak - low) / float(peak)
    return float(np.median(sat))


@kernel
def median_u8_bgr(pixels):
    """通过 256 档直方图计算 Nx3 uint8 像素各 BGR 通道的精确 float64 中位数。

    等价替代 big_review._median_bgr 中的 np.median(pixels, axis=0)；
    无 numba 或输入非 Nx3 uint8 时回退至 np.median(pixels, axis=0)。
    """
    n = len(pixels)
    hist0 = np.zeros(256, np.int64)
    hist1 = np.zeros(256, np.int64)
    hist2 = np.zeros(256, np.int64)
    for i in range(n):
        hist0[pixels[i, 0]] += 1
        hist1[pixels[i, 1]] += 1
        hist2[pixels[i, 2]] += 1
    out = np.empty(3, np.float64)
    out[0] = _hist_median(hist0, n)
    out[1] = _hist_median(hist1, n)
    out[2] = _hist_median(hist2, n)
    return out


@cache
def warmup():
    """Compile/load all camera-image signatures before the first tray."""
    if njit is None:
        return
    gray = np.zeros((8, 8), np.uint8)
    bgr = np.zeros((8, 8, 3), np.uint8)
    lut = np.zeros((256, 256), np.float32)
    values = np.zeros(2, np.int64)
    points = np.array([[1.0, 1.0], [2.0, 2.0]])
    linefit_scores(points, 0, 2, 5.0, 3.0, 9.0, values.copy(), values.copy(), values.copy())
    points_f32 = points.astype(np.float32)
    densify(points_f32, points_f32.copy(), values, 8)
    densify_subdiv(points_f32, 1.5)
    nearby_bridge_pairs(np.zeros((2, 4), np.float64), 10.0)
    mask_points_f32(gray)
    coords_to_points_f32(values, values)
    center_points_f32(points_f32)
    pick_from_axis(points_f32, points_f32, points_f32[0], 0.25, 1.0, gray.astype(np.float32))
    linefit_scores_sorted(points, values, points, 0, 2, 5.0, 3.0, 9.0,
                          values.copy(), values.copy(), values.copy())
    for frame in (gray, gray[:, :4]):
        bridge_over_cap(frame, 1.0, 1.0, 2.0, 0.4, 2, 20.0)
        bridge_margin(frame, 1.0, 1.0, 2.0, 0.4, 2, 20.0, (1.0, 2.0))
        trace_ridge(frame, 1.0, 1.0, 0.5, 0.5, 20.0, 2, (1.0, 2.0),
                    2.0, 2.0, 5.0, 20.0, 55.0, 0.65, 2, 3)
    skeleton_length(gray > 0, values)
    component_hull_points(gray > 0)
    black_lut = lut > 0.35
    for image, mask in ((bgr, gray), (bgr[:, :4], gray[:, :4])):
        local_absorbance(image, image, lut)
        contiguous = np.empty(mask.shape, np.uint8)
        strided = np.empty((mask.shape[0], mask.shape[1] + 1), np.uint8)[:, :-1]
        for colored in (contiguous, strided):
            for black in (contiguous, strided):
                foreign_seeds(image, image, mask, colored, colored, black, lut, black_lut,
                              np.float32(0.07), np.float32(0.08))
        for mask_layout in (contiguous, strided):
            mask_layout.fill(0)
            window_histograms(image, mask_layout)
            window_histograms_rows(image, mask_layout, 0, mask_layout.shape[0])
    for src_gray in (gray, gray[:, :4]):
        fill_gray_rows(src_gray, gray, 0, 0, np.uint8(0), np.empty_like(src_gray), 0, gray.shape[0])

    bridge_array = np.stack([points, points])
    bridge_indices = np.array([[0, 1]], dtype=np.int64)
    for frame in (gray, gray[:, :4]):
        bridge_pairs(frame, bridge_array, np.array([2, 2], np.int64), np.zeros(2, np.bool_),
                     bridge_indices, values.copy(), values.copy(), np.zeros(2), np.zeros(2, np.uint8),
                     0, 1, 5.0, 20.0, 12.0, (1.0, 2.0))
    stats = np.array([[0, 0, 8, 8, 64]], dtype=np.int32)
    labels = np.zeros(gray.shape, np.int32)
    cvmask = gray > 0
    for density_area in (0, 9):
        component_gate(labels, stats, values, gray, cvmask, gray, gray.astype(np.uint16),
                       density_area, 0.1, 30.0, gray[0].copy(), 0, 2)
    boxes = np.zeros((2, 4), np.float64)
    nearby_box_roots(boxes.astype(np.int32), 10)
    contained_boxes(boxes, values, 0.8)
    trace_context(boxes, (0.0, 0.0, 4.0, 4.0), 3.0)
    percentile_u8_roi(gray[::2, ::2], 60.0)
    for values in (gray[0], gray[0, ::2]):
        percentile_u8_flat(values, 90.0)
    values_f32 = gray[0].astype(np.float32)
    for values in (values_f32, values_f32[::2]):
        median_f32(values)
        percentile_f32(values, 90.0)
    thickest_in_band(points_f32, values_f32[:2], np.float32(0), np.float32(1), gray.astype(np.float32))
    for frame in (gray, gray[:, :4]):
        threshold_pair(frame, frame.copy(), 40, 10, True)

    label_markers(labels, gray, 5, 1)
    seed_pts = np.array([[1, 1], [2, 2]], np.int32)
    seed_offs = np.array([0, 2], np.int64)
    for frame in (gray, gray[:, :4]):
        seed_grow_bfs(frame, frame.copy(), 40, 10, 30, seed_pts, seed_offs)
    pix_bool = gray > 0
    for image in (bgr, bgr[:, :4]):
        pixels = image[:, :, 0].copy() > 0
        component_colors(image, image, pixels, lut, 0, True)
        component_green(image, image, pixels, lut, 0)
        foreign_edge_ratio(image, image, lut, pix_bool, 0, 0, 0, 0, 4, 4, 1, True, 0.03, 1e-6)
        foreign_clutter(image, image, lut, pix_bool, 0, 0, 0, 0, 4, 4, 2, 1, False, True, 0.15, 0.07)
    poly_f64 = np.array([[1.0, 1.0], [2.0, 2.0]], np.float64)
    polygon_inset_status(poly_f64, poly_f64, -1.0)
    bgr_pts = bgr[0]
    saturation_median_u8(bgr_pts)
    median_u8_bgr(bgr_pts)
    saturation_median_u8(bgr[:, 0])
    median_u8_bgr(bgr[:, 0])
