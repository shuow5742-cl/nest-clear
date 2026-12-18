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
def linefit_scores(points, start, stop, seed_max, band, radius, counts, ends, uncertain):
    """Score a contiguous range of anchors, retaining the first endpoint on ties."""
    relative = np.empty_like(points)
    lower_bound = 0
    for i in range(start, stop):
        ax, ay = points[i]
        size = 0
        for k in range(len(points)):
            x, y = points[k, 0] - ax, points[k, 1] - ay
            if abs(x) <= radius and abs(y) <= radius:
                relative[size, 0] = x
                relative[size, 1] = y
                size += 1
        if size < lower_bound:
            continue
        best, end, upper = 0, -1, 0
        for j in range(i + 1, len(points)):
            x, y = points[j, 0] - ax, points[j, 1] - ay
            if abs(x) > seed_max or abs(y) > seed_max:
                continue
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
    pos = (q / 100.0) * (gray.size - 1)
    lo, hi = int(pos), math.ceil(pos)
    seen, low = 0, -1
    for value in range(256):
        seen += histogram[value]
        if lo < seen and low < 0:
            low = value
        if hi < seen:
            return low + (value - low) * (pos - lo)
    return 0.0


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
    contained_boxes(boxes, values, 0.8)
    trace_context(boxes, (0.0, 0.0, 4.0, 4.0), 3.0)
    percentile_u8_roi(gray[::2, ::2], 60.0)

    label_markers(labels, gray, 5, 1)
    for image in (bgr, bgr[:, :4]):
        pixels = image[:, :, 0].copy() > 0
        component_colors(image, image, pixels, lut, 0, True)
        component_green(image, image, pixels, lut, 0)
