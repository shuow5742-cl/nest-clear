"""Locate the flat top of a backlit, bottom-connected reference cone in (u, v)."""

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class RefConeConfig:
    # (left, top, right, bottom), exclusive right/bottom. Bottom must cut the cone.
    # By default use the lower 65% of the image, across its full width.
    roi: tuple[int, int, int, int] | None = None
    # Subtract the silhouette from a local bright envelope of this radius.
    background_radius_px: int = 25
    min_contrast: float = 45.0  # gray levels on the 0–255 scale
    min_body_height_px: int = 35  # minimum vertical span for the widening sides
    min_half_angle_deg: float = 7.0  # rejects vertical supports
    max_half_angle_deg: float = 55.0
    max_platform_width_px: float = 48.0  # bounds extrapolation from the virtual vertex
    max_fit_rms_px: float = 2.5  # perpendicular side residual, after outlier rejection


@dataclass(frozen=True)
class RefConeResult:
    ok: bool = False
    diagnostic: str = ''
    point_uv: tuple[float, float] | None = None
    # Each side is (slope, intercept) for u = slope*v + intercept.
    left_side: tuple[float, float] | None = None
    right_side: tuple[float, float] | None = None
    vertex_uv: tuple[float, float] | None = None
    axis_direction: tuple[float, float] | None = None  # unit vector toward the tip
    half_angle_deg: float | None = None
    platform_width_px: float | None = None
    side_rms_px: tuple[float, float] | None = None
    edge_width_px: float | None = None  # median 10–90% width across the sides
    contrast: float | None = None  # median local outside-minus-inside gray levels
    gap_resolvable: bool = False
    elapsed_ms: float = 0.0
    median_point_uv: tuple[float, float] | None = None  # original axis median
    point_std_uv: tuple[float, float] | None = None  # populated for multi-frame results
    identified_frames: int | None = None


def _cross(profile, level, center):
    falling = np.flatnonzero((profile[:-1] >= level) & (profile[1:] < level))
    if not falling.size:
        return None
    i = falling[np.argmin(abs(falling + .5 - center))]
    return float(i + (profile[i] - level) / (profile[i] - profile[i + 1]))


def _side_samples(gray, rows, edge, sign, min_contrast):
    offsets = np.arange(-12, 13)
    x = edge[:, None] + sign * offsets
    valid = (x.min(axis=1) >= 0) & (x.max(axis=1) < gray.shape[1])
    samples = []
    for y, u, values in zip(rows[valid], edge[valid],
                            gray[rows[valid, None], x[valid]].astype(float)):
        back = np.median(values[:5])
        body = np.median(values[-6:])
        contrast = back - body
        if contrast < min_contrast:
            continue
        mid = _cross(values, body + .5 * contrast, 12)
        if mid is None or abs(mid - 12) > 6:
            continue
        outer = _cross(values, body + .9 * contrast, mid)
        inner = _cross(values, body + .1 * contrast, mid)
        width = inner - outer if outer is not None and inner is not None and inner >= outer else np.nan
        samples.append((y, u + sign * (mid - 12), width, contrast))
    return np.asarray(samples).reshape(-1, 4)


def _fit(samples, config):
    if len(samples) < 12:
        return None
    y, x = samples[:, :2].T
    sample = samples[::max(1, math.ceil(len(samples) / 64))]
    low, high = sample[:len(sample)//3], sample[-len(sample)//3:]
    slope = np.median((high[:, 1] - low[:, 1, None]) / (high[:, 0] - low[:, 0, None]))
    intercept = np.median(x - slope * y)
    for _ in range(3):
        residual = x - (slope * y + intercept)
        center = np.median(residual)
        cutoff = np.clip(4 * 1.4826 * np.median(abs(residual - center)), 1.0, 5.0)
        keep = abs(residual - center) <= cutoff
        if keep.sum() < max(12, len(y) * .60) or np.ptp(y[keep]) < config.min_body_height_px / 2:
            return None
        slope, intercept = np.polyfit(y[keep], x[keep], 1)
    rms = np.sqrt(np.mean((x[keep] - (slope * y[keep] + intercept))**2) / (1 + slope**2))
    if rms > config.max_fit_rms_px:
        return None
    return (float(slope), float(intercept)), float(rms), samples[keep, 2:]


def _highest_platform_level(along, offsets, profiles, bg, level, tangent, crossings, min_contrast):
    """Find the shallowest locally supported half-contrast platform edge."""
    half_width = level * tangent
    plateau = (along >= level + 1) & (along <= level + 2.5)
    heights = np.full(len(offsets), np.nan)
    valid = dict(crossings)
    for col in np.flatnonzero(abs(offsets) <= half_width):
        offset = offsets[col]
        if offset not in valid:  # a needle can hide the platform edge
            continue
        heights[col] = valid[offset]
        surface = profiles[plateau, col]
        contrast = bg - np.median(surface)
        # A shallow gray plateau reveals a weak top edge before the profile
        # reaches the darker body. On a blurred ramp keep the deeper estimate.
        if np.ptp(surface) > .18 * np.median(contrast[plateau]):
            continue
        delta = (bg - profiles[:, col]) - .5 * contrast
        lower = max(0, level - 5, abs(offset) / tangent - 3)
        candidates = np.flatnonzero((delta[:-1] <= 0) & (delta[1:] > 0)
                                    & (along[:-1] >= lower) & (along[:-1] <= level + 1)
                                    & (contrast[:-1] >= min_contrast))
        for i in candidates:
            # A one-pixel dark run keeps isolated intensity dips out of the
            # crossing list before the independent cross-column median.
            if np.all(delta[i+1:i+5] > 0):
                height = along[i] - .25 * delta[i] / (delta[i+1] - delta[i])
                heights[col] = min(heights[col], height)
                break
    # A one-column radius median suppresses a single bad column, including
    # at the platform ends. Do not bridge unknown, potentially occluded columns.
    windows = np.lib.stride_tricks.sliding_window_view(heights, 3)
    complete = windows[np.isfinite(windows).all(axis=1)]
    if not len(complete):
        return None
    return min(level, float(np.min(np.median(complete, axis=1))))


def _top(gray, vertex, down, half_angle, config):
    # The top must lie within the fitted wedge, even when a needle connects
    # the cone to the upper edge of the ROI. Sample in axis coordinates.
    across = np.array([down[1], -down[0]])
    tangent = math.tan(half_angle)
    reach = math.ceil(config.max_platform_width_px / (2 * tangent))
    along = np.arange(-16, reach + 17, .25)
    offsets = np.arange(-math.ceil(config.max_platform_width_px / 2) - 4,
                        math.ceil(config.max_platform_width_px / 2) + 5)
    grid = vertex + along[:, None, None] * down + offsets[None, :, None] * across
    if np.any(grid.min(axis=(0, 1)) < 0) or np.any(grid.max(axis=(0, 1)) >= np.array(gray.shape[::-1]) - 1):
        return None
    profiles = cv2.remap(gray.astype(np.float32), grid[:, :, 0].astype(np.float32),
                         grid[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    # Compare with background outside the wedge at the same height. The
    # halfway crossing in each column uses the gray level just inside it.
    outside = abs(offsets)[None, :] > np.maximum(0, along[:, None] * tangent) + 4
    bg = np.array([np.percentile(row[mask], 65) if mask.any() else np.nan
                   for row, mask in zip(profiles, outside)])
    valid_bg = np.isfinite(bg)
    if not valid_bg.any():
        return None
    bg = np.interp(along, along[valid_bg], bg[valid_bg])
    # For each proposed crossing, sample the material 3–6 px farther
    # down the same profile. Referencing the local body keeps central
    # profiles useful even when the virtual vertex is far above the top.
    body_levels = np.median(np.lib.stride_tricks.sliding_window_view(profiles[12:], 13, axis=0), axis=-1)
    crossings = []
    for col, offset in enumerate(offsets):
        entry = abs(offset) / tangent
        if entry > reach:
            continue
        profile = profiles[:, col]
        deficit = bg - profile
        contrast = bg[:len(body_levels)] - body_levels[:, col]
        delta = deficit[:len(contrast)] - .5 * contrast
        candidates = np.flatnonzero((delta[:-1] <= 0) & (delta[1:] > 0) &
                                   (along[:len(delta)-1] >= max(-2, entry - 3)) &
                                   (along[:len(delta)-1] <= reach) &
                                   (contrast[:-1] >= config.min_contrast))
        for i in candidates[::-1]:
            if not (np.mean(deficit[i+1:i+13] > .5 * contrast[i]) >= .8 and
                    np.min(deficit[max(0, i-20):i+1]) <= .25 * contrast[i]):
                continue
            crossings.append((offset, along[i] - .25 * delta[i] / (delta[i+1] - delta[i])))
            break
    if not crossings:
        return None
    x, y = np.asarray(crossings).T
    # A flat surface has multiple aligned crossings interior to the wedge.
    # Side-entry transitions grow with |offset| and fail this support test.
    groups = []
    for level in y:
        interior = abs(x) <= max(1, level * tangent - .5)
        keep = interior & (abs(y - level) <= 1.25)
        if keep.sum() >= 2 and x[keep].min() < 0 < x[keep].max():
            groups.append((int(keep.sum()), -level, keep))
    if not groups:
        return None
    _, _, keep = max(groups, key=lambda item: item[:2])
    level = float(np.median(y[keep]))
    width = 2 * level * tangent
    if not 0 < width <= config.max_platform_width_px:
        return None
    median_top = vertex + level * down
    highest = _highest_platform_level(along, offsets, profiles, bg, level, tangent, crossings, config.min_contrast)
    # Assess the bright separation immediately above the top, including the
    # columns hidden by a touching needle. Shoulders may still locate the top.
    center = abs(offsets) <= max(1, width * .45)
    near = (along >= level - 5) & (along <= level - 1)
    below = (along >= level + 3) & (along <= level + 6)
    dark_contrast = np.median((bg[:, None] - profiles)[below][:, center], axis=0)
    bright_gap = np.min((bg[:, None] - profiles)[near][:, center], axis=0)
    resolvable = bool(np.all(bright_gap <= .25 * np.maximum(dark_contrast, config.min_contrast)))
    if highest is None:
        return median_top, median_top, width, False
    return vertex + highest * down, median_top, width, resolvable


class RefConeDetector:
    def __init__(self, config: RefConeConfig | None = None):
        self.config = config or RefConeConfig()

    def detect(self, gray: np.ndarray) -> RefConeResult:
        start = perf_counter()

        def done(**kwargs):
            return RefConeResult(elapsed_ms=(perf_counter() - start) * 1000, **kwargs)

        if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
            raise ValueError('需要非空 uint8 灰度图')
        h, w = gray.shape
        cfg = self.config
        x0, y0, x1, y1 = cfg.roi or (0, int(h * .35), w, h)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError('标准尖 ROI 超出图像或为空')
        crop = gray[y0:y1, x0:x1]
        size = 2 * cfg.background_radius_px + 1
        envelope = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_RECT, (size, 9)))
        mask = (cv2.subtract(envelope, crop) >= cfg.min_contrast).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 13), np.uint8))
        # Fill only enclosed holes, retaining disconnected components and silhouettes.
        padded = np.pad(mask, 1)
        cv2.floodFill(padded, None, (0, 0), 2)
        mask = (padded[1:-1, 1:-1] != 2).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for idx in np.unique(labels[-1]):
            if idx == 0:
                continue
            x, y, width, height, _ = stats[idx]
            if height < cfg.min_body_height_px or width < 24:
                continue
            comp = labels[y:, x:x+width] == idx
            rows = np.flatnonzero(comp.any(axis=1))
            left = comp[rows].argmax(axis=1) + x
            right = x + width - 1 - comp[rows, ::-1].argmax(axis=1)
            widths = right - left
            base = np.median(widths[-12:])
            narrow = np.flatnonzero(widths < .30 * base)
            # Work upward from the base and stop before the narrow tip/needle.
            first = int(narrow[-1] + 1) if narrow.size else 0
            use = slice(first, -5, 2)
            if len(rows[use]) < 12 or base < 24:
                continue
            lv = _fit(_side_samples(crop, rows[use] + y, left[use], 1, cfg.min_contrast), cfg)
            rv = _fit(_side_samples(crop, rows[use] + y, right[use], -1, cfg.min_contrast), cfg)
            if lv is None or rv is None:
                continue
            (ml, bl), lrms, lquality = lv
            (mr, br), rrms, rquality = rv
            al, ar = math.atan(ml), math.atan(mr)
            half = (ar - al) / 2
            if not cfg.min_half_angle_deg <= math.degrees(half) <= cfg.max_half_angle_deg:
                continue
            vy = (bl - br) / (mr - ml)
            if vy >= y + rows[first] or not -.2 * h <= vy < crop.shape[0]:
                continue
            vertex = np.array([ml * vy + bl + x0, vy + y0])
            angle = (al + ar) / 2
            down = np.array([math.sin(angle), math.cos(angle)])
            quality = np.concatenate((lquality, rquality))
            widths = quality[:, 0]
            geometry = dict(left_side=(ml, bl + x0 - ml * y0),
                            right_side=(mr, br + x0 - mr * y0),
                            vertex_uv=tuple(map(float, vertex)), axis_direction=tuple(map(float, -down)),
                            half_angle_deg=math.degrees(half), side_rms_px=(lrms, rrms),
                            edge_width_px=float(np.nanmedian(widths)) if np.isfinite(widths).any() else None,
                            contrast=float(np.median(quality[:, 1])))
            candidates.append((geometry, _top(gray, vertex, down, half, cfg)))
        if len(candidates) != 1:
            return done(diagnostic='标准尖候选不唯一' if candidates else '未找到可靠的底部锥形轮廓')
        geometry, top = candidates[0]
        if top is None:
            return done(diagnostic='标准尖顶面不可分辨（可能与针尖影像相连）', **geometry)
        point, median_point, width, resolvable = top
        return done(ok=True, diagnostic='标准尖识别成功' if resolvable else '针尖与锥影像相连或间隙不可分辨',
                    point_uv=tuple(map(float, point)), median_point_uv=tuple(map(float, median_point)),
                    platform_width_px=width,
                    gap_resolvable=resolvable, **geometry)
