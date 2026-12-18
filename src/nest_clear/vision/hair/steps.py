"""The twelve gen1 detection stages and final pick gates."""
from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from . import core
from .config import HairDetectConfig


@dataclass(frozen=True)
class CoreMask:
    """保存整图坐标下毛芯外接框及原始像素，保留轮廓内的孔洞。"""

    bbox: tuple[int, int, int, int]
    pixels: bytes = field(repr=False)
    contrast: bytes | None = field(default=None, repr=False)

    def array(self) -> np.ndarray:
        """用外接框还原只读的局部掩膜视图。"""
        x1, y1, x2, y2 = self.bbox
        return np.frombuffer(self.pixels, np.uint8).reshape(y2 - y1, x2 - x1)

    def contains(self, point: tuple[float, float]) -> bool:
        """检查整图坐标是否落在毛芯的实心像素上。"""
        x, y = map(round, point)
        x1, y1, x2, y2 = self.bbox
        return x1 <= x < x2 and y1 <= y < y2 and bool(self.array()[y - y1, x - x1])

    def contrast_array(self) -> np.ndarray:
        """还原重算扎点所需的同坐标顶帽反差。"""
        return np.frombuffer(self.contrast, np.float32).reshape(self.array().shape)


@dataclass(frozen=True)
class HairCandidate:
    pick_uv: tuple[float, float]
    angle_deg: float | None
    polygon: tuple[tuple[int, int], ...]
    bbox: tuple[float, float, float, float]
    identity_uv: tuple[float, float]
    length_px: float
    area_px: int
    gray_ratio: float | None
    dark_frac: float | None
    paleness_unmeasurable_reason: str | None
    source: str
    core_mask: CoreMask | None = None


def gen1_pixel_gates(c: HairCandidate, cfg: HairDetectConfig) -> tuple[bool, str | None]:
    ppm = 1000.0 / cfg.um_per_px
    length = round(cfg.min_length_mm * ppm)
    area = round(cfg.min_area_mm2 * ppm * ppm)
    width = round(cfg.min_width_mm * ppm)
    by_len = c.length_px >= length
    by_area = c.area_px >= area
    by_width = width <= 0 or c.length_px <= 0 or c.area_px / c.length_px >= width
    if not by_len or not by_area:
        return False, 'short'
    if not by_width:
        return False, 'thin'
    if ((cfg.max_gray_ratio > 0 and c.gray_ratio is not None and c.gray_ratio > cfg.max_gray_ratio)
            or (cfg.min_dark_frac > 0 and c.dark_frac is not None and c.dark_frac < cfg.min_dark_frac)):
        return False, 'pale'
    return True, None


def detect_candidates(image_bgr: np.ndarray, cfg: HairDetectConfig, *,
                      timings_ms: dict[str, float] | None = None,
                      stage_callback=None,
                      roi: tuple[int, int, int, int] | None = None) -> list[HairCandidate]:
    """Detect with an already scaled config, optionally limiting output to candidates touching an ROI.

    Keep the whole input for luminance, links, line-fit competition and component labels.
    A candidate's complete geometry is needed even when only part of it crosses the ROI.
    """
    if roi is not None and (roi[0] >= roi[2] or roi[1] >= roi[3]):
        return []
    region = core._BBox(*roi) if roi is not None else None
    started = perf_counter() if timings_ms is not None else 0.0
    def mark(name):
        nonlocal started
        if stage_callback is not None:
            stage_callback(name, tuple(tuple(map(tuple, c.polygon_xy)) for c in clumps if c.polygon_xy))
        if timings_ms is not None:
            now = perf_counter()
            timings_ms[name] = (now - started) * 1000.0
            started = now
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    bg60 = (core._percentile_u8(gray[::4, ::4], 60) if gray.dtype == np.uint8
            else float(np.percentile(gray[::4, ::4], 60)))
    dark_max = int(max(35, min(cfg.hair_dark_max, bg60 - cfg.core_bg_margin)))
    mask = (cv2.threshold(gray, dark_max - 1, 255, cv2.THRESH_BINARY_INV)[1]
            if dark_max > 0 else np.zeros_like(gray))
    dark_mask = mask if gray.dtype == np.uint8 else None
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, core._ones_kernel(cfg.dark_open_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, core._ones_kernel(cfg.dark_close_k))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clip_at = min(255, round(bg60))
    blur_future = None
    if len(contours) >= 16 and cfg.worker_threads > 1:
        clipped = np.minimum(gray, np.uint8(clip_at))
        blur_future = core._get_pool(cfg.worker_threads).submit(lambda: cv2.subtract(core._blur_background(clipped, cfg=cfg), gray))
    def dark_clump(contour):
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            return None
        sub = np.zeros((h, w), np.uint8)
        cv2.drawContours(sub, [contour - [x, y]], -1, 255, -1)
        coords = np.nonzero(sub)
        if not len(coords[0]):
            return None
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        px, py, _, angle = core._hair_pick_point(sub, dist, cfg=cfg, coords=coords)
        return core.HairClump(pick_point_xy=(float(px + x), float(py + y)),
            bbox=core._BBox(float(x), float(y), float(x + w), float(y + h)),
            polygon_xy=core._polygon_xy(contour),
            confidence=float(min(1.0, area / cfg.hair_area_norm)), mask_area=int(area),
            pick_angle_deg=angle, object_type=core.HAIR_TYPE)
    clumps = [c for c in core._parallel_map_chunks(dark_clump, contours, workers=cfg.worker_threads)
              if c is not None]
    if blur_future is not None:
        line_dark = blur_future.result()
    else:
        clipped = np.minimum(gray, np.uint8(clip_at))
        line_dark = cv2.subtract(core._blur_background(clipped, cfg=cfg), gray)
    mark("dark_core")
    covered = np.zeros(gray.shape, np.uint8)
    for det in clumps:
        if det.polygon_xy:
            cv2.fillPoly(covered, [np.asarray(det.polygon_xy, np.int32)], 255)
    dilate_ker = core._ones_kernel(cfg.covered_dilate_k)
    covered_bool = cv2.dilate(covered, dilate_ker) > 0
    before_line = len(clumps)
    clumps.extend(core._line_hairs(gray, covered_bool, line_dark, bg_ceiling=int(bg60), cfg=cfg, measure_thickness=False))
    mark("line")
    if len(clumps) > before_line:
        added_line = False
        for det in clumps[before_line:]:
            if det.pick_method == 'cv-line' and det.polygon_xy:
                cv2.fillPoly(covered, [np.asarray(det.polygon_xy, np.int32)], 255)
                added_line = True
        if added_line:
            covered_bool = cv2.dilate(covered, dilate_ker) > 0
    clumps.extend(core._fiber_density_clumps(gray, line_dark, covered_bool, bg_ceiling=int(bg60), cfg=cfg, measure_thickness=False))
    mark("fiber")
    shape = image_bgr.shape[:2]
    global_bg = bg60
    clumps = core._bridge_link_clumps(clumps, gray, shape, cfg=cfg, bg60=global_bg)
    mark("bridge")
    clumps = core._linefit_link_clumps(clumps, gray, shape, dark_max=dark_max, cfg=cfg, bg60=global_bg,
                                       dark_mask=dark_mask)
    mark("linefit")
    clumps = core._merge_nearby_clumps(clumps, shape, cfg=cfg)
    mark("merge")
    clumps = core._suppress_contained(clumps, cfg=cfg)
    mark("suppress_before")
    clumps = core._seed_grow_clumps(clumps, gray, shape, dark_max=dark_max, cfg=cfg, roi=region,
                                  background=(clip_at, line_dark), measure_thickness=False)
    mark("seed_grow")
    if region is not None:
        context = core._trace_context_indices([c.bbox for c in clumps], region, cfg=cfg)
        clumps = [clumps[i] for i in context]
    # A trace that keeps its polygon also keeps its length after pick refinement.
    lengths = {}
    def measured_length(clump):
        polygon = clump.polygon_xy
        key = (id(polygon), clump.mask_area, clump.bbox)
        entry = lengths.get(key)
        if entry is None:
            entry = (polygon, core._clump_length_px(clump, cfg=cfg))
            lengths[key] = entry
        return entry[1]

    clumps = core._axis_trace_extend(clumps, gray, shape, cfg=cfg, bg60=global_bg,
                                    measured_length=measured_length)
    mark("axis_trace")
    clumps = core._suppress_contained(clumps, cfg=cfg)
    mark("suppress_after")
    if region is not None:
        clumps = [c for c in clumps if c.bbox.intersects(region)]
    clumps = core._refine_pick_points(clumps, gray, line_dark, cfg=cfg)
    mark("refine")
    clumps.sort(key=lambda c: -c.mask_area)

    def build_candidate(c: core.HairClump) -> HairCandidate:
        ratio, fraction, reason = core.clump_paleness(c, gray, cfg=cfg)
        bbox = (c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2)
        return HairCandidate(
            c.pick_point_xy, c.pick_angle_deg, tuple(map(tuple, c.polygon_xy)),
            bbox, ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
            measured_length(c), c.mask_area, ratio, fraction,
            reason, c.pick_method,
        )

    result = core._parallel_map_chunks(build_candidate, clumps, workers=cfg.worker_threads)
    mark("relabel_output")
    return result
