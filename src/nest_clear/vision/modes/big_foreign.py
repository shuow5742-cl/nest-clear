"""7939591 的粗拍异物框算法，供大毛模式显示。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..foreign import BBox, ForeignKind, ForeignObject
from ..hair import _kernels, core

if TYPE_CHECKING:
    from nest_clear.config import BigForeignDetectorConfig

# 像素参数按参考图的 26.25 µm/px 固定，物理尺寸用调用方的尺度换算。
INSET_EROSION_PX = 15
_BACKGROUND_SCALE = 0.125
_BACKGROUND_MEDIAN_PX = 21
_BLUR_SIGMA_PX = 1.0
_INTENSITY_OFFSET = 2
_MIN_COMPONENT_AREA_PX = 8
_COLOR_CLOSE_PX = 5
_COLOR_EDGE_PADDING_PX = 5
_COLOR_EDGE_KERNEL_PX = 9
_CLUTTER_PADDING_PX = 16
_CLUTTER_OUTER_PX = 31
_BLACK_CLUTTER_INNER_PX = 11
_COLOR_SEED = 0.07
_COLOR_SEED_LIGHT = 0.08
_COLOR_EDGE_MIN = 0.03
_MIN_COLOR_EDGE_SUM = 1e-6
_MIN_ABSORBANCE_DIVISOR = 0.02
_COLOR_PERCENTILE = 90
_COLOR_REPORT_MIN = 0.14
_COLOR_CLUTTER_DARKNESS = 0.15
_CLEAN_CLUTTER = 0.04
_NORMAL_CLUTTER = 0.12
_BLACK_SEED = 0.35
_BLACK_PERCENTILE = 95
_BLACK_REPORT_MIN = 0.6
_BLACK_CLUTTER_DARKNESS = 0.12

# uint8 前景与背景只有 256×256 种取值，预计算表与原 float32 对数逐位一致。
_FG_U8 = np.arange(256, dtype=np.float32)[:, None] + _INTENSITY_OFFSET
_BG_U8 = np.arange(256, dtype=np.float32)[None, :] + _INTENSITY_OFFSET
_ABSORBANCE_LUT = -np.log(_FG_U8 / _BG_U8)
_AB_GT_BLACK_LUT = _ABSORBANCE_LUT > _BLACK_SEED
_MEDIAN_F32 = _kernels.median_f32 if _kernels.njit is not None else np.median
# 部分 NumPy 版本在强标量提升下会将 float32 插值结果提升为 float64，此时回退使用 np.percentile。
_PERCENTILE_F32 = (_kernels.percentile_f32 if _kernels.njit is not None
                   and np.percentile(np.zeros(2, np.float32), 90).dtype == np.float32 else np.percentile)

_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_COLOR_CLOSE_PX, _COLOR_CLOSE_PX))
_KERNEL_ONES = {
    size: np.ones((size, size), np.uint8)
    for size in (_COLOR_EDGE_KERNEL_PX, _CLUTTER_OUTER_PX, _BLACK_CLUTTER_INNER_PX)
}
@dataclass(frozen=True)
class _Component:
    bbox: BBox
    pixels: np.ndarray
    length_mm: float
    area_mm2: float

    @property
    def slices(self) -> tuple[slice, slice]:
        x1, y1, x2, y2 = self.bbox
        return slice(y1, y2), slice(x1, x2)

    def neighborhood(self, shape: tuple[int, int], padding: int) -> tuple[tuple[slice, slice], np.ndarray]:
        """将单个连通域放进带邻域的局部掩膜，坐标裁到整图范围。"""
        x1, y1, x2, y2 = self.bbox
        left, top = max(0, x1 - padding), max(0, y1 - padding)
        right, bottom = min(shape[1], x2 + padding), min(shape[0], y2 + padding)
        patch = np.zeros((bottom - top, right - left), np.uint8)
        patch[y1 - top:y2 - top, x1 - left:x2 - left] = self.pixels
        return (slice(top, bottom), slice(left, right)), patch


def _absorbance(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """用内框各通道的低分辨率中值背景归一，得到负对数透光率。"""
    blurred = cv2.GaussianBlur(image, (0, 0), _BLUR_SIGMA_PX)
    small = cv2.resize(blurred, None, fx=_BACKGROUND_SCALE, fy=_BACKGROUND_SCALE, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    backgrounds = []
    for channel in cv2.split(small):
        channel[~inside] = int(np.median(channel[inside]))
        backgrounds.append(cv2.medianBlur(channel, _BACKGROUND_MEDIAN_PX))
    background = cv2.resize(cv2.merge(backgrounds), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    foreground = blurred.astype(np.float32) + _INTENSITY_OFFSET
    background = background.astype(np.float32) + _INTENSITY_OFFSET
    return -np.log(foreground / background)


def _components(seeds: np.ndarray, mm_per_px: float, min_length_mm: float) -> Iterator[_Component]:
    """按连通域的最小旋转外接矩形长边筛选，长或粗达到门限即可。"""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area < _MIN_COMPONENT_AREA_PX:
            continue
        pixels = labels[y:y + height, x:x + width] == index
        points = np.argwhere(pixels)[:, ::-1].astype(np.float32)
        _, sides, _ = cv2.minAreaRect(points)
        length = (max(sides) + 1) * mm_per_px
        if length >= min_length_mm:
            yield _Component((x, y, x + width, y + height), pixels, length, area * mm_per_px * mm_per_px)


def _dilated(mask: np.ndarray, size: int) -> np.ndarray:
    kernel = _KERNEL_ONES.get(size)
    if kernel is None:
        kernel = np.ones((size, size), np.uint8)
    return cv2.dilate(mask, kernel) > 0


def _clutter(component: _Component, clutter_pixels: np.ndarray, inner_px: int) -> float:
    """统计外环中暗纹的比例，排除异物本身及其紧邻像素。"""
    region, patch = component.neighborhood(clutter_pixels.shape, _CLUTTER_PADDING_PX)
    ring = _dilated(patch, _CLUTTER_OUTER_PX) & ~_dilated(patch, inner_px)
    surrounding = clutter_pixels[region][ring]
    return float(surrounding.mean()) if surrounding.size else float("nan")


def _color_edge_ratio(component: _Component, chroma: np.ndarray) -> float:
    """折光色边常在相邻位置产生反向色差，比较两种色差的总量。"""
    region, patch = component.neighborhood(chroma.shape, _COLOR_EDGE_PADDING_PX)
    nearby = chroma[region][_dilated(patch, _COLOR_EDGE_KERNEL_PX)]
    opposing = -nearby[nearby < -_COLOR_EDGE_MIN].sum()
    matching = nearby[nearby > _COLOR_EDGE_MIN].sum()
    return float(opposing / max(matching, _MIN_COLOR_EDGE_SUM))


def _colored(chroma: np.ndarray, absorbed: np.ndarray, transmitted: np.ndarray,
             darkness: np.ndarray, inside: np.ndarray, mm_per_px: float,
             kind: ForeignKind, config: BigForeignDetectorConfig) -> Iterator[ForeignObject]:
    """色素优先吸收某一通道，灰色燕丝和气泡在各通道近似同比变暗。"""
    seeds = ((chroma > _COLOR_SEED) & (absorbed > _COLOR_SEED_LIGHT) & inside).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_COLOR_CLOSE_PX, _COLOR_CLOSE_PX))
    closed = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, kernel)
    clutter_pixels = (darkness > _COLOR_CLUTTER_DARKNESS) & (chroma < _COLOR_SEED)
    for component in _components(closed, mm_per_px, config.min_length_mm):
        region, pixels = component.slices, component.pixels
        strength = float(np.percentile(chroma[region][pixels], _COLOR_PERCENTILE))
        median_darkness = float(np.median(darkness[region][pixels]))
        opposing_ratio = _color_edge_ratio(component, chroma)
        divisor = np.maximum(absorbed[region][pixels], _MIN_ABSORBANCE_DIVISOR)
        transmission_ratio = float(np.median(transmitted[region][pixels] / divisor))
        clutter = _clutter(component, clutter_pixels, _COLOR_EDGE_KERNEL_PX)

        threshold = config.blue_strength
        if kind == "brown":
            if clutter < _CLEAN_CLUTTER:
                threshold = config.brown_strength_clean
            elif clutter < _NORMAL_CLUTTER:
                threshold = config.brown_strength_normal
            else:
                threshold = config.brown_strength_cluttered
        if (strength >= threshold and median_darkness >= config.min_darkness
                and opposing_ratio < config.max_color_edge_ratio
                and transmission_ratio < config.max_transmission_ratio
                and strength >= _COLOR_REPORT_MIN):
            yield ForeignObject(kind, component.bbox, component.length_mm, component.area_mm2,
                                strength, median_darkness)


def _boxes_overlap(first: BBox, second: BBox) -> bool:
    """沿用参考的相接即重叠判据，避免同一物体既报彩色又报黑色。"""
    x1, y1, x2, y2 = first
    left, top, right, bottom = second
    return not (x2 < left or right < x1 or y2 < top or bottom < y1)


def _black(minimum: np.ndarray, darkness: np.ndarray, inside: np.ndarray, mm_per_px: float,
           colored: tuple[ForeignObject, ...], config: BigForeignDetectorConfig) -> Iterator[ForeignObject]:
    """黑异物连最透光通道也有强吸收，孤立时周围暗纹少。"""
    seeds = ((minimum > _BLACK_SEED) & inside).astype(np.uint8)
    clutter_pixels = np.abs(darkness) > _BLACK_CLUTTER_DARKNESS
    retained_boxes = [obj.bbox for obj in colored]
    for component in _components(seeds, mm_per_px, config.min_length_mm):
        strength = float(np.percentile(minimum[component.slices][component.pixels], _BLACK_PERCENTILE))
        if strength < _BLACK_REPORT_MIN:
            continue
        clutter = _clutter(component, clutter_pixels, _BLACK_CLUTTER_INNER_PX)
        if (strength > config.black_strength and clutter < config.black_max_clutter
                and component.length_mm < config.black_max_length_mm
                and not any(_boxes_overlap(bbox, component.bbox) for bbox in retained_boxes)):
            retained_boxes.append(component.bbox)
            yield ForeignObject("black", component.bbox, component.length_mm, component.area_mm2, strength, strength)


def _background_and_blur(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算高斯模糊前景图及内框低分辨率中值背景图。"""
    blurred = cv2.GaussianBlur(image, (0, 0), _BLUR_SIGMA_PX)
    small = cv2.resize(blurred, None, fx=_BACKGROUND_SCALE, fy=_BACKGROUND_SCALE, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    channels = cv2.split(small)

    def blur_channel(channel: np.ndarray) -> np.ndarray:
        samples = channel[inside]
        channel[~inside] = int(core._median_u8(samples) if samples.size else np.median(samples))
        return cv2.medianBlur(channel, _BACKGROUND_MEDIAN_PX)

    backgrounds = [blur_channel(ch) for ch in channels]
    background = cv2.resize(cv2.merge(backgrounds), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return blurred, background


def _local_abs_u8(blurred: np.ndarray, background: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fg = blurred[y0:y1, x0:x1]
    bg = background[y0:y1, x0:x1]
    if _kernels.njit is not None:
        return _kernels.local_absorbance(fg, bg, _ABSORBANCE_LUT)
    return (
        _ABSORBANCE_LUT[fg[:, :, 0], bg[:, :, 0]],
        _ABSORBANCE_LUT[fg[:, :, 1], bg[:, :, 1]],
        _ABSORBANCE_LUT[fg[:, :, 2], bg[:, :, 2]],
    )


def _component_length_mm(pixels: np.ndarray, mm_per_px: float) -> float:
    if _kernels.njit is None:
        ys, xs = np.nonzero(pixels)
        points = np.column_stack((xs, ys)).astype(np.float32)
    else:
        points = _kernels.component_hull_points(pixels)
    _, sides, _ = cv2.minAreaRect(points)
    return (max(sides) + 1) * mm_per_px


def _detect_foreign_u8(image: np.ndarray, mask: np.ndarray, mm_per_px: float,
                       config: BigForeignDetectorConfig) -> tuple[ForeignObject, ...]:
    """用 uint8 查表和局部块计算替代整图 float32 分配，结果与原算法逐帧一致。"""
    h, w = mask.shape[:2]
    blurred, background = _background_and_blur(image, mask)
    if blurred.dtype != np.uint8 or background.dtype != np.uint8:
        blue, green, red = cv2.split(-np.log((blurred.astype(np.float32) + _INTENSITY_OFFSET)
                                             / (background.astype(np.float32) + _INTENSITY_OFFSET)))
        chroma = blue - red
        darkness = (blue + green + red) / 3
        inside = mask > 0
        colored = (
            *_colored(chroma, blue, red, darkness, inside, mm_per_px, "brown", config),
            *_colored(-chroma, red, blue, darkness, inside, mm_per_px, "blue", config),
        )
        minimum = cv2.min(cv2.min(blue, green), red)
        return (*colored, *_black(minimum, darkness, inside, mm_per_px, colored, config))

    mx, my, mw, mh = cv2.boundingRect(mask)
    if mw <= 0 or mh <= 0:
        return ()

    # 在掩膜外接矩形的基础上四边各扩 _COLOR_CLOSE_PX + 1，并将起点对齐到偶数像素，使超像素 CCL 顺序与整图一致。
    pad_c = _COLOR_CLOSE_PX + 1
    ox = max(0, mx - pad_c) & ~1
    oy = max(0, my - pad_c) & ~1
    ox2 = min(w, mx + mw + pad_c)
    oy2 = min(h, my + mh + pad_c)
    cw, ch_box = ox2 - ox, oy2 - oy
    ix0, iy0 = mx - ox, my - oy
    bx = mx & ~1
    by = my & ~1
    bw = mx + mw - bx
    bh = my + mh - by

    seeds_brown = np.zeros((ch_box, cw), np.uint8)
    seeds_blue = np.zeros((ch_box, cw), np.uint8)
    seeds_black = np.zeros((bh, bw), np.uint8)

    f_s = blurred[my:my + mh, mx:mx + mw]
    b_s = background[my:my + mh, mx:mx + mw]
    mask_roi = mask[my:my + mh, mx:mx + mw]
    brown_roi = seeds_brown[iy0:iy0 + mh, ix0:ix0 + mw]
    blue_roi = seeds_blue[iy0:iy0 + mh, ix0:ix0 + mw]
    black_roi = seeds_black[my - by:bh, mx - bx:bw]
    if _kernels.njit is not None:
        _kernels.foreign_seeds(
            f_s, b_s, mask_roi, brown_roi, blue_roi, black_roi, _ABSORBANCE_LUT, _AB_GT_BLACK_LUT,
            np.float32(_COLOR_SEED), np.float32(_COLOR_SEED_LIGHT))
    else:
        m_s = mask_roi > 0
        bfg, gfg, rfg = f_s[:, :, 0], f_s[:, :, 1], f_s[:, :, 2]
        bbg, gbg, rbg = b_s[:, :, 0], b_s[:, :, 1], b_s[:, :, 2]
        bl = _ABSORBANCE_LUT[bfg, bbg]
        rd = _ABSORBANCE_LUT[rfg, rbg]
        ch = bl - rd
        brown_roi[:] = (ch > _COLOR_SEED) & (bl > _COLOR_SEED_LIGHT) & m_s
        blue_roi[:] = (-ch > _COLOR_SEED) & (rd > _COLOR_SEED_LIGHT) & m_s
        black_roi[:] = (
            _AB_GT_BLACK_LUT[bfg, bbg] & _AB_GT_BLACK_LUT[gfg, gbg] & _AB_GT_BLACK_LUT[rfg, rbg] & m_s
        )

    min_len_px_minus_1 = config.min_length_mm / mm_per_px - 1.0
    k9 = _KERNEL_ONES[_COLOR_EDGE_KERNEL_PX]
    k31 = _KERNEL_ONES[_CLUTTER_OUTER_PX]
    k11 = _KERNEL_ONES[_BLACK_CLUTTER_INNER_PX]

    def run_colored(seeds: np.ndarray, kind: ForeignKind) -> list[ForeignObject]:
        closed = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        if count <= 1:
            return []
        areas = stats[1:, cv2.CC_STAT_AREA]
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        valid = np.flatnonzero((areas >= _MIN_COMPONENT_AREA_PX) & (np.hypot(widths, heights) >= min_len_px_minus_1)) + 1
        if not len(valid):
            return []
        threshold = config.blue_strength if kind != "brown" else None
        strength_floor = max(_COLOR_REPORT_MIN, threshold) if threshold is not None else _COLOR_REPORT_MIN
        out: list[ForeignObject] = []
        for index in valid:
            lx, ly, width, height, area = map(int, stats[int(index)])
            gx, gy = lx + ox, ly + oy
            pixels = labels[ly:ly + height, lx:lx + width] == int(index)
            fg_sub = blurred[gy:gy + height, gx:gx + width]
            bg_sub = background[gy:gy + height, gx:gx + width]
            if _kernels.njit is not None:
                bl, rd, ch_vals, highest = _kernels.component_colors(
                    fg_sub, bg_sub, pixels, _ABSORBANCE_LUT, area, kind == "brown")
            else:
                bl = _ABSORBANCE_LUT[fg_sub[:, :, 0], bg_sub[:, :, 0]][pixels]
                rd = _ABSORBANCE_LUT[fg_sub[:, :, 2], bg_sub[:, :, 2]][pixels]
                ch_vals = bl - rd if kind == "brown" else rd - bl
                highest = float(ch_vals.max())
            if highest < strength_floor:
                continue
            strength = float(_PERCENTILE_F32(ch_vals, float(_COLOR_PERCENTILE)))
            if strength < strength_floor:
                continue
            length = _component_length_mm(pixels, mm_per_px)
            if length < config.min_length_mm:
                continue
            if _kernels.njit is not None:
                gr = _kernels.component_green(fg_sub, bg_sub, pixels, _ABSORBANCE_LUT, area)
            else:
                gr = _ABSORBANCE_LUT[fg_sub[:, :, 1], bg_sub[:, :, 1]][pixels]
            dk = (bl + gr + rd) / 3
            median_darkness = float(_MEDIAN_F32(dk))
            if median_darkness < config.min_darkness:
                continue
            ab, tr = (bl, rd) if kind == "brown" else (rd, bl)
            divisor = np.maximum(ab, _MIN_ABSORBANCE_DIVISOR)
            transmission_ratio = float(_MEDIAN_F32(tr / divisor))
            if transmission_ratio >= config.max_transmission_ratio:
                continue
            ep = _COLOR_EDGE_PADDING_PX
            l_e, t_e = max(0, gx - ep), max(0, gy - ep)
            r_e, b_e = min(w, gx + width + ep), min(h, gy + height + ep)
            if _kernels.njit is not None:
                edge_ratio = _kernels.foreign_edge_ratio(
                    blurred, background, _ABSORBANCE_LUT, pixels, gx, gy,
                    l_e, t_e, r_e, b_e, _COLOR_EDGE_KERNEL_PX // 2,
                    kind == "brown", _COLOR_EDGE_MIN, _MIN_COLOR_EDGE_SUM)
                if abs(edge_ratio - config.max_color_edge_ratio) <= 1e-4:
                    bl_e, _gr_e, rd_e = _local_abs_u8(blurred, background, t_e, b_e, l_e, r_e)
                    ch_e = (bl_e - rd_e) if kind == "brown" else (rd_e - bl_e)
                    patch_e = np.zeros((b_e - t_e, r_e - l_e), np.uint8)
                    patch_e[gy - t_e:gy + height - t_e, gx - l_e:gx + width - l_e] = pixels
                    nearby = ch_e[cv2.dilate(patch_e, k9) > 0]
                    opposing = -nearby[nearby < -_COLOR_EDGE_MIN].sum()
                    matching = nearby[nearby > _COLOR_EDGE_MIN].sum()
                    edge_ratio = float(opposing / max(matching, _MIN_COLOR_EDGE_SUM))
                if edge_ratio >= config.max_color_edge_ratio:
                    continue
                cp = _CLUTTER_PADDING_PX
                l_c, t_c = max(0, gx - cp), max(0, gy - cp)
                r_c, b_c = min(w, gx + width + cp), min(h, gy + height + cp)
                clutter = _kernels.foreign_clutter(
                    blurred, background, _ABSORBANCE_LUT, pixels, gx, gy,
                    l_c, t_c, r_c, b_c, _CLUTTER_OUTER_PX // 2, _COLOR_EDGE_KERNEL_PX // 2,
                    False, kind == "brown", _COLOR_CLUTTER_DARKNESS, _COLOR_SEED)
            else:
                cp = _CLUTTER_PADDING_PX
                l_c, t_c = max(0, gx - cp), max(0, gy - cp)
                r_c, b_c = min(w, gx + width + cp), min(h, gy + height + cp)
                bl_c, gr_c, rd_c = _local_abs_u8(blurred, background, t_c, b_c, l_c, r_c)
                ch_c = (bl_c - rd_c) if kind == "brown" else (rd_c - bl_c)
                dk_c = (bl_c + gr_c + rd_c) / 3
                patch_e = np.zeros((b_e - t_e, r_e - l_e), np.uint8)
                patch_e[gy - t_e:gy + height - t_e, gx - l_e:gx + width - l_e] = pixels
                nearby = ch_c[t_e - t_c:b_e - t_c, l_e - l_c:r_e - l_c][cv2.dilate(patch_e, k9) > 0]
                opposing = -nearby[nearby < -_COLOR_EDGE_MIN].sum()
                matching = nearby[nearby > _COLOR_EDGE_MIN].sum()
                if float(opposing / max(matching, _MIN_COLOR_EDGE_SUM)) >= config.max_color_edge_ratio:
                    continue
                patch_c = np.zeros((b_c - t_c, r_c - l_c), np.uint8)
                patch_c[gy - t_c:gy + height - t_c, gx - l_c:gx + width - l_c] = pixels
                ring = (cv2.dilate(patch_c, k31) > 0) & ~(cv2.dilate(patch_c, k9) > 0)
                surrounding = ((dk_c > _COLOR_CLUTTER_DARKNESS) & (ch_c < _COLOR_SEED))[ring]
                clutter = float(surrounding.mean()) if surrounding.size else float("nan")
            if kind == "brown":
                th = (config.brown_strength_clean if clutter < _CLEAN_CLUTTER else
                      config.brown_strength_normal if clutter < _NORMAL_CLUTTER else
                      config.brown_strength_cluttered)
                if strength < th:
                    continue
            out.append(ForeignObject(kind, (gx, gy, gx + width, gy + height), length,
                                     area * mm_per_px * mm_per_px, strength, median_darkness))
        return out

    def run_black() -> list[tuple[BBox, float, float, float]]:
        count_b, labels_b, stats_b, _ = cv2.connectedComponentsWithStats(seeds_black)
        if count_b <= 1:
            return []
        areas = stats_b[1:, cv2.CC_STAT_AREA]
        widths = stats_b[1:, cv2.CC_STAT_WIDTH]
        heights = stats_b[1:, cv2.CC_STAT_HEIGHT]
        valid = np.flatnonzero((areas >= _MIN_COMPONENT_AREA_PX) & (np.hypot(widths, heights) >= min_len_px_minus_1)) + 1
        if not len(valid):
            return []
        blacks: list[tuple[BBox, float, float, float]] = []
        black_floor = max(_BLACK_REPORT_MIN, config.black_strength)
        for index in valid:
            lx, ly, width, height, area = map(int, stats_b[int(index)])
            gx, gy = lx + bx, ly + by
            pixels = labels_b[ly:ly + height, lx:lx + width] == int(index)
            bl, gr, rd = _local_abs_u8(blurred, background, gy, gy + height, gx, gx + width)
            mn = cv2.min(cv2.min(bl, gr), rd)
            mn_vals = mn[pixels]
            if float(mn_vals.max()) < black_floor:
                continue
            strength = float(_PERCENTILE_F32(mn_vals, float(_BLACK_PERCENTILE)))
            if strength < _BLACK_REPORT_MIN or strength <= config.black_strength:
                continue
            length = _component_length_mm(pixels, mm_per_px)
            if length < config.min_length_mm or length >= config.black_max_length_mm:
                continue
            cp = _CLUTTER_PADDING_PX
            l_c, t_c = max(0, gx - cp), max(0, gy - cp)
            r_c, b_c = min(w, gx + width + cp), min(h, gy + height + cp)
            if _kernels.njit is not None:
                clutter = _kernels.foreign_clutter(
                    blurred, background, _ABSORBANCE_LUT, pixels, gx, gy,
                    l_c, t_c, r_c, b_c, _CLUTTER_OUTER_PX // 2, _BLACK_CLUTTER_INNER_PX // 2,
                    True, False, _BLACK_CLUTTER_DARKNESS, 0.0)
            else:
                bl_c, gr_c, rd_c = _local_abs_u8(blurred, background, t_c, b_c, l_c, r_c)
                dk_c = (bl_c + gr_c + rd_c) / 3
                patch_c = np.zeros((b_c - t_c, r_c - l_c), np.uint8)
                patch_c[gy - t_c:gy + height - t_c, gx - l_c:gx + width - l_c] = pixels
                ring = (cv2.dilate(patch_c, k31) > 0) & ~(cv2.dilate(patch_c, k11) > 0)
                surrounding = (np.abs(dk_c) > _BLACK_CLUTTER_DARKNESS)[ring]
                clutter = float(surrounding.mean()) if surrounding.size else float("nan")
            if clutter >= config.black_max_clutter:
                continue
            blacks.append(((gx, gy, gx + width, gy + height), length, area * mm_per_px * mm_per_px, strength))
        return blacks

    colored = (*run_colored(seeds_brown, "brown"), *run_colored(seeds_blue, "blue"))
    black_candidates = run_black()

    retained_boxes = [obj.bbox for obj in colored]
    blacks: list[ForeignObject] = []
    for bbox, length, area_mm2, strength in black_candidates:
        if not any(_boxes_overlap(existing, bbox) for existing in retained_boxes):
            retained_boxes.append(bbox)
            blacks.append(ForeignObject("black", bbox, length, area_mm2, strength, strength))
    return (*colored, *blacks)


def detect_foreign(image: np.ndarray, mask: np.ndarray, um_per_px: float,
                   config: BigForeignDetectorConfig) -> tuple[ForeignObject, ...]:
    """在原图内框掩膜中识别彩色及孤立黑色异物，保留整图像素坐标。"""
    if image.ndim != 3 or image.shape[2] != 3 or not np.any(mask):
        return ()
    mm_per_px = um_per_px / 1000
    if image.dtype == np.uint8:
        return _detect_foreign_u8(image, mask, mm_per_px, config)
    blue, green, red = cv2.split(_absorbance(image, mask))
    chroma = blue - red
    darkness = (blue + green + red) / 3
    inside = mask > 0
    colored = (
        *_colored(chroma, blue, red, darkness, inside, mm_per_px, "brown", config),
        *_colored(-chroma, red, blue, darkness, inside, mm_per_px, "blue", config),
    )
    minimum = cv2.min(cv2.min(blue, green), red)
    return (*colored, *_black(minimum, darkness, inside, mm_per_px, colored, config))
