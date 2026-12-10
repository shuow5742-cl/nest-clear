"""用背景归一后的通道吸光差识别粗拍原图中的异物。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

if TYPE_CHECKING:
    from nest_clear.config import ForeignDetectorConfig

ForeignKind = Literal["brown", "blue", "black"]
BBox = tuple[int, int, int, int]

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


@dataclass(frozen=True)
class ForeignObject:
    """异物的整图外接框和物理测量值，模组坐标由视觉 worker 投影后填入。"""

    kind: ForeignKind
    bbox: BBox
    length_mm: float
    area_mm2: float
    strength: float
    darkness: float
    xyz: tuple[float, float, float] | None = None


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
    return cv2.dilate(mask, np.ones((size, size), np.uint8)) > 0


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
             kind: ForeignKind, config: ForeignDetectorConfig) -> Iterator[ForeignObject]:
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
           colored: tuple[ForeignObject, ...], config: ForeignDetectorConfig) -> Iterator[ForeignObject]:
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


def detect_foreign(image: np.ndarray, mask: np.ndarray, um_per_px: float,
                   config: ForeignDetectorConfig) -> tuple[ForeignObject, ...]:
    """在原图内框掩膜中识别彩色及孤立黑色异物，保留整图像素坐标。"""
    if image.ndim != 3 or image.shape[2] != 3 or not np.any(mask):
        return ()
    mm_per_px = um_per_px / 1000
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
