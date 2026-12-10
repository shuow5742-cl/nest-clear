"""用背景归一后的通道吸光差识别异物和棕色毛芯。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from .hair import HairDetectConfig, scaled
from .hair.core import _hair_pick_point, _skeleton_geodesic_px
from .hair.steps import CoreMask

if TYPE_CHECKING:
    from nest_clear.config import ForeignDetectorConfig

ForeignKind = Literal["brown", "blue", "black"]
BBox = tuple[int, int, int, int]

# 像素参数按参考图的 26.25 µm/px 固定，物理尺寸用调用方的尺度换算。
INSET_EROSION_PX = 15
REFERENCE_MM_PER_PX = 0.02625
_CORE_HAIR_CONFIG = scaled(HairDetectConfig(um_per_px=REFERENCE_MM_PER_PX * 1000))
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
_ANALYSIS_PADDING_PX = _CLUTTER_PADDING_PX + _COLOR_CLOSE_PX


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
    contour: tuple[tuple[int, int], ...] = ()
    pick_uv: tuple[int, int] | None = None
    core_length_mm: float = 0.
    core_area_mm2: float = 0.
    core_width_mm: float = 0.
    aspect: float = 0.
    is_hair: bool = False
    core_mask: CoreMask | None = None


@dataclass(frozen=True)
class _Seed:
    """记录初选框及后续判断色边和弱色时使用的特征。"""

    obj: ForeignObject
    opposing_ratio: float
    clutter: float
    rejection: Literal["edge", "weak", "pale", "fold"] | None


@dataclass(frozen=True)
class _ColorFeatures:
    """描述色素连通域、浓度和清晰度。"""

    saturation: float
    colored_fraction: float
    d90: float
    sharpness: float
    hue_ratio: float


@dataclass(frozen=True)
class _Core:
    """保存毛芯实际掩膜、外轮廓及在掩膜上的扎点。"""

    mask: CoreMask
    contour: tuple[tuple[int, int], ...]
    pick_uv: tuple[int, int] | None
    length_mm: float
    area_mm2: float
    width_mm: float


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


def _absorbance(image: np.ndarray, mask: np.ndarray,
                region: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用内框各通道的低分辨率中值背景归一，得到负对数透光率。"""
    blurred = cv2.GaussianBlur(image, (0, 0), _BLUR_SIGMA_PX)
    small = cv2.resize(blurred, None, fx=_BACKGROUND_SCALE, fy=_BACKGROUND_SCALE, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    backgrounds = []
    for channel in cv2.split(small):
        channel[~inside] = int(np.median(channel[inside]))
        backgrounds.append(cv2.medianBlur(channel, _BACKGROUND_MEDIAN_PX))
    background = cv2.resize(cv2.merge(backgrounds), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    channels = []
    # 按通道原地运算，避免分离已转成浮点的整张三通道图。
    for channel in range(3):
        foreground = cv2.add(cv2.extractChannel(blurred[region], channel), _INTENSITY_OFFSET, dtype=cv2.CV_32F)
        baseline = cv2.add(cv2.extractChannel(background[region], channel), _INTENSITY_OFFSET, dtype=cv2.CV_32F)
        cv2.divide(foreground, baseline, dst=foreground)
        np.log(foreground, out=foreground)
        channels.append(np.negative(foreground, out=foreground))
    return channels[0], channels[1], channels[2]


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
             kind: ForeignKind, config: ForeignDetectorConfig) -> Iterator[_Seed]:
    """初选优先吸收某一通道的区域，保留待复核的棕色弱信号。"""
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
        if strength < _COLOR_REPORT_MIN:
            continue
        if (strength >= threshold and median_darkness >= config.min_darkness
                and opposing_ratio < config.max_color_edge_ratio
                and transmission_ratio < config.max_transmission_ratio):
            rejection = None
        elif median_darkness < config.min_darkness and opposing_ratio < config.max_color_edge_ratio:
            rejection = "pale"
        elif strength < threshold:
            rejection = "weak"
        else:
            rejection = "edge"
        if kind == "brown" or rejection is None:
            obj = ForeignObject(kind, component.bbox, component.length_mm, component.area_mm2,
                                strength, median_darkness)
            yield _Seed(obj, opposing_ratio, clutter, rejection)


def _boxes_overlap(first: BBox, second: BBox) -> bool:
    """沿用参考的相接即重叠判据，避免同一物体既报彩色又报黑色。"""
    x1, y1, x2, y2 = first
    left, top, right, bottom = second
    return not (x2 < left or right < x1 or y2 < top or bottom < y1)


def _black(minimum: np.ndarray, darkness: np.ndarray, inside: np.ndarray, mm_per_px: float,
           colored: tuple[_Seed, ...], config: ForeignDetectorConfig) -> Iterator[_Seed]:
    """黑异物连最透光通道也有强吸收，孤立时周围暗纹少。"""
    seeds = ((minimum > _BLACK_SEED) & inside).astype(np.uint8)
    clutter_pixels = np.abs(darkness) > _BLACK_CLUTTER_DARKNESS
    retained_boxes = [seed.obj.bbox for seed in colored if seed.rejection is None]
    for component in _components(seeds, mm_per_px, config.min_length_mm):
        strength = float(np.percentile(minimum[component.slices][component.pixels], _BLACK_PERCENTILE))
        if strength < _BLACK_REPORT_MIN:
            continue
        clutter = _clutter(component, clutter_pixels, _BLACK_CLUTTER_INNER_PX)
        if any(_boxes_overlap(bbox, component.bbox) for bbox in retained_boxes):
            continue
        accepted = (strength > config.black_strength and clutter < config.black_max_clutter
                    and component.length_mm < config.black_max_length_mm)
        obj = ForeignObject("black", component.bbox, component.length_mm, component.area_mm2, strength, strength)
        yield _Seed(obj, clutter, clutter, None if accepted else "fold")


def _region(bbox: BBox, padding: int = 0) -> tuple[slice, slice]:
    """返回整图坐标下带边距的切片，靠图像边界时自动截断。"""
    x1, y1, x2, y2 = bbox
    return (slice(max(0, y1 - padding), y2 + padding),
            slice(max(0, x1 - padding), x2 + padding))


def _color_features(obj: ForeignObject, chroma: np.ndarray, darkness: np.ndarray,
                    gradient: np.ndarray, hue: np.ndarray, inside: np.ndarray) -> _ColorFeatures | None:
    """由初选框中的色素像素找到所属暗域，再测浓度、清晰度和色相。"""
    x1, y1, x2, y2 = obj.bbox
    region = _region(obj.bbox, 10)
    signed_chroma = -chroma[region] if obj.kind == "blue" else chroma[region]
    dark = darkness[region] * inside[region]
    box = np.s_[y1 - region[0].start:y2 - region[0].start, x1 - region[1].start:x2 - region[1].start]
    colored = np.zeros(dark.shape, bool)
    colored[box] = (signed_chroma[box] > 0.07) & (dark[box] > 0.05)
    if not colored.any():
        return None
    _, labels = cv2.connectedComponents(((dark > 0.12) | colored).astype(np.uint8))
    ids = np.unique(labels[colored])
    connected = np.isin(labels, ids[ids > 0])
    bounds = _region(obj.bbox)
    return _ColorFeatures(
        saturation=float(signed_chroma[connected].sum() / max(dark[connected].sum(), 1e-3)),
        colored_fraction=float(colored.sum() / connected.sum()),
        d90=float(np.percentile(dark[colored], 90)),
        sharpness=float(np.percentile(gradient[bounds], 90)),
        hue_ratio=float(np.percentile(hue[bounds], 90) / max(obj.strength, 0.05)),
    )


def _keep_seed(seed: _Seed, features: _ColorFeatures, config: ForeignDetectorConfig) -> bool:
    """过滤气泡色边和淡色区域，恢复满足条件的深色弱信号。"""
    obj, rejection = seed.obj, seed.rejection
    if obj.kind == "black":
        return rejection is None
    if obj.kind == "blue":
        return rejection is None and features.colored_fraction >= 0.7
    if rejection == "edge" and seed.opposing_ratio < 0.4 and features.saturation > 0.17 and seed.clutter < 0.04:
        rejection = None
    if rejection == "weak" and seed.opposing_ratio < 0.06 and features.saturation > 0.2 and obj.length_mm >= 0.5:
        rejection = None
    if rejection is not None:
        return False
    if obj.length_mm < 0.5 and features.colored_fraction < 0.7 and seed.opposing_ratio > 0.12:
        return False
    return not (features.sharpness < config.pale_max_sharpness and features.d90 < config.pale_soft_max_d90)


def _extract_core(obj: ForeignObject, chroma: np.ndarray, darkness: np.ndarray, mm_per_px: float) -> _Core | None:
    """取最浓处的相对半高和局部对比，保留最大连通域并在实际掩膜上取点。"""
    region = _region(obj.bbox, 4)
    signed_chroma = chroma[region] * (-1 if obj.kind == "blue" else 1)
    dark = darkness[region]
    signal = dark + signed_chroma * 0.5
    strong = dark > 0.05
    peak = np.percentile(signal[strong] if strong.any() else signal, 97)
    local = cv2.blur(signal, (31, 31))
    seeds = ((signal > max(0.12, 0.45 * peak)) & (signal > local + 0.03)
             & ((signed_chroma > 0.05) | (dark > 0.3))).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if count < 2:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area_px = map(int, stats[index])
    mask = (labels[y:y + height, x:x + width] == index).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    px, py, _, _ = _hair_pick_point(padded, dist, cfg=_CORE_HAIR_CONFIG)
    left, top = region[1].start + x, region[0].start + y
    core_mask = CoreMask((left, top, left + width, top + height), mask.tobytes())
    pick = (left + px - 1, top + py - 1)
    contour = tuple((int(u), int(v)) for u, v in outline + [left, top])
    # 与参考一致，长度按外轮廓骨架求取，面积和扎点按实际掩膜求取。
    length = _skeleton_geodesic_px(outline, cfg=_CORE_HAIR_CONFIG) * mm_per_px
    area = area_px * mm_per_px * mm_per_px
    return _Core(core_mask, contour, pick if core_mask.contains(pick) else None,
                 length, area, area / max(length, 1e-6))


def _classify(obj: ForeignObject, features: _ColorFeatures, core: _Core | None,
              config: ForeignDetectorConfig) -> ForeignObject | None:
    """去掉淡黄晕染，并按长宽比、浓度和清晰度标记棕毛。"""
    aspect = core.length_mm / max(core.width_mm, 0.03) if core else 0.
    if (obj.kind == "brown" and features.hue_ratio < config.pale_max_hue_ratio
            and features.d90 < config.pale_max_d90
            and not (aspect >= config.pale_keep_min_aspect and features.sharpness >= config.pale_keep_min_sharpness)):
        return None
    if core is None:
        return obj
    hair = (obj.kind == "brown" and aspect >= config.hair_min_aspect
            and features.d90 >= config.hair_min_d90 and features.sharpness >= config.hair_min_sharpness)
    return replace(obj, contour=core.contour, pick_uv=core.pick_uv, core_length_mm=core.length_mm,
                   core_area_mm2=core.area_mm2, core_width_mm=core.width_mm, aspect=aspect,
                   is_hair=hair, core_mask=core.mask)


def _restore_coordinates(obj: ForeignObject, left: int, top: int) -> ForeignObject:
    """将内框工作区的结果平移回原图像素坐标。"""
    def shift_bbox(bbox: BBox) -> BBox:
        x1, y1, x2, y2 = bbox
        return x1 + left, y1 + top, x2 + left, y2 + top

    pick = obj.pick_uv
    mask = obj.core_mask
    return replace(obj, bbox=shift_bbox(obj.bbox), contour=tuple((x + left, y + top) for x, y in obj.contour),
                   pick_uv=(pick[0] + left, pick[1] + top) if pick is not None else None,
                   core_mask=replace(mask, bbox=shift_bbox(mask.bbox)) if mask is not None else None)


def detect_foreign(image: np.ndarray, mask: np.ndarray, um_per_px: float,
                   config: ForeignDetectorConfig) -> tuple[ForeignObject, ...]:
    """在原图内框掩膜中识别彩色及孤立黑色异物，保留整图像素坐标。"""
    if image.ndim != 3 or image.shape[2] != 3:
        return ()
    x, y, width, height = cv2.boundingRect(mask)
    if not width or not height:
        return ()
    mm_per_px = um_per_px / 1000
    # 保留全部形态学和外环邻域，按两像素对齐以保持连通域标号顺序。
    left = max(0, (x - _ANALYSIS_PADDING_PX) // 2 * 2)
    top = max(0, (y - _ANALYSIS_PADDING_PX) // 2 * 2)
    region = np.s_[top:y + height + _ANALYSIS_PADDING_PX, left:x + width + _ANALYSIS_PADDING_PX]
    blue, green, red = _absorbance(image, mask, region)
    chroma = blue - red
    darkness = (blue + green + red) / 3
    inside = mask[region] > 0
    colored = (
        *_colored(chroma, blue, red, darkness, inside, mm_per_px, "brown", config),
        *_colored(-chroma, red, blue, darkness, inside, mm_per_px, "blue", config),
    )
    seeds = (*colored, *_black(cv2.min(cv2.min(blue, green), red), darkness, inside, mm_per_px, colored, config))
    if not seeds:
        return ()
    gx = cv2.Sobel(blue, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(blue, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    gradient = cv2.magnitude(gx, gy, gx)
    hue = green - red
    objects = []
    for seed in seeds:
        features = _color_features(seed.obj, chroma, darkness, gradient, hue, inside)
        if features is None or not _keep_seed(seed, features, config):
            continue
        core = _extract_core(seed.obj, chroma, darkness, mm_per_px)
        obj = _classify(seed.obj, features, core, config)
        if obj is not None:
            objects.append(_restore_coordinates(obj, left, top))
    return tuple(objects)
