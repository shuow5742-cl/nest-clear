"""用背景归一后的通道吸光差识别异物和棕色毛芯。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from .hair import HairDetectConfig, scaled
from .hair.core import _skeleton_geodesic_px
from .hair.steps import CoreMask

if TYPE_CHECKING:
    from nest_clear.config import ForeignDetectorConfig, ForeignPickConfig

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
_CORE_PADDING_PX = 20
_TOPHAT_PX = 25
# 开运算包含一次腐蚀和一次膨胀，顶帽局部计算需要两层核半径。
_TOPHAT_HALO_PX = _TOPHAT_PX - 1
_ANALYSIS_PADDING_PX = _CORE_PADDING_PX + _TOPHAT_HALO_PX + _COLOR_CLOSE_PX
# 搜索框外保留完整毛段和局部统计的邻域，背景中值另加半核宽及插值边距。
_ROI_COMPONENT_PADDING_PX = 128
_BACKGROUND_STRIDE = round(1 / _BACKGROUND_SCALE)
_BACKGROUND_PADDING_PX = (_BACKGROUND_MEDIAN_PX // 2 + 2) * _BACKGROUND_STRIDE
_TOPHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_TOPHAT_PX, _TOPHAT_PX))
_CORE_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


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
    is_hair: bool = False  # v8 细深毛判定，粗拍的原尺寸大毛走独立门槛。
    core_mask: CoreMask | None = None
    red_strength: float = 0.
    thickness_mm: float = 0.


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
                region: tuple[slice, slice], *, frame_shape: tuple[int, int] | None = None,
                offset: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用内框各通道的低分辨率中值背景归一，得到负对数透光率。"""
    blurred = cv2.GaussianBlur(image, (0, 0), _BLUR_SIGMA_PX)
    small = cv2.resize(blurred, None, fx=_BACKGROUND_SCALE, fy=_BACKGROUND_SCALE, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if frame_shape is not None and not inside.any():
        inside[:] = True
    backgrounds = []
    for channel in cv2.split(small):
        channel[~inside] = int(np.median(channel[inside]))
        backgrounds.append(cv2.medianBlur(channel, _BACKGROUND_MEDIAN_PX))
    if frame_shape is None:
        background = cv2.resize(cv2.merge(backgrounds), (image.shape[1], image.shape[0]),
                                interpolation=cv2.INTER_LINEAR)[region]
    else:
        # 背景采样沿用整图的网格相位，包括相机帧高无法整除降采样步长的情况。
        maps = []
        for axis, extent, origin in zip(region[::-1], frame_shape[::-1], offset):
            pixels = np.arange(axis.start, axis.stop, dtype=np.float64) + origin
            maps.append(((pixels + 0.5) * (round(extent * _BACKGROUND_SCALE) / extent)
                         - 0.5 - origin * _BACKGROUND_SCALE).astype(np.float32))
        map_x, map_y = np.meshgrid(*maps)
        background = cv2.remap(cv2.merge(backgrounds), map_x, map_y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    channels = []
    # 按通道原地运算，避免分离已转成浮点的整张三通道图。
    for channel in range(3):
        foreground = cv2.add(cv2.extractChannel(blurred[region], channel), _INTENSITY_OFFSET, dtype=cv2.CV_32F)
        baseline = cv2.add(cv2.extractChannel(background, channel), _INTENSITY_OFFSET, dtype=cv2.CV_32F)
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
             kind: ForeignKind, config: ForeignDetectorConfig, *, relaxed: bool = False) -> Iterator[_Seed]:
    """初选优先吸收某一通道的区域，保留待复核的棕色弱信号。"""
    seed_min = min(_COLOR_SEED, config.pick.fine_relaxed_brown_seed) if relaxed else _COLOR_SEED
    report_min = min(_COLOR_REPORT_MIN, config.pick.fine_relaxed_brown_strength) if relaxed else _COLOR_REPORT_MIN
    seeds = ((chroma > seed_min) & (absorbed > _COLOR_SEED_LIGHT) & inside).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_COLOR_CLOSE_PX, _COLOR_CLOSE_PX))
    closed = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, kernel)
    clutter_pixels = (darkness > _COLOR_CLUTTER_DARKNESS) & (chroma < _COLOR_SEED)
    for component in _components(closed, mm_per_px, config.min_length_mm):
        region, pixels = component.slices, component.pixels
        strength = float(np.percentile(chroma[region][pixels], _COLOR_PERCENTILE))
        if strength < report_min:
            continue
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
        if relaxed:
            threshold = min(threshold, report_min)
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
    count, labels = cv2.connectedComponents(((dark > 0.12) | colored).astype(np.uint8))
    touched = np.zeros(count, dtype=bool)
    touched[labels[colored]] = True
    touched[0] = False
    connected = touched[labels]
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


def _pale_core_aspect(obj: ForeignObject, chroma: np.ndarray, darkness: np.ndarray, mm_per_px: float) -> float:
    """沿用 v6 半高毛芯的长宽比，仅用于淡黄异物复核。"""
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
        return 0.
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area_px = map(int, stats[index])
    mask = (labels[y:y + height, x:x + width] == index).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
    length = _skeleton_geodesic_px(outline, cfg=_CORE_HAIR_CONFIG) * mm_per_px
    area = area_px * mm_per_px * mm_per_px
    return length / max(area / max(length, 1e-6), 0.03)


def _keep_pigment(obj: ForeignObject, features: _ColorFeatures, chroma: np.ndarray,
                  darkness: np.ndarray, mm_per_px: float, config: ForeignDetectorConfig) -> bool:
    """用 v6 的色相、浓度和旧毛芯判据保留原异物集合。"""
    if (obj.kind != "brown" or features.hue_ratio >= config.pale_max_hue_ratio
            or features.d90 >= config.pale_max_d90):
        return True
    return (features.sharpness >= config.pale_keep_min_sharpness
            and _pale_core_aspect(obj, chroma, darkness, mm_per_px) >= config.pale_keep_min_aspect)


def _core_distance(mask: np.ndarray) -> np.ndarray:
    """计算有零边界保护的毛芯像素内距。"""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def contrast_pick_point(mask: np.ndarray, contrast: np.ndarray,
                        distance: np.ndarray | None = None) -> tuple[int, int]:
    """沿主轴取中间 40%，选局部厚度乘反差最大的芯内像素。"""
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(np.float32)
    centered = points - points.mean(axis=0)
    axis = np.linalg.svd(centered[::max(1, len(points) // 2000)], full_matrices=False)[2][0]
    projection = centered @ axis
    position = (projection - projection.min()) / max(np.ptp(projection), 1)
    if distance is None:
        distance = _core_distance(mask)
    score = cv2.blur(distance, (5, 5))[ys, xs] * contrast[ys, xs] * (np.abs(position - 0.5) <= 0.2)
    best = int(score.argmax())
    return int(xs[best]), int(ys[best])


def _core_patch(bbox: BBox, chroma: np.ndarray, darkness: np.ndarray, red: np.ndarray,
                inside: np.ndarray, sign: int) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """仅对取芯所需邻域计算顶帽，保留与整图顶帽相同的边界像素。"""
    region = _region(bbox, _CORE_PADDING_PX)
    halo = _region(bbox, _CORE_PADDING_PX + _TOPHAT_HALO_PX)
    top = region[0].start - halo[0].start
    left = region[1].start - halo[1].start
    height, width = inside[region].shape
    local = np.s_[top:top + height, left:left + width]
    signal = np.clip(darkness[halo] + 0.5 * np.clip(sign * chroma[halo], 0, None), 0, None)
    contrast = cv2.morphologyEx(signal, cv2.MORPH_TOPHAT, _TOPHAT_KERNEL)[local]
    red_hat = cv2.morphologyEx(np.clip(red[halo], 0, None), cv2.MORPH_TOPHAT, _TOPHAT_KERNEL)[local]
    return region, contrast * inside[region], red_hat


def _measure_core(obj: ForeignObject, chroma: np.ndarray, darkness: np.ndarray, red: np.ndarray,
                  inside: np.ndarray, mm_per_px: float) -> ForeignObject:
    """按框内顶帽反差总量选连通段，记录 v7 毛芯及 v8 红吸收、厚度。"""
    region, contrast, red_hat = _core_patch(obj.bbox, chroma, darkness, red, inside,
                                          -1 if obj.kind == "blue" else 1)
    x1, y1, x2, y2 = obj.bbox
    left, top = region[1].start, region[0].start
    inner = np.s_[max(0, y1 - top - 2):y2 - top + 2, max(0, x1 - left - 2):x2 - left + 2]
    peak = float(np.percentile(contrast[inner], 98))
    seeds = (contrast > max(0.09, 0.38 * peak)).astype(np.uint8)
    closed = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, _CORE_CLOSE_KERNEL)
    count, labels = cv2.connectedComponents(closed, connectivity=8)
    if count < 2:
        return obj
    weights = np.bincount(labels[inner].ravel(), contrast[inner].ravel(), minlength=count)
    weights[0] = 0
    index = int(weights.argmax())
    if weights[index] <= 0:
        return obj
    selected = labels == index
    mask = selected.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
    length_px = max(_skeleton_geodesic_px(outline, cfg=_CORE_HAIR_CONFIG),
                    max(cv2.minAreaRect(outline.astype(np.float32))[1]))
    length = length_px * mm_per_px
    area = cv2.countNonZero(mask) * mm_per_px * mm_per_px
    width = area / max(length, 1e-6)
    distance = _core_distance(mask)
    u, v = contrast_pick_point(mask, contrast, distance)
    height_px, width_px = mask.shape
    core_mask = CoreMask((left, top, left + width_px, top + height_px),
                         mask.tobytes(), contrast.tobytes())
    return replace(obj, contour=tuple((int(x), int(y)) for x, y in outline + [left, top]),
                   pick_uv=(left + u, top + v), core_length_mm=length, core_area_mm2=area,
                   core_width_mm=width, aspect=length / max(width, 1e-6),
                   red_strength=float(np.percentile(red_hat[selected], 75)),
                   thickness_mm=float(distance.max() * 2 * mm_per_px), core_mask=core_mask)


def _slim_reason(obj: ForeignObject, pick: ForeignPickConfig, *, fine: bool = False) -> str | None:
    """用粗拍或精拍的细深毛门槛检查毛芯几何和红吸收。"""
    if obj.kind == "blue" or obj.core_mask is None:
        return "not_hair"
    min_length = pick.fine_min_length_mm if fine else pick.min_length_mm
    min_area = pick.fine_min_area_mm2 if fine else pick.min_area_mm2
    if obj.core_length_mm < min_length:
        return "short"
    if obj.core_area_mm2 < min_area:
        return "small"
    gates = ((pick.fine_min_red, pick.fine_min_aspect, pick.fine_max_thickness_mm),) if fine else (
        (pick.min_red, pick.min_aspect, pick.max_thickness_mm),
        (pick.dark_min_red, pick.dark_min_aspect, pick.dark_max_thickness_mm),
    )
    thickness_limits = [thickness for red, aspect, thickness in gates
                        if obj.red_strength >= red and obj.aspect >= aspect]
    if not thickness_limits:
        return "not_hair"
    return "thin" if obj.thickness_mm > max(thickness_limits) else None


def foreign_pick_reason(obj: ForeignObject, pick: ForeignPickConfig, legacy: HairDetectConfig,
                        *, fine: bool = False) -> str | None:
    """粗精拍共用旧尺寸长毛门槛，细深毛按各自的门槛复核。"""
    if obj.core_mask is not None and obj.kind != "blue" and (
            obj.core_length_mm >= legacy.min_length_mm and obj.core_area_mm2 >= legacy.min_area_mm2
            and obj.core_width_mm >= legacy.min_width_mm and obj.aspect >= 4.5 and obj.red_strength >= 0.18):
        return None
    if not fine and obj.is_hair:
        return None
    return _slim_reason(obj, pick, fine=fine)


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
                   config: ForeignDetectorConfig, *, roi: BBox | None = None,
                   relaxed: bool = False) -> tuple[ForeignObject, ...]:
    """在内框中识别异物，精拍仅分析目标框及邻域，返回整图像素坐标。"""
    if image.ndim != 3 or image.shape[2] != 3:
        return ()
    mm_per_px = um_per_px / 1000
    if roi is None:
        x, y, width, height = cv2.boundingRect(mask)
        if not width or not height:
            return ()
        # 按两像素对齐以保持连通域标号顺序。
        left = max(0, (x - _ANALYSIS_PADDING_PX) // 2 * 2)
        top = max(0, (y - _ANALYSIS_PADDING_PX) // 2 * 2)
        region = np.s_[top:y + height + _ANALYSIS_PADDING_PX, left:x + width + _ANALYSIS_PADDING_PX]
        blue, green, red = _absorbance(image, mask, region)
    else:
        x1, y1, x2, y2 = roi
        if not mask[y1:y2, x1:x2].any():
            return ()
        height, width = mask.shape
        pad = _ROI_COMPONENT_PADDING_PX
        left, top = max(0, (x1 - pad) // 2 * 2), max(0, (y1 - pad) // 2 * 2)
        right, bottom = min(width, x2 + pad), min(height, y2 + pad)
        stride, halo = _BACKGROUND_STRIDE, _BACKGROUND_PADDING_PX
        bg_left = max(0, (left - halo) // stride * stride)
        bg_top = max(0, (top - halo) // stride * stride)
        bg_right = (right + halo + stride - 1) // stride * stride
        bg_bottom = (bottom + halo + stride - 1) // stride * stride
        patch = np.s_[bg_top:bg_bottom, bg_left:bg_right]
        local = np.s_[top-bg_top:bottom-bg_top, left-bg_left:right-bg_left]
        blue, green, red = _absorbance(image[patch], mask[patch], local,
                                      frame_shape=mask.shape, offset=(bg_left, bg_top))
        region = np.s_[top:bottom, left:right]
    chroma = blue - red
    darkness = (blue + green + red) / 3
    inside = mask[region] > 0
    colored = (
        *_colored(chroma, blue, red, darkness, inside, mm_per_px, "brown", config, relaxed=relaxed),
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
        if roi is not None:
            a, b, c, d = seed.obj.bbox
            u, v = left + (a + c) / 2, top + (b + d) / 2
            if not (x1 <= u < x2 and y1 <= v < y2 and mask[int(v), int(u)]):
                continue
        features = _color_features(seed.obj, chroma, darkness, gradient, hue, inside)
        if features is None or not _keep_seed(seed, features, config):
            continue
        if not _keep_pigment(seed.obj, features, chroma, darkness, mm_per_px, config):
            continue
        core = _measure_core(seed.obj, chroma, darkness, red, inside, mm_per_px)
        obj = replace(core, is_hair=_slim_reason(core, config.pick) is None)
        objects.append(_restore_coordinates(obj, left, top))
    return tuple(objects)
