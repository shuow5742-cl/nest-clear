"""小异物的局部掩膜、暗脊接全和跨度度量。"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import pdist
from skimage.morphology import skeletonize

from nest_clear.config import SmallObjectsConfig
from .detector import ModuleTarget, PixelTarget
from .fine import mask_pixel_xy, nearest_mask_sq
from .foreign import BBox
from .geometry import Calibration, pixel_to_module
from .hair import HairCandidate, HairDetectConfig
from .hair.steps import CoreMask
from .hair_integration import Observation
from .small_object_edges import EdgeFeatures, edge_features

SOURCE = "small-object"
_NEG_LOG = -np.log10(np.maximum(np.arange(256, dtype=np.float32), 1))
_MEAN_BGR = np.full((1, 3), 1 / 3, np.float32)


def _slice(box: BBox, origin=(0, 0)) -> tuple[slice, slice]:
    x, y, right, bottom = box
    return slice(y - origin[1], bottom - origin[1]), slice(x - origin[0], right - origin[0])


def _intersection(a: BBox, b: BBox) -> BBox | None:
    box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return box if box[0] < box[2] and box[1] < box[3] else None


def _bounds(boxes: list[BBox]) -> BBox:
    left, top, right, bottom = zip(*boxes)
    return min(left), min(top), max(right), max(bottom)


def _expand(box: BBox, pad: int, shape: tuple[int, ...]) -> BBox:
    x, y, right, bottom = box
    return max(0, x - pad), max(0, y - pad), min(shape[1], right + pad), min(shape[0], bottom + pad)


def _zeros(box: BBox) -> np.ndarray:
    return np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8)


def _kernel(radius: int, shape=cv2.MORPH_RECT) -> np.ndarray:
    return cv2.getStructuringElement(shape, (2 * radius + 1,) * 2)


@dataclass(frozen=True)
class Mask:
    box: BBox
    pixels: np.ndarray

    def placed(self, box: BBox) -> np.ndarray:
        pixels = _zeros(box)
        pixels[_slice(self.box, box[:2])] = self.pixels
        return pixels

    def dilated(self, radius: int, shape: tuple[int, ...], kernel_shape=cv2.MORPH_RECT) -> 'Mask':
        box = _expand(self.box, radius, shape)
        return Mask(box, cv2.dilate(self.placed(box), _kernel(radius, kernel_shape)))


def outline_mask(polygon, shape: tuple[int, ...]) -> Mask | None:
    """旧线、色块统一按外轮廓建种子，保留单像素黑点。"""
    if not len(polygon):
        return None
    points = np.asarray(polygon, np.int32).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(points)
    box = _intersection((x, y, x + w, y + h), (0, 0, shape[1], shape[0]))
    if box is None:
        return None
    pixels = _zeros(box)
    cv2.fillPoly(pixels, [points - box[:2]], 255)
    return Mask(box, pixels) if pixels.any() else None


def _trim(box: BBox, pixels: np.ndarray) -> Mask:
    x, y, w, h = cv2.boundingRect(pixels)
    left, top = box[:2]
    return Mask((left + x, top + y, left + x + w, top + y + h), pixels[y:y + h, x:x + w])


def measured_mask(core: CoreMask) -> Mask | None:
    """保留检测器已经测出的实心像素，闭环内部的背景不能当作扎点。"""
    pixels = core.array()
    return _trim(core.bbox, pixels) if pixels.any() else None


def _edge_features(image: np.ndarray, mask: Mask, scale: float, cfg: SmallObjectsConfig,
                   skeleton: np.ndarray | None = None) -> EdgeFeatures | None:
    if skeleton is None:
        skeleton = skeletonize(mask.pixels != 0)
    pad = math.ceil((cfg.depth_ring_outer_mm + max(cfg.edge_side_offsets_mm)
                     + 3 * cfg.edge_blur_mm) / scale)
    box = _expand(mask.box, pad, image.shape)
    origin = (mask.box[0] - box[0], mask.box[1] - box[1])
    return edge_features(image[_slice(box)], mask.placed(box), skeleton, origin, scale, cfg)


def _overlap(first: Mask, second: Mask) -> bool:
    box = _intersection(first.box, second.box)
    return box is not None and bool(cv2.countNonZero(cv2.bitwise_and(
        first.pixels[_slice(box, first.box[:2])], second.pixels[_slice(box, second.box[:2])])))


def _clusters(boxes: list[BBox], connects) -> list[list[int]]:
    """扫描相交框，再按实际掩膜相交归并连通分量。"""
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    nearby = []
    for i in sorted(range(len(boxes)), key=lambda j: boxes[j][0]):
        box = boxes[i]
        nearby = [j for j in nearby if boxes[j][2] > box[0]]
        for j in nearby:
            if _intersection(box, boxes[j]) is not None and connects(i, j):
                parent[root(i)] = root(j)
        nearby.append(i)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _merge(masks: list[Mask], gap: int, shape: tuple[int, ...]) -> list[Mask]:
    expanded = [mask.dilated(gap, shape, cv2.MORPH_ELLIPSE) for mask in masks]
    groups = _clusters([m.box for m in expanded], lambda a, b: _overlap(expanded[a], expanded[b]))
    result = []
    for group in groups:
        if len(group) == 1:
            result.append(masks[group[0]])
            continue
        box = _bounds([masks[i].box for i in group])
        pixels = _zeros(box)
        for i in group:
            mask = masks[i]
            pixels[_slice(mask.box, box[:2])] |= mask.pixels
        result.append(Mask(box, pixels))
    return result


def _absorbance(image: np.ndarray, mask: Mask, inner: int, outer: int) -> np.ndarray | None:
    box = _expand(mask.box, outer, image.shape)
    seed = mask.placed(box)
    ring = cv2.subtract(cv2.dilate(seed, _kernel(outer)), cv2.dilate(seed, _kernel(inner)))
    patch = image[_slice(box)]
    if not ring.any():
        return None  # 整个邻域被占满时没有独立背景，不能据此判为深色。
    background = np.maximum(np.median(patch[ring != 0], axis=0), 1)
    core = np.maximum(patch[seed != 0], 1)
    absorbance = np.log10(background / core)
    return absorbance.mean(axis=-1) if image.ndim == 3 else absorbance


def _depth(image: np.ndarray, mask: Mask, inner: int, outer: int, percentile: float) -> float:
    pixels = _absorbance(image, mask, inner, outer)
    return float(np.percentile(pixels, percentile)) if pixels is not None else 0.


def _without_bright_holes(mask: Mask, absorbance: np.ndarray, minimum: float) -> Mask:
    """旧检测只给外轮廓。保留外沿，去掉被暗像素封闭的亮背景。"""
    weak = absorbance < minimum
    if not weak.any() or weak.all():
        return mask
    background = np.ones((mask.pixels.shape[0] + 2, mask.pixels.shape[1] + 2), np.uint8)
    inside = background[1:-1, 1:-1]
    inside[mask.pixels != 0] = weak
    cv2.floodFill(background, None, (0, 0), 0, flags=4)
    return Mask(mask.box, mask.pixels & (255 - 255 * inside))


def diameter(points: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """凸包上的最远点对。返回像素直径和两个端点。"""
    hull = cv2.convexHull(np.asarray(points, np.float32).reshape(-1, 2)).reshape(-1, 2)
    if len(hull) == 1:
        return 0.0, hull[0], hull[0]
    distances = pdist(hull, 'sqeuclidean')
    index = int(distances.argmax())
    ends = np.cumsum(np.arange(len(hull) - 1, 0, -1))
    i = int(np.searchsorted(ends, index, side='right'))
    j = len(hull) - int(ends[i]) + index
    return math.sqrt(distances[index]), hull[i], hull[j]


def _span(pixels: np.ndarray) -> float:
    return diameter(cv2.findNonZero(pixels))[0]


def _ridges(image: np.ndarray, scale: float, cfg: SmallObjectsConfig) -> np.ndarray:
    blur = cv2.GaussianBlur(image, (0, 0), cfg.ridge_preblur_mm / scale)
    od = cv2.LUT(blur, _NEG_LOG)
    if image.ndim == 3:
        od = cv2.transform(od, _MEAN_BGR)
    response = np.zeros(od.shape, np.uint8)
    for size in cfg.ridge_sigmas_mm:
        sigma = size / scale
        smooth = cv2.GaussianBlur(od, (0, 0), sigma)
        xx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3, scale=0.25)
        yy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3, scale=0.25)
        xy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3, scale=0.25)
        middle = (xx + yy) * 0.5
        delta = cv2.magnitude((xx - yy) * 0.5, xy)
        lo, hi = delta - middle, delta + middle
        # 只保留横向向下的曲率，沿线变化太大的斑点不是暗脊。
        response |= (lo > cfg.ridge_min_response / sigma**2) & (np.abs(hi) < cfg.ridge_max_eigen_ratio * lo)
    close = round(cfg.ridge_close_mm / scale)
    return cv2.morphologyEx(response, cv2.MORPH_CLOSE, _kernel(close))


def _claims(seeds: list[Mask], labels: np.ndarray, box: BBox, valid: np.ndarray,
            touch: int) -> dict[int, list[int]]:
    claims = {}
    for index, seed in enumerate(seeds):
        local = Mask(tuple(n - box[i % 2] for i, n in enumerate(seed.box)), seed.pixels)
        nearby = local.dilated(touch, labels.shape)
        section = labels[_slice(nearby.box)]
        for label in np.unique(section[nearby.pixels != 0]):
            if valid[label]:
                claims.setdefault(int(label), []).append(index)
    return claims


def _split_ridge(ridge: Mask, claimants: list[int], seeds: list[Mask], windows: list[BBox]):
    """争抢同一连通域时逐像素按距原始掩膜的欧氏距离划分。"""
    if len(claimants) == 1:
        yield claimants[0], ridge
        return
    best = np.full(ridge.pixels.shape, np.inf)
    owner = np.full(ridge.pixels.shape, -1, np.int32)
    for i in claimants:
        allowed = _intersection(ridge.box, windows[i])
        if allowed is None:
            continue
        box = _bounds([allowed, seeds[i].box])
        # 精确距离的同距像素由先到的种子保留。用 float64 保持这个规则。
        distance = distance_transform_edt(seeds[i].placed(box) == 0)
        distance = distance[_slice(allowed, box[:2])]
        section = _slice(allowed, ridge.box[:2])
        closer = distance < best[section]
        owner[section][closer] = i
        best[section][closer] = distance[closer]
    for i in claimants:
        pixels = np.where(owner == i, ridge.pixels, 0).astype(np.uint8, copy=False)
        if pixels.any():
            yield i, _trim(ridge.box, pixels)


def _window_ridges(image: np.ndarray, windows: list[BBox], allowed: np.ndarray | None,
                   scale: float, cfg: SmallObjectsConfig) -> Mask:
    box = _bounds(windows)
    footprint = _zeros(box)
    for window in windows:
        footprint[_slice(window, box[:2])] = 1
    if allowed is not None:
        footprint &= (allowed[_slice(box)] != 0)
    # 重叠窗口共用一份脊图。分块限制 Hessian 的工作区，跳过窗口并集之外的空块。
    halo = (math.ceil(4 * (cfg.ridge_preblur_mm + max(cfg.ridge_sigmas_mm)) / scale)
            + 2 * round(cfg.ridge_close_mm / scale) + 1)
    step = 2 * round(cfg.ridge_window_mm / scale) + 1
    low = _zeros(box)
    for y in range(0, footprint.shape[0], step):
        for x in range(0, footprint.shape[1], step):
            region = np.s_[y:y + step, x:x + step]
            covered = footprint[region]
            xb, yb, w, h = cv2.boundingRect(covered)
            if not w:
                continue
            left, top = x + xb + box[0], y + yb + box[1]
            tile = left, top, left + w, top + h
            analysis = _expand(tile, halo, image.shape)
            ridge = _ridges(image[_slice(analysis)], scale, cfg)[_slice(tile, analysis[:2])]
            section = _slice(tile, box[:2])
            low[section] = ridge & footprint[section]
    return Mask(box, low)


def _extend_group(image: np.ndarray, seeds: list[Mask], windows: list[BBox], allowed: np.ndarray | None,
                  scale: float, cfg: SmallObjectsConfig) -> list[Mask]:
    ridge_map = _window_ridges(image, windows, allowed, scale, cfg)
    box = ridge_map.box
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ridge_map.pixels, connectivity=8)
    valid = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * scale >= cfg.ridge_min_span_mm
    valid[0] = False
    claims = _claims(seeds, labels, box, valid, round(cfg.ridge_touch_mm / scale))
    extended = [seed.placed(window) for seed, window in zip(seeds, windows)]
    limits = [_span(seed.pixels) for seed in seeds]
    for label, claimants in sorted(claims.items()):
        x, y, w, h, _ = stats[label]
        pixels = np.where(labels[y:y + h, x:x + w] == label, 255, 0).astype(np.uint8)
        ridge = Mask((box[0] + x, box[1] + y, box[0] + x + w, box[1] + y + h), pixels)
        for i, part in _split_ridge(ridge, claimants, seeds, windows):
            overlap = _intersection(part.box, windows[i])
            section = _slice(overlap, windows[i][:2])
            before = extended[i][section].copy()
            extended[i][section] |= part.pixels[_slice(overlap, part.box[:2])]
            if limits[i] * scale < cfg.ridge_short_seed_mm and _span(extended[i]) > cfg.ridge_max_growth * limits[i]:
                extended[i][section] = before
    return [_trim(window, pixels) for window, pixels in zip(windows, extended)]


def extend(image: np.ndarray, seeds: list[Mask], allowed: np.ndarray | None, scale: float,
           cfg: SmallObjectsConfig) -> list[Mask]:
    pad = round(cfg.ridge_window_mm / scale)
    windows = [_expand(seed.box, pad, image.shape) for seed in seeds]
    output = list(seeds)
    for group in _clusters(windows, lambda a, b: True):
        grown = _extend_group(image, [seeds[i] for i in group], [windows[i] for i in group], allowed, scale, cfg)
        for i, mask in zip(group, grown):
            output[i] = mask
    return output


def _skeleton_length(line: np.ndarray) -> float:
    """记录骨架各线段长度，断开的片段分别计长，跨度仍独立计算。"""
    straight = np.count_nonzero(line[:, :-1] & line[:, 1:]) + np.count_nonzero(line[:-1] & line[1:])
    a, b, c, d = line[:-1, :-1], line[:-1, 1:], line[1:, :-1], line[1:, 1:]
    diagonal = np.count_nonzero((a & d & ~b & ~c) | (b & c & ~a & ~d))
    return straight + math.sqrt(2) * diagonal


@dataclass(frozen=True)
class SmallObjectCandidate(HairCandidate):
    pick_scores: bytes = field(default=b'', repr=False)
    depth: float = 0.


def _distance_transform(pixels: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(pixels, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _pick_scores(mask: Mask, seed: Mask, a: np.ndarray, b: np.ndarray, cfg: HairDetectConfig,
                 distance: np.ndarray | None = None) -> np.ndarray:
    pixels = mask.pixels
    if distance is None:
        distance = _distance_transform(pixels)
    y, x = np.nonzero(pixels)
    axis = b - a
    position = ((x - a[0]) * axis[0] + (y - a[1]) * axis[1]) / max(1., float(axis @ axis))
    central = np.clip(1 - np.abs(2 * position - 1), 0, 1)
    thick = distance[y, x] / distance.max()
    scores = np.zeros(pixels.shape, np.float32)
    # thick_central 的乘积沿跨度轴居中。原候选始终优先，裁框后才允许落在接出的脊上。
    scores[y, x] = thick ** cfg.thick_pow * central ** cfg.central_pow
    region = _slice(seed.box, mask.box[:2])
    scores[region] += ((seed.pixels != 0) & (pixels[region] != 0)) * 2
    return scores


def clipped_pick(candidate: SmallObjectCandidate, pixels: np.ndarray, x: int, y: int) -> tuple[int, int]:
    left, top, right, bottom = candidate.bbox
    scores = np.frombuffer(candidate.pick_scores, np.float32).reshape(bottom - top, right - left)
    h, w = pixels.shape
    local = scores[y - top:y - top + h, x - left:x - left + w]
    v, u = np.unravel_index(np.where(pixels != 0, local, -1).argmax(), pixels.shape)
    return x + int(u), y + int(v)


@dataclass(frozen=True)
class _Geometry:
    contours: tuple[np.ndarray, ...]
    span: float
    a: np.ndarray
    b: np.ndarray
    skeleton: np.ndarray
    length: float


def _geometry(mask: Mask, scale: float) -> _Geometry:
    contours, _ = cv2.findContours(mask.pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    span, a, b = diameter(np.concatenate(contours))
    skeleton = skeletonize(mask.pixels != 0)
    return _Geometry(contours, span * scale, a, b, skeleton, _skeleton_length(skeleton))


def _classifier(cfg: SmallObjectsConfig):
    model = cfg.classifier_path() if cfg.classifier_enabled else None
    if model is None or not model.is_file():
        return None
    from .small_object_classifier import SmallObjectClassifier

    return SmallObjectClassifier.load(model)


def _measure(mask: Mask, seed: Mask, scale: float, min_span: float, dark: bool, hair: HairDetectConfig,
             pose: tuple[float, float, float], calibration: Calibration, *, image: np.ndarray,
             cfg: SmallObjectsConfig, fine_local: bool = False, depth: float = 0.,
             geometry: _Geometry | None = None, distance: np.ndarray | None = None,
             probability: float | None = None, min_depth: float | None = None) -> Observation:
    pixels = mask.pixels
    if geometry is None:
        geometry = _geometry(mask, scale)
    span = geometry.span
    reason = 'tiny' if span < min_span else 'pale' if not dark else None
    if not fine_local:
        if probability is None and (classifier := _classifier(cfg)) is not None:
            distance = _distance_transform(pixels)
            vector = classifier.extract_features(image, mask, span, scale, cfg, skeleton=geometry.skeleton,
                                                 skeleton_length=geometry.length, distance=distance)
            probability = classifier.predict_proba(vector)[1]
        if probability is not None:
            if probability < cfg.classifier_threshold:
                reason = 'not_foreign'
            else:
                reason = 'tiny' if span < min_span else None
        elif span >= min_span and reason is None:
            features = _edge_features(image, mask, scale, cfg, geometry.skeleton)
            if features is not None:
                reason = features.coarse_rejection(cv2.countNonZero(pixels) * scale**2,
                                                   int(np.count_nonzero(geometry.skeleton)), span, scale, cfg)
    if reason is None:
        # 扎点掩膜去掉外轮廓内封闭的亮背景，跨度和边缘判定仍用识别掩膜。
        inner = round(cfg.depth_ring_inner_mm / scale)
        outer = max(inner + 1, round(cfg.depth_ring_outer_mm / scale))
        absorbance = _absorbance(image, mask, inner, outer)
        if absorbance is not None:
            minimum = min_depth if min_depth is not None else (cfg.fine_min_depth if fine_local else cfg.min_depth)
            mask = _without_bright_holes(mask, absorbance, minimum)
            if mask.pixels is not pixels:
                distance = None
    scores = _pick_scores(mask, seed, geometry.a, geometry.b, hair, distance)
    v, u = np.unravel_index(scores.argmax(), scores.shape)
    left, top = mask.box[:2]
    pick = float(u + left), float(v + top)
    x, y, right, bottom = seed.box
    anchor = (x + right) / 2, (y + bottom) / 2
    # 暴露判定仍使用候选轮廓。面积、精拍和扎点均使用完整掩膜，含断开的片段。
    main = next(contour for contour in geometry.contours
                if cv2.pointPolygonTest(contour, (int(u), int(v)), False) >= 0)
    outline = tuple(map(tuple, (main.reshape(-1, 2) + [left, top]).tolist()))
    core = CoreMask(mask.box, mask.pixels.tobytes())
    length = geometry.length
    area = cv2.countNonZero(mask.pixels)
    candidate = SmallObjectCandidate(pick, None, outline, mask.box, anchor, length, area,
                                     None, None, None, SOURCE, core, scores.tobytes(), depth)
    target = ModuleTarget(PixelTarget(*pick, 1.0, candidate), pixel_to_module(*pick, pose, calibration))
    return Observation(target, pixel_to_module(*anchor, pose, calibration), candidate,
                       length * scale, area * scale**2, reason, 'rejected' if reason else 'eligible', span)


def measure_guided(image: np.ndarray, mask: Mask, depth: float, scale: float,
                   cfg: SmallObjectsConfig, hair: HairDetectConfig,
                   pose: tuple[float, float, float], calibration: Calibration,
                   min_depth: float) -> Observation:
    """用正常跨度和扎点口径度量先验引导提取的掩膜。"""
    return _measure(mask, mask, scale, cfg.fine_min_span_mm, depth >= min_depth,
                    hair, pose, calibration, image=image, cfg=cfg,
                    fine_local=True, depth=depth, min_depth=min_depth)


def _merge_groups(masks: list[Mask], gap: int, shape: tuple[int, ...]) -> list[tuple[Mask, list[int]]]:
    if not masks:
        return []
    expanded = [mask.dilated(gap, shape, cv2.MORPH_ELLIPSE) for mask in masks]
    groups = _clusters([m.box for m in expanded], lambda a, b: _overlap(expanded[a], expanded[b]))
    result = []
    for group in groups:
        if len(group) == 1:
            result.append((masks[group[0]], group))
            continue
        box = _bounds([masks[i].box for i in group])
        pixels = _zeros(box)
        for i in group:
            mask = masks[i]
            pixels[_slice(mask.box, box[:2])] |= mask.pixels
        result.append((Mask(box, pixels), group))
    return result


def observe(image: np.ndarray, candidates: list[tuple[Mask, bool]], allowed: np.ndarray | None, scale: float,
            cfg: SmallObjectsConfig, hair: HairDetectConfig, pose: tuple[float, float, float],
            calibration: Calibration, *, near: tuple[tuple[float, float, float], float] | None = None,
            prior: tuple | None = None, relaxed_out: dict[int, tuple[str, ...]] | None = None
            ) -> list[Observation]:
    """先分出能接脊的种子，再按跨度决定是否可挑。"""
    inner = round(cfg.depth_ring_inner_mm / scale)
    outer = max(inner + 1, round(cfg.depth_ring_outer_mm / scale))
    gap = round(cfg.merge_gap_mm / scale)

    def depth_of(mask):
        return _depth(image, mask, inner, outer, cfg.depth_percentile)

    def near_mask(mask):
        if near is None:
            return False
        uv = cv2.findNonZero(mask.pixels).astype(np.float64) + mask.box[:2]
        xy, valid = mask_pixel_xy(uv, pose, calibration)
        return nearest_mask_sq(xy[valid], near[0]) <= near[1] ** 2

    reg, prior_cfg = prior if prior is not None else (None, None)
    use_prior = (prior_cfg is not None and prior_cfg.enabled and reg is not None
                 and reg.confident and reg.band is not None and reg.mask is not None)
    if use_prior:
        from .fine_prior import identity_overlap

        confirmed_raw, other_dark, pale_items = [], [], []
        for mask, colored in candidates:
            depth = depth_of(mask)
            ov = identity_overlap(mask, reg.band, reg.mask)
            if ov.confirms(prior_cfg):
                if depth >= prior_cfg.min_depth:
                    confirmed_raw.append(mask)
                elif colored or depth >= cfg.show_min_depth or near_mask(mask):
                    pale_items.append((mask, ov))
            else:
                if depth >= cfg.min_depth or (depth >= cfg.fine_min_depth and near_mask(mask)):
                    other_dark.append(mask)
                elif colored or depth >= cfg.show_min_depth or near_mask(mask):
                    pale_items.append((mask, ov))

        fragment_gap = round(prior_cfg.fragment_gap_mm / scale)
        confirmed_merged = _merge_groups(confirmed_raw, fragment_gap, image.shape)
        confirmed_seeds = [m for m, _ in confirmed_merged]
        confirmed_frag_counts = [len(g) for _, g in confirmed_merged]
        other_seeds = _merge(other_dark, gap, image.shape)
        all_grown = extend(image, confirmed_seeds + other_seeds, allowed, scale, cfg)
        n_conf = len(confirmed_seeds)
        confirmed_entries = [
            (mask, seed, count > 1)
            for mask, seed, count in zip(all_grown[:n_conf], confirmed_seeds, confirmed_frag_counts)
        ]
        other_entries = []
        for mask, seed in zip(all_grown[n_conf:], other_seeds):
            if identity_overlap(mask, reg.band, reg.mask).confirms(prior_cfg) and depth_of(seed) >= cfg.fine_min_depth:
                confirmed_entries.append((mask, seed, False))
            else:
                other_entries.append((mask, seed))
        if len(confirmed_entries) > 1:
            regrouped = _merge_groups([m for m, _, _ in confirmed_entries], fragment_gap, image.shape)
            merged_confirmed = []
            for merged_mask, group in regrouped:
                if len(group) == 1:
                    merged_confirmed.append(confirmed_entries[group[0]])
                else:
                    sbox = _bounds([confirmed_entries[i][1].box for i in group])
                    spixels = _zeros(sbox)
                    for i in group:
                        s = confirmed_entries[i][1]
                        spixels[_slice(s.box, sbox[:2])] |= s.pixels
                    merged_confirmed.append((merged_mask, Mask(sbox, spixels), True))
            confirmed_entries = merged_confirmed

        all_grown_masks = [m for m, _, _ in confirmed_entries] + [m for m, _ in other_entries]
        kept_pale = []
        for mask, ov_p in pale_items:
            suppress = False
            for other in all_grown_masks:
                if _overlap(mask, other):
                    ov_o = identity_overlap(other, reg.band, reg.mask)
                    if not (ov_p.confirms(prior_cfg) and (ov_p.prior, ov_p.candidate) > (ov_o.prior, ov_o.candidate)):
                        suppress = True
                        break
            if not suppress:
                kept_pale.append(mask)
        pale = _merge(kept_pale, gap, image.shape)

        result = []
        other_grown_masks = [m for m, _ in other_entries]
        for mask, seed, frag_merged in confirmed_entries:
            depth = depth_of(seed)
            obs = _measure(mask, seed, scale, cfg.fine_min_span_mm, depth >= prior_cfg.min_depth,
                           hair, pose, calibration, image=image, cfg=cfg, fine_local=True,
                           depth=depth, min_depth=prior_cfg.min_depth)
            if relaxed_out is not None:
                tags = []
                if depth < cfg.fine_min_depth:
                    tags.append('depth')
                if frag_merged:
                    tags.append('fragment_merge')
                if any(_overlap(mask, other) for other in other_grown_masks):
                    tags.append('dedup')
                relaxed_out[id(obs.candidate)] = tuple(tags)
            result.append(obs)
        for mask, seed in other_entries:
            if not near_mask(mask):
                result.append(_measure(mask, seed, scale, cfg.pick_min_span_mm, True, hair, pose, calibration,
                                       image=image, cfg=cfg))
                continue
            depth = depth_of(seed)
            result.append(_measure(mask, seed, scale, cfg.fine_min_span_mm, depth >= cfg.fine_min_depth,
                                   hair, pose, calibration, image=image, cfg=cfg, fine_local=True, depth=depth))
        for mask in pale:
            fine_local = near_mask(mask)
            span = cfg.fine_min_span_mm if fine_local else cfg.pick_min_span_mm
            result.append(_measure(mask, mask, scale, span, False, hair, pose, calibration,
                                   image=image, cfg=cfg, fine_local=fine_local))
        return result

    dark, pale = [], []
    for mask, colored in candidates:
        depth = depth_of(mask)
        if depth >= cfg.min_depth or (depth >= cfg.fine_min_depth and near_mask(mask)):
            dark.append(mask)
        elif colored or depth >= cfg.show_min_depth or near_mask(mask):
            # 圈内浅候选保留为拒绝对象，精拍能够报告吸光不足而不是空框。
            pale.append(mask)
    seeds = _merge(dark, gap, image.shape)
    grown = extend(image, seeds, allowed, scale, cfg)
    # 颜色浅的重复轮廓不扩大可挑掩膜，也不在同一对象上另画黄框。
    pale = _merge([mask for mask in pale if not any(_overlap(mask, other) for other in grown)], gap, image.shape)
    if near is None and (grown or pale) and (classifier := _classifier(cfg)) is not None:
        # 粗拍先完成全部特征，按原顺序批量分类，然后应用挑取门和扎点计算。
        entries = [(mask, seed, True) for mask, seed in zip(grown, seeds)]
        entries.extend((mask, mask, False) for mask in pale)
        measurements = []
        vectors = np.empty((len(entries), len(classifier.feature_names)), np.float32)
        for i, (mask, _, _) in enumerate(entries):
            geometry = _geometry(mask, scale)
            distance = _distance_transform(mask.pixels)
            vectors[i] = classifier.extract_features(image, mask, geometry.span, scale, cfg,
                                                     skeleton=geometry.skeleton, skeleton_length=geometry.length,
                                                     distance=distance)
            measurements.append((geometry, distance))
        probabilities = classifier.predict_proba(vectors)[:, 1]
        return [_measure(mask, seed, scale, cfg.pick_min_span_mm, dark, hair, pose, calibration,
                         image=image, cfg=cfg, geometry=geometry, distance=distance, probability=probability)
                for (mask, seed, dark), (geometry, distance), probability in
                zip(entries, measurements, probabilities, strict=True)]
    result = []
    for mask, seed in zip(grown, seeds):
        if not near_mask(mask):
            result.append(_measure(mask, seed, scale, cfg.pick_min_span_mm, True, hair, pose, calibration,
                                   image=image, cfg=cfg))
            continue
        # 只放宽确认圈内的对象。用原掩膜测深，接出来的浅脊不稀释原异物的证据。
        depth = depth_of(seed)
        result.append(_measure(mask, seed, scale, cfg.fine_min_span_mm, depth >= cfg.fine_min_depth,
                               hair, pose, calibration, image=image, cfg=cfg, fine_local=True, depth=depth))
    for mask in pale:
        fine_local = near_mask(mask)
        span = cfg.fine_min_span_mm if fine_local else cfg.pick_min_span_mm
        result.append(_measure(mask, mask, scale, span, False, hair, pose, calibration,
                               image=image, cfg=cfg, fine_local=fine_local))
    return result
