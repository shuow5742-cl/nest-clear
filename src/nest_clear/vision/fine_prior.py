"""粗拍小毛身份的投影、局部纹理对齐和先验带内复认。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from nest_clear.config import FinePriorConfig
from .fine import mask_pixel_xyz
from .geometry import Calibration
from .hair.steps import CoreMask
from .small_object_edges import _normals
from . import small_objects as so


@dataclass(frozen=True)
class FinePrior:
    """外轮廓和孔洞以工作面 XYZ 保存，灰度块以四角工作面坐标定位。"""

    contour_xyz: bytes
    contour_sizes: tuple[int, ...]
    gray: bytes
    gray_shape: tuple[int, int]
    corners_xyz: tuple[tuple[float, float, float], ...]
    anchor_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class Registration:
    mask: so.Mask | None
    band: so.Mask | None
    confident: bool = False
    offset_mm: tuple[float, float] | None = None
    ncc: float | None = None
    peak_gap: float | None = None
    texture_std: float | None = None


@dataclass(frozen=True)
class Overlap:
    candidate: float = 0.
    prior: float = 0.
    pixels: int = 0

    def confirms(self, cfg: FinePriorConfig) -> bool:
        return self.candidate >= cfg.min_candidate_overlap or self.prior >= cfg.min_prior_coverage


@dataclass(frozen=True)
class PriorDiagnostics:
    branch: str
    registration: Registration | None
    overlap: Overlap = Overlap()
    relaxed: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        reg = self.registration
        return {
            'branch': self.branch,
            'alignment_confident': reg.confident if reg else False,
            'alignment_offset_mm': reg.offset_mm if reg else None,
            'ncc': reg.ncc if reg else None,
            'peak_gap': reg.peak_gap if reg else None,
            'texture_std': reg.texture_std if reg else None,
            'candidate_overlap': self.overlap.candidate,
            'prior_coverage': self.overlap.prior,
            'relaxed_gates': self.relaxed,
        }


def grayscale(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _corners(width, height) -> np.ndarray:
    return np.array([(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)], np.float32)


def capture(gray: np.ndarray, core: CoreMask, uv, xyz, pose, calibration: Calibration,
            scale: float, cfg: FinePriorConfig) -> FinePrior | None:
    x, y = map(round, uv)
    radius = math.ceil(cfg.patch_half_mm / scale)
    box = so._expand((x, y, x + 1, y + 1), radius, gray.shape)
    patch = gray[so._slice(box)]
    if min(patch.shape) < 2:
        return None
    contours, _ = cv2.findContours(core.array(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    uv = (np.concatenate(contours) + core.bbox[:2]).astype(np.float64)
    world, valid = mask_pixel_xyz(uv, pose, calibration)
    corners, valid_corners = mask_pixel_xyz(
        (_corners(patch.shape[1], patch.shape[0]) + box[:2]).astype(np.float64), pose, calibration)
    if not (valid.all() and valid_corners.all()):
        return None
    return FinePrior(world.tobytes(), tuple(map(len, contours)),
                     patch.tobytes(), patch.shape, tuple(map(tuple, corners.tolist())), xyz)


def _project(xyz, pose, calibration: Calibration) -> np.ndarray | None:
    camera = (np.asarray(xyz) - pose - calibration.translation) @ calibration.rotation
    if not np.isfinite(camera).all() or np.any(camera[:, 2] <= 0):
        return None
    uv, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), calibration.K, calibration.distortion)
    return uv.reshape(-1, 2) if np.isfinite(uv).all() else None


def _projected_mask(uv: np.ndarray, sizes: tuple[int, ...], shape, shift) -> so.Mask | None:
    points = np.rint(uv + shift).astype(np.int32)
    x, y, w, h = cv2.boundingRect(points)
    box = so._intersection((x, y, x + w, y + h), (0, 0, shape[1], shape[0]))
    if box is None:
        return None
    contours = np.split((points - box[:2]).astype(np.int32), np.cumsum(sizes)[:-1])
    pixels = so._zeros(box)
    # 同时绘制各轮廓，按奇偶规则保留闭环孔洞。
    cv2.drawContours(pixels, contours, -1, 255, cv2.FILLED)
    return so._trim(box, pixels) if pixels.any() else None


def _texture_match(prior, image, corners, center, scale: float, cfg: FinePriorConfig):
    cx, cy = np.rint(center).astype(int)
    half = max(1, round(cfg.template_half_mm / scale))
    search = max(1, math.floor(cfg.search_mm / scale))
    sigma = cfg.highpass_sigma_mm / scale
    halo = math.ceil(4 * sigma) + 1
    radius = half + search + halo
    box = (cx - radius, cy - radius, cx + radius + 1, cy + radius + 1)
    if so._intersection(box, (0, 0, image.shape[1], image.shape[0])) != box:
        return (0, 0), None, None, None
    local_corners = (corners - box[:2]).astype(np.float32)
    source = _corners(prior.gray_shape[1], prior.gray_shape[0])
    mapping = cv2.getPerspectiveTransform(source, local_corners)
    template_radius = half + halo
    # 若模板或高通滤波边缘缺少真实粗拍像素，则只使用投影。
    footprint = _corners(2 * template_radius + 1, 2 * template_radius + 1) + search
    boundary = footprint[[0, 1, 3, 2]]
    if any(cv2.pointPolygonTest(local_corners[[0, 1, 3, 2]], tuple(p), False) < 0 for p in boundary):
        return (0, 0), None, None, None
    coarse = np.frombuffer(prior.gray, np.uint8).reshape(prior.gray_shape)
    size = 2 * radius + 1
    coarse = cv2.warpPerspective(coarse, mapping, (size, size), flags=cv2.INTER_LINEAR)
    fine = grayscale(image[so._slice(box)])

    def highpass(pixels):
        pixels = pixels.astype(np.float32)
        return pixels - cv2.GaussianBlur(pixels, (0, 0), sigma)

    start = search + halo
    template = highpass(coarse)[start:-start, start:-start].copy()
    texture_std = float(template.std())
    if texture_std < cfg.min_texture_std:
        return (0, 0), None, None, texture_std
    scores = cv2.matchTemplate(highpass(fine)[halo:-halo, halo:-halo].copy(),
                               template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    exclusion = min(search - 1, round(cfg.peak_exclusion_mm / scale))
    scores[max(0, y - exclusion):y + exclusion + 1, max(0, x - exclusion):x + exclusion + 1] = -1
    return (x - search, y - search), peak, peak - float(scores.max()), texture_std


def align(prior: FinePrior, image: np.ndarray, pose, calibration: Calibration,
          scale: float, cfg: FinePriorConfig) -> Registration:
    world = np.frombuffer(prior.contour_xyz, np.float64).reshape(-1, 3)
    projected = _project(world, pose, calibration)
    if projected is None:
        return Registration(None, None)
    plane = _project((*prior.corners_xyz, prior.anchor_xyz), pose, calibration)
    offset, ncc, gap, texture_std = (0, 0), None, None, None
    if plane is not None:
        offset, ncc, gap, texture_std = _texture_match(prior, image, plane[:4], plane[4], scale, cfg)
    confident = ncc is not None and ncc >= cfg.min_ncc and gap >= cfg.min_peak_gap
    offset_mm = None
    if ncc is not None:
        points, valid = mask_pixel_xyz(np.array([plane[4], plane[4] + offset]), pose, calibration)
        if valid.all():
            offset_mm = tuple((points[1, :2] - points[0, :2]).tolist())
    mask = _projected_mask(projected, prior.contour_sizes, image.shape, offset if confident else (0, 0))
    band = mask.dilated(round(cfg.band_mm / scale), image.shape, cv2.MORPH_ELLIPSE) if mask else None
    return Registration(mask, band, confident, offset_mm, ncc, gap, texture_std)


def clip(mask: so.Mask, band: so.Mask | None) -> so.Mask | None:
    box = so._intersection(mask.box, band.box) if band else None
    if box is None:
        return None
    pixels = mask.pixels[so._slice(box, mask.box[:2])] & band.pixels[so._slice(box, band.box[:2])]
    return so._trim(box, pixels) if pixels.any() else None


def identity_overlap(mask: so.Mask, band: so.Mask | None, prior: so.Mask | None = None) -> Overlap:
    part = clip(mask, band)
    if part is None:
        return Overlap()
    reference = prior if prior is not None else band
    raw = clip(mask, prior) if prior is not None else part
    count = cv2.countNonZero(part.pixels)
    return Overlap(count / cv2.countNonZero(mask.pixels),
                   cv2.countNonZero(raw.pixels) / cv2.countNonZero(reference.pixels) if raw else 0., count)


def pick_constraint(band: so.Mask, pixels: np.ndarray, x: int, y: int) -> np.ndarray:
    """裁掉先验带之外的扎点，保持原候选掩膜及得分。"""
    out = np.zeros_like(pixels)
    box = (x, y, x + pixels.shape[1], y + pixels.shape[0])
    if (overlap := so._intersection(box, band.box)) is not None:
        region = so._slice(overlap, (x, y))
        out[region] = pixels[region] & band.pixels[so._slice(overlap, band.box[:2])]
    return out


def _background(od, band: np.ndarray, centers, normals, scale, cfg):
    """分别估计法向两侧的背景吸光，较暗的一侧也必须亮于暗脊。"""
    ys, xs = centers.T[::-1]
    distance = so._distance_transform(band)[ys, xs]
    # 在带外取三个位置，排除因弯折或交叉仍落在带内的位置。
    spacing = cfg.background_offset_mm / scale
    radii = distance[:, None] + spacing * np.array([0.5, 1., 1.5])
    shifts = normals[:, None, :] * radii[:, :, None]
    samples = []
    for sign in (-1, 1):
        u, v = np.rint(centers[:, None, :] + sign * shifts).astype(int).transpose(2, 0, 1)
        valid = (u >= 0) & (v >= 0) & (u < od.shape[1]) & (v < od.shape[0])
        u = np.clip(u, 0, od.shape[1] - 1)
        v = np.clip(v, 0, od.shape[0] - 1)
        valid &= band[v, u] == 0
        # 忽略越界及同一先验带的取样，双方均需要有效背景。
        values = np.ma.array(od[v, u], mask=~valid)
        samples.append(np.ma.median(values, axis=1).filled(np.inf))
    return np.maximum(*samples)


def _guided_depth_map(image, registration: Registration, allowed, scale: float, cfg: FinePriorConfig):
    band = registration.band
    if not registration.confident or band is None or registration.mask is None:
        return None
    pad = math.ceil((cfg.band_mm + 2 * cfg.background_offset_mm) / scale)
    box = so._expand(band.box, pad, image.shape)
    footprint = band.placed(box)
    skeleton = skeletonize(registration.mask.placed(box) != 0)
    ys, xs = np.nonzero(skeleton)
    if not len(xs):
        return None
    normals, counts = _normals(skeleton, ys, xs, max(1, round(cfg.normal_window_mm / scale)))
    patch = image[so._slice(box)]
    od = cv2.LUT(patch, so._NEG_LOG)
    if image.ndim == 3:
        od = od.mean(axis=-1)
    background = _background(od, footprint, np.column_stack((xs, ys)), normals, scale, cfg)
    nearest_y, nearest_x = distance_transform_edt(~skeleton, return_distances=False, return_indices=True)
    reference = np.full(skeleton.shape, np.inf, np.float32)
    reference[ys, xs] = np.where(counts >= 2, background, np.inf)
    depth = od - reference[nearest_y, nearest_x]
    dark = ((depth >= cfg.min_depth) & (footprint != 0)).astype(np.uint8)
    if allowed is not None:
        dark &= allowed[so._slice(box)] != 0
    return box, depth, dark


def guided_masks(image, registration: Registration, allowed, scale: float, cfg: FinePriorConfig,
                 depth_percentile: float):
    """沿投影骨架取法向背景，仅保留真实暗像素构成的连续段。"""
    computed = _guided_depth_map(image, registration, allowed, scale, cfg)
    if computed is None:
        return
    box, depth, dark = computed
    min_pixels = max(2, round(cfg.guided_min_area_mm2 / scale**2))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < min_pixels:
            continue
        pixels = labels[y:y + h, x:x + w] == index
        local = (x, y, x + w, y + h)
        mask = so.Mask(tuple(v + box[i % 2] for i, v in enumerate(local)), pixels.astype(np.uint8) * 255)
        if clip(mask, registration.mask) is not None:
            yield mask, float(np.percentile(depth[so._slice(local)][pixels], depth_percentile))


def guided_candidates(image, registration: Registration, allowed, scale: float, cfg: FinePriorConfig,
                      depth_percentile: float):
    """提取先验带内连续暗脊并按碎段间隙归并，返回 (掩膜, 局部分位吸光, 碎段数)。"""
    computed = _guided_depth_map(image, registration, allowed, scale, cfg)
    if computed is None:
        return
    box, depth, dark = computed
    min_pixels = max(2, round(cfg.guided_min_area_mm2 / scale**2))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    segments = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < min_pixels:
            continue
        pixels = labels[y:y + h, x:x + w] == index
        local = (x, y, x + w, y + h)
        mask = so.Mask(tuple(v + box[i % 2] for i, v in enumerate(local)), pixels.astype(np.uint8) * 255)
        if clip(mask, registration.mask) is not None:
            segments.append(mask)
    if not segments:
        return
    gap = round(cfg.fragment_gap_mm / scale)
    expanded = [m.dilated(gap, image.shape, cv2.MORPH_ELLIPSE) for m in segments]
    groups = so._clusters([m.box for m in expanded],
                          lambda a, b: so._overlap(expanded[a], expanded[b]))
    for group in groups:
        if len(group) == 1:
            merged = segments[group[0]]
        else:
            mbox = so._bounds([segments[i].box for i in group])
            mpixels = so._zeros(mbox)
            for i in group:
                seg = segments[i]
                mpixels[so._slice(seg.box, mbox[:2])] |= seg.pixels
            merged = so.Mask(mbox, mpixels)
        local_box = tuple(merged.box[i] - box[i % 2] for i in range(4))
        vals = depth[so._slice(local_box)][merged.pixels != 0]
        yield merged, float(np.percentile(vals, depth_percentile)), len(group)
