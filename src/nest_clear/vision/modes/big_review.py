"""大毛的识别窗边界判定和物理门后的颜色复核。"""

import math

import cv2
import numpy as np

from nest_clear.config import BigReviewConfig
from ..film_window import WindowLocation, candidate_in_window
from ..hair import HairCandidate


def contour_in_window(candidate: HairCandidate, location: WindowLocation) -> bool:
    """外接矩形可能跨过斜边，改查实际轮廓并容许一像素的栅格误差。"""
    if candidate_in_window(candidate, location):
        return True
    return (len(candidate.polygon) >= 3 and location.contains(candidate.pick_uv)
            and location.contains(candidate.identity_uv)
            and all(cv2.pointPolygonTest(location.inset, tuple(map(float, point)), True) >= -1
                    for point in candidate.polygon))


def _polygon_roi(image: np.ndarray, candidate: HairCandidate, pad_px: int):
    """截取候选外接局部区域并光栅化带 1 px 零边界的轮廓掩膜。"""
    if image.ndim != 3 or image.shape[2] != 3 or len(candidate.polygon) < 3:
        return None
    polygon = np.asarray(candidate.polygon, np.float32)
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int)
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int) + 1
    left, top = max(0, x0 - pad_px), max(0, y0 - pad_px)
    right, bottom = min(image.shape[1], x1 + pad_px), min(image.shape[0], y1 + pad_px)
    if left >= right or top >= bottom:
        return None
    mask = np.zeros((bottom - top + 2, right - left + 2), np.uint8)
    points = np.rint((polygon - [left - 1, top - 1]) * 256).astype(np.int32)
    cv2.fillPoly(mask, [points], 1, shift=8)
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    roi = image[top:bottom, left:right]
    inside = mask[1:-1, 1:-1] != 0
    pixels = roi[inside]
    if not len(pixels):
        return None
    return roi, mask, pixels, (left, top, right, bottom)


def saturation_median(image: np.ndarray, candidate: HairCandidate) -> float | None:
    """按原图多边形取逐像素饱和度中位数，避开候选外的燕丝和背景。"""
    region = _polygon_roi(image, candidate, 0)
    if region is None:
        return None
    _, _, pixels, _ = region
    peak = pixels.max(axis=1)
    saturation = np.divide(peak - pixels.min(axis=1), peak, out=np.zeros(len(peak)), where=peak != 0)
    return float(np.median(saturation))


def absorbance_b_minus_r(image: np.ndarray, candidate: HairCandidate, scale_mm: float, *,
                         film_mask: np.ndarray | None = None) -> float | None:
    """比较候选轮廓与周围环带背景的蓝红吸光差 A_B - A_R。"""
    if not math.isfinite(scale_mm) or scale_mm <= 0:
        return None
    pad_px = math.ceil(0.8 / scale_mm) + 3
    region = _polygon_roi(image, candidate, pad_px)
    if region is None:
        return None
    roi, mask, pixels, (left, top, right, bottom) = region
    bg_dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * scale_mm
    ring = (bg_dist > 0.2) & (bg_dist <= 0.8)
    if film_mask is not None:
        ring &= film_mask[top:bottom, left:right] != 0
    bg = roi[ring]
    if not len(bg):
        return None
    med_px = np.median(pixels, axis=0)
    med_bg = np.median(bg, axis=0)
    return float(math.log((med_bg[0] + 2.0) / (med_px[0] + 2.0))
                 - math.log((med_bg[2] + 2.0) / (med_px[2] + 2.0)))


def review_candidate(image: np.ndarray, candidate: HairCandidate, scale_um_per_px: float,
                     review: BigReviewConfig, *, film_mask: np.ndarray | None = None) -> str | None:
    """以饱和度主门、蓝红吸光差及极暗黑毛旁路复核候选，返回拒绝原因或 None。"""
    saturation = saturation_median(image, candidate)
    if saturation is None or saturation < review.min_saturation:
        return "big_review_saturation"
    if candidate.gray_ratio is not None and candidate.gray_ratio <= review.black_max_gray_ratio:
        return None
    absorbance = absorbance_b_minus_r(image, candidate, scale_um_per_px / 1000.0, film_mask=film_mask)
    if absorbance is None or absorbance < review.min_absorbance_b_minus_r:
        return "big_review_absorbance"
    return None
