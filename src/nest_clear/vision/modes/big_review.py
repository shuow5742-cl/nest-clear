"""大毛的识别窗边界判定和物理门后的颜色复核。"""

import math

import cv2
import numpy as np

from nest_clear.config import BigReviewConfig
from ..film_window import WindowLocation, candidate_in_window
from ..hair import HairCandidate, _kernels


def contour_in_window(candidate: HairCandidate, location: WindowLocation) -> bool:
    """外接矩形可能跨过斜边，改查实际轮廓并容许一像素的栅格误差。"""
    if candidate_in_window(candidate, location):
        return True
    if not (len(candidate.polygon) >= 3 and location.contains(candidate.pick_uv)
            and location.contains(candidate.identity_uv)):
        return False
    if _kernels.njit is not None and len(location.inset) >= 3:
        poly_xy = np.asarray(candidate.polygon, dtype=np.float64)
        inset_xy = np.asarray(location.inset, dtype=np.float64)
        status = _kernels.polygon_inset_status(poly_xy, inset_xy, -1.0)
        if status != 2:
            return status == 1
    return all(cv2.pointPolygonTest(location.inset, tuple(map(float, point)), True) >= -1
               for point in candidate.polygon)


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
    return roi, mask, inside, pixels, (left, top, right, bottom)


def _ring_region(image: np.ndarray, candidate: HairCandidate, scale_mm: float, *,
                 film_mask: np.ndarray | None = None):
    """提取候选 ROI、轮廓内像素与 0.2–0.8 mm 背景环带掩膜。"""
    if not math.isfinite(scale_mm) or scale_mm <= 0:
        return None
    pad_px = math.ceil(0.8 / scale_mm) + 3
    region = _polygon_roi(image, candidate, pad_px)
    if region is None:
        return None
    roi, mask, inside, pixels, (left, top, right, bottom) = region
    bg_dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * scale_mm
    ring = (bg_dist > 0.2) & (bg_dist <= 0.8)
    if film_mask is not None:
        ring &= film_mask[top:bottom, left:right] != 0
    return roi, inside, pixels, ring, (left, top, right, bottom)


def _saturation_from_pixels(pixels: np.ndarray) -> float:
    if _kernels.njit is not None and pixels.dtype == np.uint8 and pixels.ndim == 2 and pixels.shape[1] == 3 and len(pixels):
        return _kernels.saturation_median_u8(pixels)
    peak = pixels.max(axis=1)
    saturation = np.divide(peak - pixels.min(axis=1), peak, out=np.zeros(len(peak)), where=peak != 0)
    return float(np.median(saturation))


def saturation_median(image: np.ndarray, candidate: HairCandidate) -> float | None:
    """按原图多边形取逐像素饱和度中位数，避开候选外的燕丝和背景。"""
    region = _polygon_roi(image, candidate, 0)
    if region is None:
        return None
    _, _, _, pixels, _ = region
    return _saturation_from_pixels(pixels)


def _edge_gradient_from_roi(gray_roi: np.ndarray, inside: np.ndarray, scale_mm: float,
                            bounds: tuple[int, int, int, int], image_shape: tuple[int, ...]) -> float | None:
    left, top, _, _ = bounds
    gx = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    contours, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    strengths = []
    for contour in contours:
        xy = contour[:, 0, :]
        tangent = np.roll(xy, -2, axis=0) - np.roll(xy, 2, axis=0)
        norm = np.linalg.norm(tangent, axis=1)
        valid = ((norm > 0) & (xy[:, 0] + left > 0) & (xy[:, 0] + left < image_shape[1] - 1)
                 & (xy[:, 1] + top > 0) & (xy[:, 1] + top < image_shape[0] - 1))
        x, y = xy[valid].T
        tx, ty = tangent[valid].T
        if len(x):
            strengths.append(np.abs(-ty * gx[y, x] + tx * gy[y, x]) / norm[valid])
    if not strengths:
        return None
    return float(np.median(np.concatenate(strengths)) / scale_mm)


def edge_normal_gradient_per_mm(image: np.ndarray, candidate: HairCandidate, scale_mm: float) -> float | None:
    """按候选轮廓法向梯度中位数（灰度/mm）衡量边缘清晰度，滤除模糊暗影。"""
    if not math.isfinite(scale_mm) or scale_mm <= 0:
        return None
    region = _polygon_roi(image, candidate, 2)
    if region is None:
        return None
    roi, _, inside, _, bounds = region
    return _edge_gradient_from_roi(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), inside, scale_mm, bounds, image.shape)


def _median_bgr(pixels: np.ndarray):
    """求 BGR 像素数组各通道中位数，Nx3 uint8 且 numba 可用时走直方图核，否则回退 np.median。"""
    if _kernels.njit is not None and pixels.dtype == np.uint8 and pixels.ndim == 2 and pixels.shape[1] == 3:
        return _kernels.median_u8_bgr(pixels)
    return np.median(pixels, axis=0)


def absorbance_b_minus_r(image: np.ndarray, candidate: HairCandidate, scale_mm: float, *,
                         film_mask: np.ndarray | None = None) -> float | None:
    """比较候选轮廓与周围环带背景的蓝红吸光差 A_B - A_R。"""
    region = _ring_region(image, candidate, scale_mm, film_mask=film_mask)
    if region is None:
        return None
    roi, _, pixels, ring, _ = region
    bg = roi[ring]
    if not len(bg):
        return None
    med_px = _median_bgr(pixels)
    med_bg = _median_bgr(bg)
    return float(math.log((med_bg[0] + 2.0) / (med_px[0] + 2.0))
                 - math.log((med_bg[2] + 2.0) / (med_px[2] + 2.0)))


def review_candidate(image: np.ndarray, candidate: HairCandidate, scale_um_per_px: float,
                     review: BigReviewConfig, *, film_mask: np.ndarray | None = None) -> str | None:
    """以饱和度、反光背景、边缘梯度及蓝红吸光差（极暗黑毛旁路）复核候选，返回拒绝原因或 None。"""
    scale_mm = scale_um_per_px / 1000.0
    need_ring = (review.max_bg_gray_median is not None
                 or review.min_edge_gradient_per_mm is not None
                 or candidate.gray_ratio is None
                 or candidate.gray_ratio > review.black_max_gray_ratio)
    if not need_ring:
        sat = saturation_median(image, candidate)
        return "big_review_saturation" if sat is None or sat < review.min_saturation else None
    region = _ring_region(image, candidate, scale_mm, film_mask=film_mask)
    if region is None:
        sat = saturation_median(image, candidate)
        if sat is None or sat < review.min_saturation:
            return "big_review_saturation"
        if review.min_edge_gradient_per_mm is not None:
            return "big_review_edge_gradient"
        if review.max_bg_gray_median is not None:
            return "big_review_glare_bg"
        return "big_review_absorbance"
    roi, inside, pixels, ring, bounds = region
    if _saturation_from_pixels(pixels) < review.min_saturation:
        return "big_review_saturation"
    if review.min_edge_gradient_per_mm is not None:
        grad = _edge_gradient_from_roi(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), inside, scale_mm, bounds, image.shape)
        if grad is None or grad < review.min_edge_gradient_per_mm:
            return "big_review_edge_gradient"
    bg = roi[ring]
    if review.max_bg_gray_median is not None:
        if not len(bg):
            return "big_review_glare_bg"
        gray_bg = cv2.cvtColor(bg.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).ravel()
        bg_med = (_kernels.percentile_u8_flat(gray_bg, 50.0)
                  if _kernels.njit is not None and gray_bg.dtype == np.uint8
                  else float(np.median(gray_bg)))
        if bg_med > review.max_bg_gray_median:
            return "big_review_glare_bg"
    if candidate.gray_ratio is not None and candidate.gray_ratio <= review.black_max_gray_ratio:
        return None
    if not len(bg):
        return "big_review_absorbance"
    med_px = _median_bgr(pixels)
    med_bg = _median_bgr(bg)
    absorbance = float(math.log((med_bg[0] + 2.0) / (med_px[0] + 2.0))
                       - math.log((med_bg[2] + 2.0) / (med_px[2] + 2.0)))
    if absorbance < review.min_absorbance_b_minus_r:
        return "big_review_absorbance"
    return None
