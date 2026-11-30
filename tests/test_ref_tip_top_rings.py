"""主相机同心车削纹标定锥尖检测器（RefTipTopRingsDetector）单元测试与实拍冒烟测试。"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from nest_clear.tooloffset.ref_tip_top_rings import (
    RefTipTopRingsDetector,
    render_ref_tip_top_rings_overlay,
)


def _make_synthetic_ring_cone(
    size: tuple[int, int] = (640, 480),
    tip_true: tuple[float, float] = (322.35, 248.65),
    tilt_xy: tuple[float, float] = (0.05, 0.22),
    *,
    r_max: float = 110.0,
    ring_period: float = 8.5,
    flat_radius: float = 5.0,
    flat_brightness: float = 180.0,
    sector_jump: bool = True,
    noise_sigma: float = 3.0,
    bgr: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """生成带斜视椭圆偏移、磨平平台、扇形亮度变化与高斯噪声的同心车削纹标定锥图像。"""
    w, h = size
    ss = 4
    sh, sw = h * ss, w * ss
    y, x = (np.indices((sh, sw), dtype=np.float32) + 0.5) / ss - 0.5
    tilt_x, tilt_y = tilt_xy
    k_norm = math.hypot(tilt_x, tilt_y)

    r = np.hypot(x - tip_true[0], y - tip_true[1])
    for _ in range(3):
        cx = tip_true[0] + r * tilt_x
        cy = tip_true[1] + r * tilt_y
        ux, uy = x - cx, y - cy
        if k_norm > 1e-6:
            ex, ey = tilt_x / k_norm, tilt_y / k_norm
            proj = ux * ex + uy * ey
            ux = ux + (1.0 / 0.94 - 1.0) * proj * ex
            uy = uy + (1.0 / 0.94 - 1.0) * proj * ey
        r = np.hypot(ux, uy)

    in_cone = r <= r_max
    in_flat = r <= flat_radius
    base_val = 120.0 + 32.0 * np.sin(2.0 * math.pi * r / ring_period)
    ang = np.arctan2(y - tip_true[1], x - tip_true[0])
    if sector_jump:
        sec = np.where((ang > -1.8) & (ang < -0.5), 1.45, np.where((ang > 0.8) & (ang < 2.2), 0.55, 1.0))
        base_val = base_val * sec

    gray = np.where(in_cone, np.where(in_flat, flat_brightness, base_val), 18.0)
    gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.7)
    rng = np.random.default_rng(seed)

    if not bgr:
        if noise_sigma > 0:
            gray = gray + rng.normal(0.0, noise_sigma, gray.shape).astype(np.float32)
        return np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # 构造带扇形冷暖色偏的 BGR 彩色合成图
    ang_full = np.arctan2(
        np.arange(h, dtype=np.float32)[:, None] - tip_true[1],
        np.arange(w, dtype=np.float32)[None, :] - tip_true[0],
    )
    warm = (ang_full > -2.0) & (ang_full < 0.2)
    b_ch = np.where(warm, 0.35 * gray, 1.05 * gray)
    g_ch = np.where(warm, 0.75 * gray, 1.00 * gray)
    r_ch = np.where(warm, 1.25 * gray, 0.95 * gray)
    img_bgr = np.stack((b_ch, g_ch, r_ch), axis=2)
    if noise_sigma > 0:
        img_bgr = img_bgr + rng.normal(0.0, noise_sigma, img_bgr.shape).astype(np.float32)
    return np.clip(np.rint(img_bgr), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("tilt_xy", "flat_brightness", "noise_sigma", "bgr", "roi"),
    [
        ((0.05, 0.22), 220.0, 2.0, False, None),
        ((-0.18, 0.28), 80.0, 3.0, False, None),
        ((0.15, -0.25), 150.0, 5.0, False, None),
        ((-0.12, -0.20), 210.0, 2.5, True, (120, 60, 540, 440)),
    ],
)
def test_ref_tip_top_rings_synthetic_cones(tilt_xy, flat_brightness, noise_sigma, bgr, roi):
    tip_true = (322.35, 248.65)
    img = _make_synthetic_ring_cone(
        tip_true=tip_true,
        tilt_xy=tilt_xy,
        flat_brightness=flat_brightness,
        noise_sigma=noise_sigma,
        bgr=bgr,
    )
    det = RefTipTopRingsDetector()
    res = det.detect(img, roi=roi)
    assert res.focused is True, res.diagnostic
    assert res.point_uv is not None
    assert res.ring_count >= 12
    assert res.extrap_rms_px is not None and res.extrap_rms_px <= 0.5
    assert res.quality > 0.6 and res.elapsed_ms > 0.0
    err_px = math.hypot(res.point_uv[0] - tip_true[0], res.point_uv[1] - tip_true[1])
    assert err_px <= 0.5

    ovl = render_ref_tip_top_rings_overlay(img, res, title="合成测试", crop_size=600)
    assert ovl.ndim == 3 and ovl.shape[2] == 3 and ovl.dtype == np.uint8


def test_ref_tip_top_rings_blank_and_invalid():
    det = RefTipTopRingsDetector()
    blank = np.full((480, 640), 128, dtype=np.uint8)
    res = det.detect(blank)
    assert res.point_uv is None
    assert res.focused is False
    assert "未识别到" in res.diagnostic

    with pytest.raises(ValueError):
        det.detect(np.zeros((10, 10), dtype=np.float32))


def test_ref_tip_top_rings_real_views5_smoke():
    views_dir = Path("/home/shuow/nest-clear-field/20261130_maincam_reftip/views5")
    index_csv = views_dir / "index.csv"
    if not index_csv.is_file():
        pytest.skip("实拍数据 views5 未随仓库分发")

    with index_csv.open(newline="", encoding="utf-8-sig") as stream:
        by_seq = {int(row["seq"]): row["filename"] for row in csv.DictReader(stream)}

    f_o1 = views_dir / by_seq[250]
    f_x10 = views_dir / by_seq[327]
    det = RefTipTopRingsDetector()

    res_o1 = det.detect(cv2.imread(str(f_o1)))
    res_x10 = det.detect(cv2.imread(str(f_x10)))

    assert res_o1.focused and res_o1.point_uv is not None, res_o1.diagnostic
    assert res_x10.focused and res_x10.point_uv is not None, res_x10.diagnostic
    assert res_o1.ring_count >= 15 and res_x10.ring_count >= 15
    assert res_o1.extrap_rms_px is not None and res_o1.extrap_rms_px < 1.5
    assert res_x10.extrap_rms_px is not None and res_x10.extrap_rms_px < 1.5

    du = res_x10.point_uv[0] - res_o1.point_uv[0]
    dv = res_x10.point_uv[1] - res_o1.point_uv[1]
    # +10mm X 运动对应主相机 +v 方向约 393-396 px 位移
    assert abs(du) < 10.0
    assert 375.0 <= dv <= 415.0
