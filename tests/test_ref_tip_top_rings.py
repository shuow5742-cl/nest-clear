"""主相机同心车削纹标定锥尖检测器（RefTipTopRingsDetector）单元测试与实拍冒烟测试。"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from nest_clear.tooloffset.ref_tip_top_rings import (
    RefTipTopRingsConfig,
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


def test_ref_tip_top_rings_rejects_high_texture_plane():
    """高亮高纹理磨砂金属板平面必须被暗背景与同心纹检查拒绝，并锁定真锥。"""
    rng = np.random.default_rng(7)
    # 1) 纯高纹理大面积亮板 -> 必须拒绝
    yy, xx = np.indices((1200, 1600), dtype=np.float32)
    plate = 175.0 + 28.0 * np.sin(0.55 * xx + 0.15 * yy) + rng.normal(0.0, 5.0, (1200, 1600)).astype(np.float32)
    plate_img = np.clip(np.rint(plate), 0, 255).astype(np.uint8)
    det = RefTipTopRingsDetector(RefTipTopRingsConfig(min_rings=8, dark_window=True))
    res_plate = det.detect(plate_img)
    assert res_plate.point_uv is None and res_plate.focused is False

    # 2) 右上角高纹理金属板 + 中央暗窗内真锥 -> 必须锁定真锥
    scene = plate_img.copy()
    cv2.circle(scene, (800, 600), 210, 18, -1)
    cone = _make_synthetic_ring_cone((440, 440), tip_true=(222.4, 224.6), noise_sigma=2.0)
    scene[380:820, 580:1020] = np.where(cone > 24, cone, 18)
    res_scene = det.detect(scene, roi=(160, 120, 1440, 1080))
    assert res_scene.focused and res_scene.point_uv is not None, res_scene.diagnostic
    assert math.hypot(res_scene.point_uv[0] - 802.4, res_scene.point_uv[1] - 604.6) <= 1.0


def test_ref_tip_top_rings_field_regression_6000us_and_views5():
    """回归 6000µs 偏暗现场帧与 views5 10000µs 全部 7 段，均须锁定真实锥尖且不锁到金属板。"""
    import json

    tooloffset_dir = Path("/home/shuow/nest-clear-field/20261130_tooloffset1")
    views_root = Path("/home/shuow/nest-clear-field/20261130_maincam_reftip")
    if not (tooloffset_dir / "tri_s01_f1_raw.png").is_file() or not (views_root / "views5/index.csv").is_file():
        pytest.skip("现场实拍回归目录未随仓库分发")

    det = RefTipTopRingsDetector(RefTipTopRingsConfig(min_rings=8, dark_window=True, dark_surround_ratio=0.65))
    # 1) 6000µs 偏暗现场帧 tri_s01_f1_raw / tri_s02_f1_raw（不能再锁到 (3185, 394) / (449, 526) 金属板）
    for fname, expected_uv in (
        ("tri_s01_f1_raw.png", (2022.03, 2079.57)),
        ("tri_s02_f1_raw.png", (2018.39, 2476.98)),
    ):
        img = cv2.imread(str(tooloffset_dir / fname))
        h, w = img.shape[:2]
        roi = (int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h))
        res = det.detect(img, roi=roi)
        assert res.focused and res.point_uv is not None, f"{fname}: {res.diagnostic}"
        assert res.ring_count >= 15
        assert math.hypot(res.point_uv[0] - expected_uv[0], res.point_uv[1] - expected_uv[1]) <= 3.0
        ovl = render_ref_tip_top_rings_overlay(img, res, title=fname, crop_size=600, show_legacy=False, roi=roi)
        assert ovl.shape == (600, 600, 3)

    # 2) views5 全部 7 段 10000µs 实拍帧，各段中位数与 T102-A 结果偏差 <= 3px
    summary = json.loads((views_root / "analysis/summary.json").read_text(encoding="utf-8"))
    with (views_root / "views5/index.csv").open(newline="", encoding="utf-8-sig") as stream:
        by_seq = {int(row["seq"]): row["filename"] for row in csv.DictReader(stream)}
    for seg in summary["segments"]:
        lo, hi = seg["trimmed_range"]
        seqs = sorted(set(int(s) for s in np.rint(np.linspace(lo, hi, min(5, hi - lo + 1)))))
        pts = []
        for seq in seqs:
            img = cv2.imread(str(views_root / "views5" / by_seq[seq]))
            h, w = img.shape[:2]
            roi = (int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h))
            res = det.detect(img, roi=roi)
            assert res.focused and res.point_uv is not None, f"{seg['key']} #{seq}: {res.diagnostic}"
            pts.append(res.point_uv)
        med = tuple(float(v) for v in np.median(pts, axis=0))
        ref = seg["rings"]["median_uv"]
        assert math.hypot(med[0] - ref[0], med[1] - ref[1]) <= 3.0, seg["key"]


@pytest.mark.parametrize("clamp_px", [None, 2.0])
def test_ref_tip_top_rings_sector_boundary_with_glare(clamp_px):
    """同位姿橙色扇区、径向亮边及碎屑干扰下，外推应落在同一锥尖。"""
    # 2026-12-04，005148_27592 的 s03 f1/f4，原图裁剪原点 (2290, 1874)。
    # 两张原始裁剪在旧算法下分别锁到不同的伪圆心。
    detector = RefTipTopRingsDetector(RefTipTopRingsConfig(min_rings=8, flat_top_clamp_px=clamp_px))
    data = Path(__file__).parent / "data"
    points = []
    for name in ("reftip_sector_f1.png", "reftip_sector_f4.png"):
        result = detector.detect(cv2.imread(str(data / name)))
        assert result.focused, result.diagnostic
        assert result.ring_count >= 15
        assert math.dist(result.point_uv, (243.1, 229.0)) < 1.0
        points.append(result.point_uv)
    assert math.dist(*points) < 0.5
