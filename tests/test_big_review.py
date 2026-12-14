"""大毛复核（big_review）单元测试：开关关闭等价性、两类拒绝/放行规则与轮廓内窗。"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.config import BigReviewConfig, load_config
from nest_clear.guard import GuardError
from nest_clear.vision.film_window import WindowLocation, candidate_in_window
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair import HairCandidate, HairDetectConfig
from nest_clear.vision.modes.big import BigHairMode
from nest_clear.vision.modes.big_review import (
    absorbance_b_minus_r,
    contour_in_window,
    edge_normal_gradient_per_mm,
    review_candidate,
    saturation_median,
)
from nest_clear.vision.modes.frame import HairFrame

CONFIG = Path("config/nest_clear.yaml")
POSE = (0.0, 0.0, 0.0)


@pytest.fixture
def calibration():
    return Calibration(
        np.array([[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        np.eye(3),
        np.zeros(3),
        26.2,
    )


def _candidate(polygon, *, bbox=None, gray_ratio=0.60, dark_frac=0.30):
    poly = tuple((float(x), float(y)) for x, y in polygon)
    if bbox is None:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        bbox = (min(xs), min(ys), max(xs) + 1.0, max(ys) + 1.0)
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    length_px = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    area_px = cv2.contourArea(np.asarray(poly, np.float32))
    return HairCandidate(
        (cx, cy),
        None,
        poly,
        bbox,
        (cx, cy),
        float(length_px),
        float(area_px),
        gray_ratio,
        dark_frac,
        None,
        "cv-dark",
    )


def _frame(image, calibration, candidates, *, crop=None, location=None):
    return HairFrame(
        image=image,
        pose=POSE,
        calibration=calibration,
        crop=crop,
        location=location,
        detect=lambda _: list(candidates),
        scaled_config=HairDetectConfig(),
        scale=lambda: 26.2,
        ignored=lambda _: False,
        assign_responsibility=lambda _: None,
        apply_exposure=lambda obs, res: None,
        cycle=SimpleNamespace(is_attempted=lambda _: False, exposure_gate=False),
    )


def test_big_review_disabled_preserves_legacy_behavior(calibration):
    cfg = load_config(CONFIG, require_tools=False)
    # 生产配置已打开 big_review；这里显式关闭，检验关闭时与原链路一致。
    cfg = replace(cfg, vision=replace(cfg.vision, big_review=replace(cfg.vision.big_review, enabled=False)))
    assert cfg.vision.big_review.enabled is False
    assert cfg.vision.big_hair_detector == cfg.vision.hair_detector

    image = np.full((300, 300, 3), 200, np.uint8)
    poly = [(60, 120), (220, 120), (220, 145), (60, 145)]
    cv2.fillPoly(image, [np.asarray(poly, np.int32)], (80, 80, 80))
    gray_cand = _candidate(poly, gray_ratio=0.40, dark_frac=0.50)

    mode = BigHairMode(replace(cfg.vision, big_review=replace(cfg.vision.big_review, enabled=False)))
    coarse = mode.coarse(_frame(image, calibration, [gray_cand]))
    assert len(coarse["observations"]) == 1
    assert coarse["observations"][0].status == "eligible"
    assert coarse["observations"][0].reason is None


def test_big_review_rejects_false_positives_and_accepts_hairs(calibration):
    cfg = load_config(CONFIG, require_tools=False)
    enabled_vision = replace(
        cfg.vision,
        big_review=replace(
            cfg.vision.big_review,
            enabled=True,
            min_saturation=0.15,
            min_absorbance_b_minus_r=0.02,
            black_max_gray_ratio=0.45,
        ),
    )
    mode = BigHairMode(enabled_vision)

    image = np.full((420, 560, 3), 200, np.uint8)
    # 1) Neutral gray shadow/strand: saturation ~ 0 < 0.15 -> big_review_saturation
    gray_poly = [(210, 150), (370, 150), (370, 174), (210, 174)]
    cv2.fillPoly(image, [np.asarray(gray_poly, np.int32)], (110, 110, 110))
    gray_cand = _candidate(gray_poly, gray_ratio=0.55, dark_frac=0.30)

    # 2) Saturated blue-tinted / non-blue-absorbing edge (B > R -> A_B - A_R < 0), G > 0.45 -> big_review_absorbance
    blue_poly = [(210, 260), (370, 260), (370, 284), (210, 284)]
    cv2.fillPoly(image, [np.asarray(blue_poly, np.int32)], (160, 130, 110))
    blue_cand = _candidate(blue_poly, gray_ratio=0.65, dark_frac=0.25)

    # 3) Brown feather: B < R -> high saturation and positive A_B - A_R -> eligible
    brown_poly = [(210, 205), (370, 205), (370, 229), (210, 229)]
    cv2.fillPoly(image, [np.asarray(brown_poly, np.int32)], (45, 75, 115))
    brown_cand = _candidate(brown_poly, gray_ratio=0.55, dark_frac=0.40)

    # 4) Jet-black hair: saturated (sat >= 0.15) and very dark (gray_ratio <= 0.45), even if A_B - A_R < 0.02
    black_poly = [(210, 315), (370, 315), (370, 339), (210, 339)]
    cv2.fillPoly(image, [np.asarray(black_poly, np.int32)], (35, 30, 26))
    black_cand = _candidate(black_poly, gray_ratio=0.15, dark_frac=0.70)

    assert saturation_median(image, gray_cand) == pytest.approx(0.0, abs=1e-6)
    assert absorbance_b_minus_r(image, brown_cand, 0.0262) > 0.4
    assert absorbance_b_minus_r(image, blue_cand, 0.0262) < 0.0

    coarse = mode.coarse(_frame(image, calibration, [gray_cand, blue_cand, brown_cand, black_cand]))
    statuses = [(o.status, o.reason) for o in coarse["observations"]]
    assert statuses == [
        ("rejected", "big_review_saturation"),
        ("rejected", "big_review_absorbance"),
        ("eligible", None),
        ("eligible", None),
    ]

    # Fine mode applies the exact same review rules and skips rejected false positives
    fine = mode.fine(_frame(image, calibration, [gray_cand, blue_cand, brown_cand]))
    assert fine["fine_result"].status == "ok"
    assert fine["fine_result"].candidate is brown_cand


def test_contour_in_window_accepts_diagonal_contour_whose_bbox_crosses_inset():
    inset = np.float32([(50, 50), (250, 50), (250, 250), (50, 250)])
    # Rotate window 45 degrees: diagonal contour fits inside inset, while axis-aligned bbox corners protrude.
    diamond = np.float32([(150, 50), (250, 150), (150, 250), (50, 150)])
    location = WindowLocation(diamond, diamond, "markers", 8, 0.0)
    cand = _candidate([(150, 62), (235, 148), (225, 158), (140, 72)])
    assert not candidate_in_window(cand, location)
    assert contour_in_window(cand, location)


def test_big_review_config_validation(tmp_path):
    data = yaml.safe_load(CONFIG.read_text())
    data["vision"]["big_review"]["min_saturation"] = 1.5
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match="vision.big_review.min_saturation"):
        load_config(bad, require_tools=False)


def test_review_candidate_missing_background_fails_closed():
    image = np.full((30, 30, 3), (45, 75, 115), np.uint8)
    cand = _candidate([(0, 0), (29, 0), (29, 29), (0, 29)], gray_ratio=0.70)
    cfg = BigReviewConfig(enabled=True, min_saturation=0.15, min_absorbance_b_minus_r=0.02, black_max_gray_ratio=0.45)
    assert review_candidate(image, cand, 26.2, cfg) == "big_review_absorbance"


def test_big_review_rejects_glare_bg_and_blurry_shadow_gradient(calibration, tmp_path):
    cfg = load_config(CONFIG, require_tools=False)
    assert cfg.vision.big_review.max_bg_gray_median == pytest.approx(210.0)
    assert cfg.vision.big_review.min_edge_gradient_per_mm is None  # 生产配置暂不启用梯度门

    # 1) Glare-adjacent shadow: bright surrounding ring (> 210) even when gray_ratio <= 0.45.
    glare = np.full((360, 480, 3), 240, np.uint8)
    poly = [(140, 150), (300, 150), (300, 174), (140, 174)]
    cv2.fillPoly(glare, [np.asarray(poly, np.int32)], (55, 80, 105))
    glare_cand = _candidate(poly, gray_ratio=0.40, dark_frac=0.40)
    assert review_candidate(glare, glare_cand, 26.2, cfg.vision.big_review) == "big_review_glare_bg"

    # 2) Soft diffuse shadow: blurred boundary has low normal gradient (< 192 / mm).
    diffuse = np.full((360, 480, 3), 140, np.uint8)
    cv2.fillPoly(diffuse, [np.asarray(poly, np.int32)], (60, 90, 120))
    diffuse = cv2.GaussianBlur(diffuse, (0, 0), 12.0)
    diffuse_cand = _candidate(poly, gray_ratio=0.70, dark_frac=0.25)
    assert edge_normal_gradient_per_mm(diffuse, diffuse_cand, 0.0262) < 192.0
    assert review_candidate(diffuse, diffuse_cand, 26.2, cfg.vision.big_review) != "big_review_edge_gradient"
    grad_on = replace(cfg.vision.big_review, min_edge_gradient_per_mm=192.0)
    assert review_candidate(diffuse, diffuse_cand, 26.2, grad_on) == "big_review_edge_gradient"

    # 3) Config validation for the two new thresholds.
    data = yaml.safe_load(CONFIG.read_text())
    data["vision"]["big_review"]["max_bg_gray_median"] = 300.0
    bad_bg = tmp_path / "bad_bg.yaml"
    bad_bg.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match="vision.big_review.max_bg_gray_median"):
        load_config(bad_bg, require_tools=False)

    data["vision"]["big_review"]["max_bg_gray_median"] = 210.0
    data["vision"]["big_review"]["min_edge_gradient_per_mm"] = -1.0
    bad_grad = tmp_path / "bad_grad.yaml"
    bad_grad.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match="vision.big_review.min_edge_gradient_per_mm"):
        load_config(bad_grad, require_tools=False)
