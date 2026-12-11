"""小毛横向吸光门的合成真毛、边缘、膜和气泡。"""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from nest_clear.config import SmallObjectsConfig, _small_objects_config
from nest_clear.guard import GuardError
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair import HairDetectConfig
from nest_clear.vision.hair_integration import BOX_COLORS, gate_reason_text, select_coarse_boxes
from nest_clear.vision.small_objects import _edge_features, _trim, observe

CFG = SmallObjectsConfig()
SCALE = .0262


def surface(kind):
    pixels = np.full((140, 180), 220, np.uint8)
    mask = np.zeros_like(pixels)
    if kind == "bubble":
        cv2.circle(pixels, (90, 70), 32, 168, -1)
        cv2.circle(pixels, (90, 70), 32, 135, 3)
        cv2.circle(mask, (90, 70), 32, 255, 3)
    elif kind == "film":
        rows = np.arange(140)
        gradient = np.rint(167 + 45 * np.tanh((rows - 70) / 18)).astype(np.uint8)
        pixels[:] = gradient[:, None]
        mask[59:82, 40:141] = 255
        pixels[59:82, 40:141] -= 15
    else:
        if kind == "step":
            pixels[70:] = 133
        mask[68:74, 35:145] = 255
        pixels[mask != 0] = {"black": 18, "step": 95}.get(kind, 130)
    return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR), _trim((0, 0, 180, 140), mask)


@pytest.mark.parametrize("kind,rejected", [("symmetric", False), ("step", True), ("film", True),
                                            ("bubble", True), ("black", False)])
def test_bilateral_absorbance(kind, rejected):
    image, mask = surface(kind)
    features = _edge_features(image, mask, SCALE, CFG)
    assert features is not None
    assert abs(features.gray) < .001
    assert features.rejects(CFG) == rejected


def test_insufficient_skeleton_does_not_veto():
    image = np.full((110, 110, 3), 200, np.uint8)
    dots = np.zeros((110, 110), np.uint8)
    dots[50, 50] = 255
    mask = _trim((0, 0, 110, 110), dots)
    assert _edge_features(image, mask, SCALE, CFG) is None


def test_edge_gate_only_outside_fine_radius():
    image, mask = surface("step")
    calibration = Calibration(np.array([[1000., 0., 90.], [0., 1000., 70.], [0., 0., 1.]]),
                              np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    cfg = replace(CFG, ridge_min_response=10.)
    args = (image, [(mask, False)], None, SCALE, cfg, HairDetectConfig(), (0., 0., 0.), calibration)
    (coarse,) = observe(*args)
    (fine_near,) = observe(*args, near=((0., 0., 26.2), 2.))
    (fine_far,) = observe(*args, near=((0., 4., 26.2), 2.))
    assert coarse.reason == "edge" and coarse.status == "rejected"
    assert fine_near.status == "eligible"
    assert fine_far.reason == "edge"


def test_shallow_legacy_candidate_in_fine_circle_records_pale_reason():
    image, mask = surface("symmetric")
    x, y, right, bottom = mask.box
    image[y:bottom, x:right] = 182
    calibration = Calibration(np.array([[1000., 0., 90.], [0., 1000., 70.], [0., 0., 1.]]),
                              np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    args = (image, [(mask, False)], None, SCALE, CFG, HairDetectConfig(), (0., 0., 0.), calibration)
    assert not observe(*args)
    (fine,) = observe(*args, near=((0., 0., 26.2), 2.))
    assert fine.reason == "pale"


@pytest.mark.parametrize("values", [{"edge_side_offsets_mm": [.1, .09]}, {"edge_max_asym": 1.1},
                                    {"edge_min_samples": False}, {"edge_min_neighbors": 1},
                                    {"clump_max_fill": 1.1}, {"clump_min_side_ok": 1.1},
                                    {"clump_max_tort": 0.8}])
def test_edge_config_validation(values):
    with pytest.raises(GuardError, match="vision.small_hair.objects"):
        _small_objects_config(values)


def _clump_scene():
    """构造可通过边缘门但呈迂回团块状的掩膜：下半部贴着浅暗区使 side_ok 低于阈值。"""
    image = np.full((240, 240, 3), 220, np.uint8)
    mask = np.zeros((240, 240), np.uint8)
    pts = np.array([(65, 60), (150, 60), (150, 74), (65, 74), (65, 88), (150, 88), (150, 102), (65, 102)], np.int32)
    image[88:115, 60:155] = 128
    cv2.polylines(image, [pts], False, (125, 125, 125), 5)
    cv2.polylines(mask, [pts], False, 255, 5)
    return image, _trim((0, 0, 240, 240), mask)


def test_clump_rejected_in_coarse_stays_in_observations_and_fine_unaffected():
    image, mask = _clump_scene()
    calibration = Calibration(np.array([[1000., 0., 120.], [0., 1000., 120.], [0., 0., 1.]]),
                              np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    cfg = replace(CFG, ridge_min_response=10.)
    args = (image, [(mask, False)], None, SCALE, cfg, HairDetectConfig(), (0., 0., 0.), calibration)
    (coarse,) = observe(*args)
    assert coarse.status == "rejected" and coarse.reason == "clump"
    assert gate_reason_text(coarse.reason, coarse.candidate.source) == "缩成一团"
    assert select_coarse_boxes([coarse], (), lambda _: True) == [(coarse.candidate.bbox, "foreign")]
    assert BOX_COLORS["foreign"] == (0, 255, 255)
    # 精拍复认圈内不做团块拒绝
    (fine_near,) = observe(*args, near=((0., 0., 26.2), 2.))
    assert fine_near.status == "eligible" and fine_near.reason is None


def test_stretched_long_hair_not_rejected_as_clump():
    image = np.full((140, 220, 3), 220, np.uint8)
    mask = np.zeros((140, 220), np.uint8)
    cv2.line(image, (30, 70), (170, 70), (45, 45, 45), 4)
    cv2.line(mask, (30, 70), (170, 70), 255, 4)
    calibration = Calibration(np.array([[1000., 0., 110.], [0., 1000., 70.], [0., 0., 1.]]),
                              np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    (obs,) = observe(image, [(_trim((0, 0, 220, 140), mask), False)], None, SCALE, CFG,
                     HairDetectConfig(), (0., 0., 0.), calibration)
    assert obs.status == "eligible" and obs.reason is None
