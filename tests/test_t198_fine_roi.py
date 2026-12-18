"""用合成毛、灰影和内框验证精拍局部检测与复认。"""
from dataclasses import replace
import math
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from flow_fixtures import without_small_hair_classifier
from nest_clear.config import load_config
from nest_clear.vision import foreign
from nest_clear.vision.modes import small
from nest_clear.vision.fine import select_fine_target
from nest_clear.vision.film_window import WindowLocation
from nest_clear.vision.geometry import Calibration, pixel_to_module
from nest_clear.workers import vision

POSE = (0., 0., 0.)
CENTER = (610, 506)
BROWN = (45, 102, 145)


@pytest.fixture
def setup():
    """设置与现场相近的物方尺度，内框位姿用已知矩形代替。"""
    image = np.full((1016, 1224, 3), 215, np.uint8)
    settings = load_config("config/nest_clear.yaml").vision
    settings = replace(settings, ignore_regions_px=(),
                       exposure_gate=replace(settings.exposure_gate, shadow_record=False))
    u, v = CENTER
    cal = Calibration(np.array([[1000., 0., u], [0., 1000., v], [0., 0., 1.]]),
                      np.zeros(5), np.eye(3), np.zeros(3), 26.25)
    inset = np.float32([(23, 30), (1180, 30), (1180, 970), (23, 970)])
    location = WindowLocation(inset, inset, "markers", 8, 0.)
    return image, settings, cal, location


def make_worker(setup, monkeypatch, *, foreign_enabled=True, legacy=True):
    """用真实检测器接线，按测试需要单独关闭颜色法或旧暗线。"""
    image, settings, cal, location = setup
    settings = replace(settings, foreign_detector=replace(settings.foreign_detector, enabled=foreign_enabled))
    detector = vision.HairDetector(replace(settings.hair_detector, um_per_px=26.25))
    worker = vision.VisionWorker(detector, cal, 0., 30, settings)
    monkeypatch.setattr(worker._film_window, "locate", lambda *args, **kwargs: location)
    if not legacy:
        monkeypatch.setattr(detector, "detect", lambda patch: [])
    cycle = SimpleNamespace(current_target=lambda: None, is_attempted=lambda *a, **kw: False)

    def capture(stage="fine"):
        return worker.execute(dict(work_action=stage, pose=POSE, cycle=cycle, image=image))

    return worker, cycle, capture


def target_at(cycle, cal, uv, source="foreign"):
    """将同一物理目标放到精拍复认入口。"""
    target = SimpleNamespace(target=SimpleNamespace(xyz=pixel_to_module(*uv, POSE, cal)),
                             candidate=SimpleNamespace(source=source))
    cycle.current_target = lambda: target


def test_color_roi_agrees_with_full_frame_and_restores_coordinates(setup):
    image, settings, _, _ = setup
    # 背景缓慢变化，ROI 外的毛仍位于计算边距内。
    image[:] = np.linspace(198, 232, image.shape[1], dtype=np.uint8)[None, :, None]
    cv2.line(image, (550, 500), (679, 515), BROWN, 7)
    cv2.line(image, (860, 500), (930, 510), BROWN, 7)
    mask = np.ones(image.shape[:2], np.uint8)
    full = foreign.detect_foreign(image, mask, 26.25, settings.foreign_detector)
    local = foreign.detect_foreign(image, mask, 26.25, settings.foreign_detector, roi=(382, 278, 839, 735))
    assert len(full) == 2
    (obj,) = local
    full_hair = min(full, key=lambda o: o.bbox[0])
    assert obj.pick_uv == full_hair.pick_uv
    assert obj.contour == full_hair.contour
    assert obj.core_mask.bbox == full_hair.core_mask.bbox
    assert obj.core_mask.pixels == full_hair.core_mask.pixels
    assert obj.red_strength == pytest.approx(full_hair.red_strength, abs=.01)


def test_legacy_roi_with_color_off_and_full_frame_when_no_target(setup, monkeypatch):
    image, _, cal, _ = setup
    worker, cycle, capture = make_worker(setup, monkeypatch, foreign_enabled=False)
    cv2.line(image, (515, 506), (705, 506), (15, 15, 15), 15)
    cv2.line(image, (900, 550), (1070, 550), (15, 15, 15), 15)
    spy = Mock(wraps=worker.detector.detect)
    monkeypatch.setattr(worker.detector, "detect", spy)
    full = capture()
    full_shape = spy.call_args.args[0].shape
    target_at(cycle, cal, CENTER, "cv-dark")
    local = capture()
    assert local["fine_roi"] == {"bbox_px": (382, 278, 839, 735), "relaxed": False}
    assert spy.call_args.args[0].shape[1] < full_shape[1]
    assert "foreign" not in full and "foreign" not in local
    assert full["fine_roi"] == {"bbox_px": None, "relaxed": False}
    whole, cropped = full["fine_result"], local["fine_result"]
    assert whole.status == cropped.status == "ok"
    assert whole.pick_uv == cropped.pick_uv
    assert whole.target_xyz == cropped.target_xyz and whole.identity == cropped.identity
    assert whole.candidate.core_mask == cropped.candidate.core_mask
    assert len(local["observations"]) == 1 < len(full["observations"])


def test_thick_long_hair_passes_on_first_round(setup, monkeypatch):
    image, settings, cal, location = setup
    geometric_setup = image, without_small_hair_classifier(settings), cal, location
    _, cycle, capture = make_worker(geometric_setup, monkeypatch, legacy=False)
    cv2.line(image, (534, 506), (686, 506), BROWN, 17)
    coarse = capture("coarse")
    (obj,) = coarse["foreign_detections"]
    assert not obj.is_hair
    (target,) = coarse["observations"]
    assert target.reason is None
    cycle.current_target = lambda: target
    fine = capture()
    assert fine["fine_result"].status == "ok"
    assert obj.core_mask.contains(fine["fine_result"].pick_uv)
    assert fine["fine_result"].pick_uv == target.candidate.pick_uv
    assert not fine["fine_roi"]["relaxed"]


@pytest.mark.parametrize("foreign_enabled", [True, False])
def test_closed_hair_keeps_a_real_pick_with_legacy_detection(setup, monkeypatch, foreign_enabled):
    image, settings, cal, location = setup
    geometric_setup = image, without_small_hair_classifier(settings), cal, location
    _, cycle, capture = make_worker(geometric_setup, monkeypatch, foreign_enabled=foreign_enabled)
    cv2.ellipse(image, CENTER, (99, 19), 0, 0, 360, BROWN, 5)
    (target,) = capture("coarse")["observations"]
    assert target.status == "eligible"
    assert not target.candidate.core_mask.contains(CENTER)
    cycle.current_target = lambda: target
    fine = capture()["fine_result"]
    assert fine.status == "ok"
    for pick in (target.candidate.pick_uv, fine.pick_uv):
        u, v = map(round, pick)
        assert tuple(image[v, u]) == BROWN


def test_nearest_mask_handles_truncated_coarse_hair_and_breaks_ties_by_pick(setup, monkeypatch):
    image, config, cal, _ = setup
    for y, end in ((506, 780), (538, 715)):
        cv2.line(image, (590, y), (end, y), BROWN, 7)
    _, _, capture = make_worker(setup, monkeypatch, legacy=False)
    candidates = [obs.candidate for obs in capture("coarse")["observations"]]
    target_xyz = pixel_to_module(567, 506, POSE, cal)
    result = select_fine_target(image, candidates, POSE, cal, box_half_mm=4,
                                is_attempted=lambda _: False, passes_gate=lambda _: True,
                                cfg=config.hair_detector, near=(target_xyz, 2.))
    assert result.status == "ok"
    assert result.pick_uv[1] == 506
    assert math.dist(result.target_xyz[:2], target_xyz[:2]) > 2
    assert abs(result.target_xyz[0]) <= 4
    farther_pick = result.candidate
    closer_pick = replace(farther_pick, pick_uv=(630, 506))
    tied = select_fine_target(image, [farther_pick, closer_pick], POSE, cal, box_half_mm=4,
                              is_attempted=lambda _: False, passes_gate=lambda _: True,
                              cfg=config.hair_detector, near=(target_xyz, 2.))
    assert tied.candidate is closer_pick


@pytest.mark.parametrize(("color", "source", "legacy", "relaxed", "status"), [
    (BROWN, "foreign", True, False, "ok"),
    ((140, 147, 157), "foreign", False, True, "ok"),
    ((140, 147, 157), "cv-dark", False, True, "ok"),
    ((183, 183, 183), "foreign", True, True, "fine_rejected"),
    ((140, 147, 157), "cv-dark", True, False, "ok"),
])
def test_relax_only_when_first_round_has_no_usable_candidate(setup, monkeypatch, color, source, legacy, relaxed, status):
    image, _, cal, _ = setup
    _, cycle, capture = make_worker(setup, monkeypatch, legacy=legacy)
    target_at(cycle, cal, CENTER, source)
    cv2.line(image, (550, 506), (670, 506), color, 7)
    spy = Mock(wraps=small.detect_foreign)
    monkeypatch.setattr(small, "detect_foreign", spy)
    result = capture()
    assert result["fine_result"].status == status
    assert result["fine_roi"]["relaxed"] is relaxed
    assert [call.kwargs["relaxed"] for call in spy.call_args_list] == ([False, True] if relaxed else [False])
    if not legacy:
        # 首轮看不见这根淡毛，验证放宽真的补回，而非只验证调用次数。
        assert len(result["foreign_detections"]) == 1
        assert result["fine_result"].candidate.core_mask.contains(result["fine_result"].pick_uv)
    elif source == "cv-dark":
        assert result["foreign_detections"] == ()
