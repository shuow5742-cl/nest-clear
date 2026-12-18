"""棕毛挑取接线、扎点安全、事件和 v8 实拍回归。"""

from dataclasses import replace
import csv
from itertools import combinations
import math
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from flow_fixtures import without_small_hair_classifier
from nest_clear.config import ForeignPickConfig, _foreign_detector_config, load_config
from nest_clear.flow.picking import calculate_pick_coords, record_detection
from nest_clear.flow.work_cycle import State, WorkCycle
from nest_clear.guard import GuardError
from nest_clear.tooltip.store import load_tools
from nest_clear.vision.fine import fine_camera_xy
from nest_clear.vision.film_window import FilmWindow, WindowLocation
from nest_clear.vision.foreign import ForeignObject, detect_foreign
from nest_clear.vision.geometry import Calibration, load_calibration
from nest_clear.vision.hair import HairCandidate
from nest_clear.vision.hair.steps import CoreMask
from nest_clear.vision.hair_integration import BOX_COLORS, render, render_fine, select_coarse_boxes
from nest_clear.vision.modes.small import SmallHairMode
from nest_clear.workers.vision import HairDetector, VisionWorker

FIELD = Path.home() / "nest-clear-field"
POSE = (0., 0., 0.)
SCALE = 26.25
CENTER = (320, 210)
BROWN = (45, 102, 145)


@pytest.fixture
def scene():
    return np.full((420, 640, 3), 215, np.uint8)


@pytest.fixture
def vision():
    config = load_config("config/nest_clear.yaml").vision
    return replace(config, exposure_gate=replace(config.exposure_gate, shadow_record=False),
                   pick_region_mm=None, ignore_regions_px=())


@pytest.fixture
def setup(vision, scene, monkeypatch):
    def make(*legacy, config=vision, reachable=None):
        detector = HairDetector(replace(config.hair_detector, um_per_px=SCALE))
        monkeypatch.setattr(detector, "detect", Mock(return_value=list(legacy)))
        u, v = CENTER
        cal = Calibration(np.array([[1000., 0., u], [0., 1000., v], [0., 0., 1.]]),
                          np.zeros(5), np.eye(3), np.zeros(3), SCALE)
        worker = VisionWorker(detector, cal, 0., 30, config)
        h, w = scene.shape[:2]
        inset = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
        location = WindowLocation(inset, inset, "markers", 8, 0.)
        monkeypatch.setattr(worker._film_window, "locate", Mock(return_value=location))
        cycle = WorkCycle([POSE], lambda xyz, current: current, lambda xyz: (xyz, xyz), config,
                          reachable=reachable)
        cycle.start()

        def capture(stage, **options):
            return worker.execute(dict(work_action=stage, pose=POSE, cycle=cycle, image=scene, **options))

        return capture, cycle, location, cal

    return make


@pytest.fixture
def span_setup(setup, vision):
    """Test the span and mask rules with the classifier gate disabled."""
    def make(*legacy, config=vision):
        return setup(*legacy, config=without_small_hair_classifier(config))

    return make


def _legacy(x, y, width, height):
    bbox = (x, y, x + width, y + height)
    polygon = ((x, y), (x + width - 1, y), (x + width - 1, y + height - 1), (x, y + height - 1))
    center = (x + width / 2, y + height / 2)
    return HairCandidate(center, None, polygon, bbox, center, width, width * height, 0.4, 0.8, None, "legacy")


def _paint_hair(image, *, thickness=5):
    cv2.line(image, (250, 210), (390, 210), BROWN, thickness)


def _event(cycle, result, stage, coarse_target=None):
    events = Mock()
    ctx = SimpleNamespace(events=events, config=SimpleNamespace(vision=cycle._params))
    record_detection(ctx, SimpleNamespace(read={"actual": POSE}.get),
                     cycle, result, stage, 0, coarse_target)
    (row,) = [call.kwargs for call in events.emit.call_args_list if call.args == ("detection",)]
    return row


@pytest.mark.parametrize("shape", ["straight", "c", "ring"])
def test_brown_hair_is_picked_in_coarse_and_fine(scene, setup, span_setup, vision, shape):
    span_min = vision.small_hair_settings.objects.pick_min_span_mm
    if shape == "straight":
        _paint_hair(scene)
    elif shape == "c":
        cv2.ellipse(scene, CENTER, (65, 47), 0, 40, 320, BROWN, 5)
    else:
        cv2.ellipse(scene, CENTER, (99, 19), 0, 0, 360, BROWN, 5)
    # 直线合成图测试从色候选到扎点的几何链，弯毛和环毛仍走当前分类器。
    capture, cycle, location, cal = (span_setup if shape == "straight" else setup)()
    coarse = capture("coarse")
    (obs,) = coarse["observations"]
    (obj,) = coarse["foreign_detections"]
    assert obj.is_hair and obs.status == "eligible"
    assert coarse["foreign"] == ()
    assert obs.candidate.source == "small-object" and obs.rank_value >= span_min
    assert obs.candidate.gray_ratio is obs.candidate.dark_frac is None
    assert obs.area == pytest.approx(np.count_nonzero(obs.candidate.core_mask.array()) * (SCALE / 1000)**2)
    assert cycle.on_coarse(POSE, coarse["observations"]).removable_count == 1
    row = _event(cycle, coarse, "coarse")
    assert row["candidates"][0]["source"] == "small-object"
    assert row["candidates"][0]["span_mm"] == obs.rank_value
    logged = row["foreign"]["objects"][0]
    assert logged["is_hair"] and logged["pick_px"] == obj.pick_uv
    for key in ("core_length_mm", "core_area_mm2", "core_width_mm", "aspect", "red_strength", "thickness_mm"):
        assert logged[key] == getattr(obj, key)

    if shape == "ring":
        assert not obj.core_mask.contains(CENTER)
        assert not obs.candidate.core_mask.contains(CENTER)
    fine = capture("fine")
    chosen = fine["fine_result"]
    assert chosen.status == "ok" and chosen.candidate.source == "small-object"
    for pick in (obj.pick_uv, obs.candidate.pick_uv, chosen.pick_uv):
        assert obj.core_mask.contains(pick)
        x, y = map(round, pick)
        assert tuple(scene[y, x]) == BROWN
    target = cycle.current_target()
    assert cycle.on_fine(POSE, chosen).func_code == 3
    row = _event(cycle, fine, "fine", target)
    assert row["foreign"] == {"count": 1, "elapsed_ms": fine["foreign_elapsed_ms"]}
    assert row["selected_source"] == "small-object" and row["offset_mm"] <= 2
    overlay = render_fine(scene, fine["observations"], chosen, POSE, cal, 4.,
                          film_window=location, foreign_display=True)
    x, y = map(round, chosen.candidate.bbox[:2])
    assert tuple(overlay[y, x]) == BOX_COLORS["pick"]


def test_tiny_debris_is_yellow_and_pale_yellow_is_absent(scene, span_setup, vision):
    span_min = vision.small_hair_settings.objects.pick_min_span_mm
    cv2.circle(scene, (180, 160), 17, BROWN, -1)
    cv2.rectangle(scene, (280, 150), (329, 168), BROWN, -1)
    cv2.circle(scene, (450, 160), 26, (160, 207, 219), -1)
    capture, cycle, _, _ = span_setup()
    result = capture("coarse")
    assert len(result["observations"]) == len(result["foreign_detections"]) == 2
    assert all(obs.status == "rejected" and obs.reason == "tiny" and obs.rank_value < span_min
               for obs in result["observations"])
    assert all(obj.kind == "brown" for obj in result["foreign_detections"])
    assert cycle.on_coarse(POSE, result["observations"]).removable_count == 0
    boxes = select_coarse_boxes(result["observations"], result["foreign"], cycle.in_pick_region)
    assert boxes == [(obs.candidate.bbox, "foreign") for obs in result["observations"]]
    overlay = render(scene, [], coarse_boxes=boxes)
    for (x, y, _, _), _ in boxes:
        assert tuple(overlay[y - 10, x - 10]) == BOX_COLORS["foreign"]
    np.testing.assert_array_equal(overlay[125:195, 410:490], scene[125:195, 410:490])


def test_bubble_color_edges_are_rejected(scene, vision):
    cv2.circle(scene, (160, 210), 34, (175, 205, 230), 2)
    cv2.circle(scene, (160, 210), 31, (230, 205, 175), 2)
    cv2.line(scene, (260, 210), (380, 210), (45, 102, 145), 3)
    (obj,) = detect_foreign(scene, np.ones(scene.shape[:2], np.uint8), SCALE, vision.foreign_detector)
    assert obj.is_hair and obj.bbox[0] > 250


@pytest.mark.parametrize(("left", "width", "count"), [(258, 124, 1), (295, 50, 1), (140, 96, 2)])
def test_mask_dedup_merges_overlaps_but_preserves_separate_hairs(scene, span_setup, left, width, count):
    _paint_hair(scene)
    if count == 2:
        cv2.line(scene, (left + 2, 210), (left + width - 3, 210), (40, 40, 40), 4)
    capture, _, _, _ = span_setup(_legacy(left, 209, width, 3))
    for stage in ("coarse", "fine"):
        found = capture(stage)["observations"]
        assert len(found) == count and all(obs.status == "eligible" for obs in found)
        assert all(obs.candidate.source == "small-object" for obs in found)
        assert [obs.candidate.bbox[0] < 240 for obs in found] == ([False, True] if count == 2 else [False])
        assert found[0].candidate.bbox[2] >= 390


def test_legacy_dark_hair_and_overlapping_brown_block_merge_by_mask(scene, span_setup, monkeypatch):
    cv2.rectangle(scene, (110, 188), (230, 231), (55, 55, 55), -1)
    cv2.ellipse(scene, (365, 210), (50, 17), 0, 0, 360, BROWN, -1)
    mask = np.zeros((35, 101), np.uint8)
    cv2.ellipse(mask, (50, 17), (48, 16), 0, 0, 360, 255, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = tuple(map(tuple, (contours[0].reshape(-1, 2) + [315, 193]).tolist()))
    debris = ForeignObject("brown", (315, 193, 416, 228), 2.6, 1.5, .4, .4, contour=contour,
                           aspect=2., core_mask=CoreMask((315, 193, 416, 228), mask.tobytes()))
    monkeypatch.setattr("nest_clear.vision.modes.small.detect_foreign", Mock(return_value=(debris,)))
    capture, cycle, _, _ = span_setup(_legacy(111, 189, 118, 42), _legacy(319, 199, 92, 22))
    result = capture("coarse")
    dark, brown = result["observations"]
    assert dark.candidate.bbox[2] < brown.candidate.bbox[0]
    assert all(obs.status == "eligible" and obs.reason is None for obs in (dark, brown))
    assert debris.core_mask.contains(brown.candidate.pick_uv)
    assert cycle.on_coarse(POSE, result["observations"]).removable_count == 2
    boxes = select_coarse_boxes(result["observations"], result["foreign"], cycle.in_pick_region)
    assert boxes == [(obs.candidate.bbox, "pick") for obs in (dark, brown)]


def test_pick_switch_and_detector_failure_preserve_legacy(scene, setup, vision, monkeypatch, caplog):
    _paint_hair(scene)
    cv2.rectangle(scene, (100, 155), (229, 225), BROWN, -1)
    legacy = _legacy(106, 174, 113, 33)
    off = replace(vision.foreign_detector, pick=ForeignPickConfig())
    no_foreign = replace(vision, foreign_detector=replace(off, enabled=False))

    def outcomes(capture, cycle):
        coarse = capture("coarse")
        reply = cycle.on_coarse(POSE, coarse["observations"])
        fine = capture("fine")
        return coarse["observations"], reply, fine["observations"], fine["fine_result"]

    capture, cycle, _, _ = setup(legacy, config=no_foreign)
    expected = outcomes(capture, cycle)
    disabled, cycle, _, _ = setup(legacy, config=replace(vision, foreign_detector=off))
    assert outcomes(disabled, cycle) == expected
    assert len(disabled("coarse")["foreign"]) == 2
    assert "foreign" not in disabled("fine")

    monkeypatch.setattr("nest_clear.vision.modes.small.detect_foreign", Mock(side_effect=RuntimeError("测试故障")))
    broken, cycle, _, _ = setup(legacy)
    assert outcomes(broken, cycle) == expected
    assert broken("coarse")["foreign_error"] == "测试故障"
    assert any(record.levelname == "WARNING" and "测试故障" in record.message for record in caplog.records)


def test_fine_box_inside_hole_and_attempted_target(scene, setup, vision, monkeypatch):
    cv2.ellipse(scene, CENTER, (99, 19), 0, 0, 360, BROWN, 5)
    narrow, _, _, _ = setup(config=replace(vision, small_hair=replace(vision.small_hair, fine_box_half_mm=0.1)))
    assert narrow("fine")["fine_result"].status == "fine_empty"
    capture, cycle, _, _ = setup()
    attempted = Mock(return_value=True)
    monkeypatch.setattr(cycle, "is_attempted", attempted)
    fine = capture("fine")
    assert fine["fine_result"].status == "fine_rejected"
    (obs,) = fine["observations"]
    attempted.assert_called_once_with(obs.identity)


def test_fine_reidentification_picks_nearest_even_if_only_fine_span_passes(scene, span_setup):
    _paint_hair(scene)
    capture, cycle, _, _ = span_setup()
    coarse = capture("coarse")
    cycle.on_coarse(POSE, coarse["observations"])
    target = cycle.current_target()
    cycle.begin_fine("current")
    assert not cycle.is_attempted(target.identity)
    scene[:] = 215
    cv2.line(scene, (301, 210), (339, 210), (65, 130, 185), 5)
    cv2.line(scene, (245, 252), (410, 252), (50, 75, 100), 9)
    small_coarse, large_coarse = sorted(capture("coarse")["observations"], key=lambda o: o.candidate.pick_uv[1])
    assert small_coarse.reason == "tiny" and large_coarse.status == "eligible"
    fine = capture("fine")
    close, large = sorted(fine["observations"], key=lambda o: o.candidate.pick_uv[1])
    assert close.status == large.status == "eligible" and large.area > close.area
    chosen = fine["fine_result"]
    assert chosen.status == "ok" and chosen.candidate is close.candidate

    scene[:] = 215
    cv2.line(scene, (250, 300), (390, 300), BROWN, 5)
    rejected = capture("fine")["fine_result"]
    assert rejected.status == "fine_rejected" and "2 mm" in rejected.reason

    assert cycle.on_fine(POSE, chosen).func_code == 3
    for identity in (target.identity, chosen.identity):
        assert cycle.is_attempted(identity)
        assert not cycle.is_attempted((identity[0], identity[1] + 1.5, identity[2]))
    assert cycle.on_picked().func_code == 60
    assert cycle.on_next().func_code == 1
    scene[:] = 215
    _paint_hair(scene)
    again = capture("coarse")
    assert cycle.on_coarse(POSE, again["observations"]).removable_count == 0
    assert again["observations"][0].status in ("attempted", "failed")


def test_fine_recomputes_pick_on_remaining_core_after_film_crop(scene, span_setup, monkeypatch):
    _paint_hair(scene)
    capture, cycle, _, _ = span_setup()
    coarse = capture("coarse")
    (obs,) = coarse["observations"]
    assert cycle.on_coarse(POSE, coarse["observations"]).removable_count == 1
    edge = 345
    assert obs.candidate.pick_uv[0] < edge
    choose = SmallHairMode._choose_fine

    def cropped(mode, frame, observations, near, **options):
        film_mask = frame.crop.mask.copy()
        film_mask[:, :edge] = 0
        return choose(mode, replace(frame, crop=replace(frame.crop, mask=film_mask)), observations, near, **options)

    monkeypatch.setattr(SmallHairMode, "_choose_fine", cropped)
    result = capture("fine")
    chosen = result["fine_result"]
    assert chosen.status == "ok" and chosen.candidate.pick_uv[0] < edge
    u, v = map(round, chosen.pick_uv)
    assert u >= edge and chosen.candidate.core_mask.contains(chosen.pick_uv)
    assert tuple(scene[v, u]) == BROWN


def test_thick_brown_hair_passes_by_span_without_legacy_size_fallback(scene, span_setup, vision):
    span_min = vision.small_hair_settings.objects.pick_min_span_mm
    _paint_hair(scene, thickness=17)
    capture, cycle, _, _ = span_setup()
    coarse = capture("coarse")
    (obj,) = coarse["foreign_detections"]
    assert not obj.is_hair and obj.thickness_mm > 0.40
    (obs,) = coarse["observations"]
    assert obs.rank_value >= span_min and obs.status == "eligible"
    assert cycle.on_coarse(POSE, coarse["observations"]).removable_count == 1
    result = capture("fine")
    fine = result["fine_result"]
    assert fine.status == "ok" and obj.core_mask.contains(fine.pick_uv)
    assert not result["fine_roi"]["relaxed"]


def test_nearby_objects_stay_separate_and_span_ranks_after_cross_view_ownership(scene, span_setup):
    _paint_hair(scene)
    cv2.line(scene, (257, 234), (389, 234), BROWN, 8)
    cv2.rectangle(scene, (130, 296), (232, 319), (40, 40, 40), -1)
    capture, cycle, _, _ = span_setup(_legacy(130, 296, 103, 24))
    result = capture("coarse", scan_path=[POSE, (-1., 0., 0.)], scan=POSE)
    first, second, legacy = result["observations"]
    assert (first.status, second.status, legacy.status) == ("eligible", "eligible", "other_view")
    assert first.rank_value > second.rank_value and first.area < second.area
    assert first.candidate.pick_uv[1] == 210 and second.candidate.pick_uv[1] == 234
    assert cycle.on_coarse(POSE, result["observations"]).removable_count == 2
    assert cycle.targets == (first, second)


def test_coarse_foreign_uses_reachability(scene, setup):
    _paint_hair(scene)
    capture, cycle, _, _ = setup(reachable=lambda xyz: False)
    coarse = capture("coarse")
    assert cycle.on_coarse(POSE, coarse["observations"]).removable_count == 0
    (obs,) = coarse["observations"]
    assert obs.status == "out_of_range"


@pytest.mark.parametrize(("key", "value"), [
    ("min_length_mm", 20), ("min_area_mm2", 20), ("max_thickness_mm", 0.1),
])
def test_old_color_size_gates_do_not_override_span(scene, span_setup, vision, key, value):
    span_min = vision.small_hair_settings.objects.pick_min_span_mm
    _paint_hair(scene)
    cv2.line(scene, (460, 210), (492, 210), BROWN, 5)
    cv2.rectangle(scene, (110, 150), (209, 170), (40, 40, 40), -1)
    pick = replace(vision.foreign_detector.pick, **{key: value})
    config = replace(vision, foreign_detector=replace(vision.foreign_detector, pick=pick))
    capture, _, _, _ = span_setup(_legacy(110, 150, 100, 21), config=config)
    brown, legacy, short = capture("coarse")["observations"]
    assert brown.candidate.pick_uv[1] == 210 and brown.candidate.pick_uv[0] < 400
    assert legacy.candidate.pick_uv[1] == 160
    assert all(o.reason is None and o.status == "eligible" and o.rank_value >= span_min for o in (brown, legacy))
    assert short.candidate.pick_uv[0] > 450 and short.reason == "tiny" and short.rank_value < span_min


@pytest.mark.parametrize("pick", [
    None, False, [], {"enabled": 1}, {"unknown": 1}, {2: True},
    {"min_length_mm": False}, {"min_area_mm2": 0}, {"min_width_mm": -1},
    {"fine_radius_mm": float("inf")}, {"min_length_mm": "2"},
])
def test_invalid_pick_configuration(pick):
    with pytest.raises(GuardError, match=r"vision\.foreign_detector\.pick"):
        _foreign_detector_config({"pick": pick})


def test_configurable_pale_and_hair_thresholds():
    cfg = _foreign_detector_config({"pale_max_d90": 0.19, "pick": {"min_aspect": 9, "fine_min_red": 0.13}})
    assert cfg.pale_max_d90 == 0.19
    assert cfg.pick == ForeignPickConfig(min_aspect=9, fine_min_red=0.13)
    with pytest.raises(GuardError, match=r"vision\.foreign_detector"):
        _foreign_detector_config({"hair_min_aspect": 6})


def test_panels_cover_yellow_boxes(scene):
    boxes = [((20, 20, 30, 75), "foreign"), ((620, 380, 630, 405), "foreign")]
    overlay = render(scene, [], coarse_boxes=boxes)
    background = render(scene, [], coarse_boxes=[])
    np.testing.assert_array_equal(overlay[:30, :45], background[:30, :45])
    np.testing.assert_array_equal(overlay[385:, 610:], background[385:, 610:])
    assert tuple(overlay[70, 10]) == BOX_COLORS["foreign"]


def test_run2_and_run3_match_v8(vision):
    reference_path = FIELD / "20261210_run3/foreign_ref_v8/reference.pkl"
    calibration_path = FIELD / "film_window/camera.yaml"
    if not reference_path.is_file() or not calibration_path.is_file():
        pytest.skip("v8 参考或实拍标定不存在")
    with reference_path.open("rb") as stream:
        reference = pickle.load(stream)
    assert len(reference) == 18
    cfg = vision.film_window
    window = FilmWindow(cfg.layout_data, cfg.margin_mm, cfg.min_markers, cfg.max_residual_px)
    cal = load_calibration(calibration_path)
    kinds = {"棕": "brown", "蓝": "blue", "黑": "black"}
    for run in ("20261210_run2", "20261210_run3"):
        folder = FIELD / run
        cases = [(name, objects) for (key, name), objects in reference.items() if key == run]
        if not (folder / "events.jsonl").is_file() or not all((folder / "images" / name).is_file() for name, _ in cases):
            pytest.skip(f"{run} 实拍数据不完整")
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        poses = {Path(event["raw_path"]).name: tuple(event["actual_xyz"]) for event in events
                 if event["event"] == "capture" and event["kind"] == "coarse"}
        for name, expected in cases:
            image = cv2.imread(str(folder / "images" / name))
            location = window.locate(image, poses[name], cal, None, cfg.tray_shift_mm)
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.rint(location.inset).astype(np.int32)], 1)
            mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
            found = detect_foreign(image, mask, SCALE, vision.foreign_detector)
            assert len(found) == len(expected), name
            for obj, item in zip(found, expected):
                assert (obj.kind, obj.bbox, obj.is_hair) == (kinds[item["kind"]], tuple(item["b"]), item["slim"]), name
                core = item["c7"]
                if core is None:
                    assert obj.pick_uv is None and obj.contour == ()
                    assert obj.core_length_mm == obj.core_area_mm2 == obj.core_width_mm == 0.
                else:
                    assert obj.pick_uv == core["pick"], (name, obj.bbox)
                    assert obj.core_mask.contains(obj.pick_uv)
                    np.testing.assert_array_equal(obj.contour, core["poly"])
                    assert obj.core_mask.bbox[:2] == tuple(core["o"])
                    np.testing.assert_array_equal(obj.core_mask.array() > 0, core["mask"] > 0)
                    assert (obj.core_length_mm, obj.core_area_mm2, obj.core_width_mm,
                            obj.thickness_mm, obj.red_strength, obj.aspect) == pytest.approx(
                        (core["cl"], core["ca"], core["cw"], core["thk"], core["red"], core["asp"]), abs=1e-3)


def _capture_rows(run: Path) -> list[dict]:
    return [event for line in (run / "events.jsonl").read_text().splitlines()
            if (event := json.loads(line))["event"] == "capture"]


def _simulation_crop(image, pick_uv, principal):
    """用整数平移把目标移到主点，保留实拍尺寸及背景归一所需邻域。"""
    left, top = (round(uv) - center for uv, center in zip(pick_uv, principal))
    matrix = np.float32([(1, 0, -left), (0, 1, -top)])
    translated = cv2.warpAffine(image, matrix, image.shape[1::-1], flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_REPLICATE)
    return translated, (left, top)


def _simulation_frame(image, outcome, index, view, principal):
    """为每次精拍保留中央小图与实际选点。"""
    left, top = (value - 120 for value in principal)
    tile = image[top:top + 240, left:left + 240].copy()
    if outcome.candidate is not None:
        polygon = np.asarray(outcome.candidate.polygon, np.int32) - [left, top]
        cv2.polylines(tile, [polygon.astype(np.int32)], True, (0, 220, 0), 1)
    if outcome.pick_uv is not None:
        u, v = map(round, outcome.pick_uv)
        cv2.drawMarker(tile, (u - left, v - top), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)
    cv2.rectangle(tile, (0, 0), (239, 23), (32, 32, 32), -1)
    cv2.putText(tile, f"{index:02d}  V{view}  {outcome.status}", (7, 17),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def _simulate_removal(image, candidate, offset):
    """抹除确认下发的轮廓以模拟复拍，其他视野仍使用各自的现场原图。"""
    if candidate.core_mask is not None:
        x1, y1, x2, y2 = candidate.core_mask.bbox
        core = candidate.core_mask.array()
    else:
        polygon = np.asarray(candidate.polygon, dtype=np.int32)
        x1, y1, width, height = cv2.boundingRect(polygon)
        x2, y2 = x1 + width, y1 + height
        core = np.zeros((height, width), np.uint8)
        cv2.fillPoly(core, [polygon - [x1, y1]], 255)
    left, top = offset
    h, w = image.shape[:2]
    u1, v1, u2, v2 = x1 + left, y1 + top, x2 + left, y2 + top
    x, y, right, bottom = max(0, u1 - 8), max(0, v1 - 8), min(w, u2 + 8), min(h, v2 + 8)
    mask = np.zeros((bottom - y, right - x), np.uint8)
    a, b, c, d = max(x, u1), max(y, v1), min(right, u2), min(bottom, v2)
    mask[b - y:d - y, a - x:c - x] = core[b - v1:d - v1, a - u1:c - u1]
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    image[y:bottom, x:right] = cv2.inpaint(image[y:bottom, x:right], mask, 4, cv2.INPAINT_TELEA)


def _write_simulation(rows, tiles, output):
    columns = ["attempt", "view", "image", "target_id", "coarse_source", "coarse_xyz",
               "fine_status", "fine_reason", "fine_source", "fine_xyz", "fine_pick_px",
               "fine_distance_mm", "tool1_xyz", "tool2_xyz", "coarse_detection_ms",
               "coarse_foreign_ms", "fine_detection_ms", "fine_foreign_ms", "sample_ids", "sample_coarse_distances_mm"]
    with (output / "t193_sim.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    cols = 5
    tiles += [np.full_like(tiles[0], 32) for _ in range(-len(tiles) % cols)]
    sheet = np.vstack([np.hstack(tiles[n:n + cols]) for n in range(0, len(tiles), cols)])
    assert cv2.imwrite(str(output / "t193_sim.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _match_user_samples(rows, radius):
    """把选样坐标与最近的模拟粗拍尝试对应，保留距离和精拍结论。"""
    folder = FIELD / "20261210_pick_label"
    if not all((folder / name).is_file() for name in ("labels.json", "objects.json")):
        return
    labels = json.loads((folder / "labels.json").read_text())["pick"]
    objects = {obj["id"]: obj for obj in json.loads((folder / "objects.json").read_text())["objects"]}
    for label in labels:
        xyz = objects[label]["xyz"]
        row = min(rows, key=lambda item: math.dist(xyz[:2], item["coarse_xyz"][:2]))
        distance = math.dist(xyz[:2], row["coarse_xyz"][:2])
        if distance <= radius:
            row.setdefault("sample_ids", []).append(label)
            row.setdefault("sample_coarse_distances_mm", []).append(round(distance, 3))
        print(f"sample {label}: attempt {row['attempt']} at {distance:.3f} mm, "
              f"{row['fine_status'] if distance <= radius else 'unmatched'}")


def test_run3_full_tray_simulation(vision, monkeypatch, tmp_path):
    run = FIELD / "20261210_run3"
    cal_path = FIELD / "film_window/camera.yaml"
    if not cal_path.is_file() or not (run / "events.jsonl").is_file():
        pytest.skip("run3 实拍或标定不存在")
    captures = _capture_rows(run)
    coarse_frames = [event for event in captures if event["kind"] == "coarse"]
    if len(coarse_frames) != 6 or not all((run / "images" / Path(row["raw_path"]).name).is_file()
                                           for row in coarse_frames):
        pytest.skip("run3 六张粗拍原图不全")
    site = load_config("config/nest_clear.yaml")
    tools = load_tools(Path(site.tool_calibration.directory) / "tools.yaml")["tools"]
    offsets = tuple(tuple(tools[name]["offset_xyz"]) for name in ("tool1", "tool2"))
    cal = load_calibration(cal_path)
    views = [tuple(event["actual_xyz"]) for event in coarse_frames]
    scan_path = [tuple(event["target_xyz"]) for event in coarse_frames]
    tray = coarse_frames[0]["tray_id"]
    cycle = WorkCycle(views, lambda xyz, pose: fine_camera_xy(xyz, pose, cal),
                      lambda xyz: calculate_pick_coords(xyz, offsets, site.pick_depth_z, site.travel),
                      vision, tray=tray,
                      reachable=lambda xyz: all(all(low <= value + delta <= high
                          for value, delta, (low, high) in zip((*xyz[:2], site.pick_depth_z), offset, site.travel))
                          for offset in offsets))
    coarse_worker = VisionWorker(HairDetector(vision.hair_detector, cal, views[0][2]),
                                 cal, vision.dedup_radius_mm, vision.max_targets, vision)
    fine_worker = VisionWorker(HairDetector(vision.hair_detector, cal, views[0][2]),
                               cal, vision.dedup_radius_mm, vision.max_targets, vision)
    # 平移粗拍像素无法模拟镜头畸变随相机位移的变化。模拟帧沿用真实粗拍解出的盘位姿。
    monkeypatch.setattr(fine_worker._film_window, "_detect", lambda image, *, gray=None: {})
    principal = tuple(map(round, cal.K[:2, 2]))
    active_view = -1
    rows, tiles, coarse_times = [], [], []
    initial_counts, coarse_reasons = {}, []
    reply = cycle.start()
    for _ in range(120):
        if reply.func_code in (9, 10):
            break
        view = cycle.view_index
        pose = views[view]
        if cycle.state is State.WAIT_COARSE:
            if view != active_view:
                active_view = view
                name = Path(coarse_frames[view]["raw_path"]).name
                image = cv2.imread(str(run / "images" / name))
                location = coarse_worker._film_window.fit_frame(image, pose, cal)
                assert location.film_pose is not None, location.reason
            cycle.film_plan = None
            coarse = coarse_worker.execute(dict(work_action="coarse", pose=pose, cycle=cycle, image=image,
                                                scan_path=scan_path, scan=scan_path[view]))
            initial = cycle.coarse_shots == 0
            reply = cycle.on_coarse(pose, coarse["observations"], f"{name}-{cycle.coarse_shots}")
            coarse_times.append((coarse["elapsed_ms"], coarse["foreign_elapsed_ms"]))
            coarse_reasons.append(reply.event.get("reason"))
            if initial:
                initial_counts[view + 1] = (reply.removable_count, len(cycle.targets), cycle.allowed_attempts)
            print(f"V{view + 1} coarse {reply.removable_count} {reply.event.get('reason')} "
                  f"N0={reply.event.get('n0')} cap={reply.event.get('allowed_attempts')} "
                  f"targets={len(cycle.targets)} initial={initial}")
            continue
        assert cycle.state is State.WAIT_FINE
        target = cycle.current_target()
        fine_pose = reply.scan_xyz
        fine_image, offset = _simulation_crop(image, target.candidate.pick_uv, principal)
        film = location.film_pose
        cycle.film_plan = SimpleNamespace(pose=film, calibration_token=fine_worker._film_calibration_token,
                                          pick_window=film.corners_xyz(coarse_worker._film_window.inner))
        cycle.begin_fine(f"sim-fine-{len(rows) + 1}")
        detection = fine_worker.execute(dict(work_action="fine", pose=fine_pose, cycle=cycle, image=fine_image))
        outcome = detection["fine_result"]
        if outcome.status == "ok" and not cycle.can_reach(outcome.target_xyz):
            outcome = replace(outcome, status="fine_out_of_range")
        reply = cycle.on_fine(fine_pose, outcome)
        index = len(rows) + 1
        distance = math.dist(target.target.xyz[:2], outcome.target_xyz[:2]) if outcome.target_xyz else None
        rows.append(dict(attempt=index, view=view + 1, image=name, target_id=target.target_id,
                         coarse_source=target.candidate.source, coarse_xyz=target.target.xyz,
                         fine_status=outcome.status, fine_reason=outcome.reason,
                         fine_source=outcome.candidate.source if outcome.candidate else None,
                         fine_xyz=outcome.target_xyz, fine_pick_px=outcome.pick_uv, fine_distance_mm=distance,
                         tool1_xyz=reply.tool1_xyz, tool2_xyz=reply.tool2_xyz,
                         coarse_detection_ms=coarse["elapsed_ms"], coarse_foreign_ms=coarse["foreign_elapsed_ms"],
                         fine_detection_ms=detection["elapsed_ms"], fine_foreign_ms=detection["foreign_elapsed_ms"]))
        tiles.append(_simulation_frame(fine_image, outcome, index, view + 1, principal))
        print(f"V{view + 1} attempt {index}: {outcome.status} {target.candidate.source} "
              f"-> {rows[-1]['fine_source']} {target.target.xyz[:2]} {distance}")
        if reply.func_code == 3:
            candidate = outcome.candidate
            if candidate.core_mask is not None:
                assert candidate.core_mask.contains(outcome.pick_uv)
            else:
                assert cv2.pointPolygonTest(np.asarray(candidate.polygon, np.int32), outcome.pick_uv, False) >= 0
            assert detection["film_window_outline"].contains(outcome.pick_uv)
            raw_u, raw_v = (point + shift for point, shift in zip(outcome.pick_uv, offset))
            assert 0 <= raw_u < image.shape[1] and 0 <= raw_v < image.shape[0]
            _simulate_removal(image, candidate, offset)
            cycle.mark_reply(index, index, {"tool1": reply.tool1_xyz, "tool2": reply.tool2_xyz})
            assert cycle.on_picked().func_code == 60
            cycle.mark_done(index, index)
            reply = cycle.on_next()
    assert rows, "整盘仿真没有生成精拍尝试"
    _match_user_samples(rows, vision.foreign_detector.pick.skip_radius_mm)
    _write_simulation(rows, tiles, tmp_path)
    sent = [row for row in rows if row["tool1_xyz"] is not None]
    print("coarse timings", coarse_times)
    print("fine timings", [(row["fine_detection_ms"], row["fine_foreign_ms"]) for row in rows])
    assert (reply.func_code, cycle.state) == (9, State.DONE)
    assert len(rows) == len(sent) == 8
    assert initial_counts == {1: (1, 1, 2), 2: (1, 1, 2), 3: (1, 1, 2),
                              4: (1, 1, 2), 5: (3, 3, 4), 6: (1, 1, 2)}
    assert "coarse_limit" not in coarse_reasons and "cap" not in coarse_reasons
    assert [sum(row["view"] == view for row in sent) for view in initial_counts] == [1, 1, 1, 1, 3, 1]
    assert len({row["target_id"] for row in sent}) == len(sent)
    for a, b in combinations(sent, 2):
        assert math.dist(a["fine_xyz"][:2], b["fine_xyz"][:2]) >= 1, (a["attempt"], b["attempt"])
