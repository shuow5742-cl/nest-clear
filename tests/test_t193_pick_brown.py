"""棕毛挑取接线、扎点安全、事件和 v6 实拍回归。"""

from dataclasses import replace
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from nest_clear.config import ForeignPickConfig, _foreign_detector_config, load_config
from nest_clear.flow.picking import record_detection
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision.film_window import FilmWindow, WindowLocation
from nest_clear.vision.foreign import detect_foreign
from nest_clear.vision.geometry import Calibration, load_calibration
from nest_clear.vision.hair import HairCandidate
from nest_clear.vision.hair_integration import BOX_COLORS, render, render_fine, select_coarse_boxes
from nest_clear.workers.vision import HairDetector, VisionWorker

FIELD = Path.home() / "nest-clear-field"
POSE = (0., 0., 0.)
SCALE = 26.25
CENTER = (320, 210)
BROWN = (65, 130, 185)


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

        def capture(stage):
            return worker.execute(dict(work_action=stage, pose=POSE, cycle=cycle, image=scene))

        return capture, cycle, location, cal

    return make


def _legacy(x, y, width, height):
    bbox = (x, y, x + width, y + height)
    polygon = ((x, y), (x + width - 1, y), (x + width - 1, y + height - 1), (x, y + height - 1))
    center = (x + width / 2, y + height / 2)
    return HairCandidate(center, None, polygon, bbox, center, width, width * height, 0.4, 0.8, None, "legacy")


def _paint_hair(image):
    cv2.line(image, (250, 210), (390, 210), BROWN, 17)


def _event(cycle, result, stage):
    events = Mock()
    ctx = SimpleNamespace(events=events, config=SimpleNamespace(vision=cycle._params))
    record_detection(ctx, SimpleNamespace(read={"actual": POSE}.get),
                     cycle, result, stage, 0)
    (row,) = [call.kwargs for call in events.emit.call_args_list if call.args == ("detection",)]
    return row


@pytest.mark.parametrize("shape", ["straight", "c", "ring"])
def test_brown_hair_is_picked_in_coarse_and_fine(scene, setup, shape):
    if shape == "straight":
        _paint_hair(scene)
    elif shape == "c":
        cv2.ellipse(scene, CENTER, (65, 47), 0, 40, 320, BROWN, 13)
    else:
        cv2.ellipse(scene, CENTER, (99, 19), 0, 0, 360, BROWN, 9)
    capture, cycle, location, cal = setup()
    coarse = capture("coarse")
    (obs,) = coarse["observations"]
    (obj,) = coarse["foreign"]
    assert obj.is_hair and obs.status == "eligible"
    assert obs.candidate.source == "foreign"
    assert obs.candidate.polygon == obj.contour
    assert obs.candidate.gray_ratio is obs.candidate.dark_frac is None
    assert (obs.length, obs.area, obs.area / obs.length) == pytest.approx(
        (obj.core_length_mm, obj.core_area_mm2, obj.core_width_mm))
    assert cycle.on_coarse(POSE, coarse["observations"]).removable_count == 1
    row = _event(cycle, coarse, "coarse")
    assert row["candidates"][0]["source"] == "foreign"
    logged = row["foreign"]["objects"][0]
    assert logged["is_hair"] and logged["pick_px"] == obj.pick_uv
    for key in ("core_length_mm", "core_area_mm2", "core_width_mm", "aspect"):
        assert logged[key] == getattr(obj, key)

    if shape == "ring":
        assert not obj.core_mask.contains(CENTER)
    fine = capture("fine")
    chosen = fine["fine_result"]
    assert chosen.status == "ok" and chosen.candidate.source == "foreign"
    for pick in (obj.pick_uv, chosen.pick_uv):
        assert obj.core_mask.contains(pick)
        x, y = map(round, pick)
        assert tuple(scene[y, x]) == BROWN
    assert cycle.on_fine(POSE, chosen).func_code == 3
    row = _event(cycle, fine, "fine")
    assert row["foreign"] == {"count": 1, "elapsed_ms": fine["foreign_elapsed_ms"]}
    overlay = render_fine(scene, fine["observations"], chosen, POSE, cal, 4.,
                          film_window=location, foreign_display=True)
    x, y = map(round, chosen.candidate.bbox[:2])
    assert tuple(overlay[y, x]) == BOX_COLORS["pick"]


def test_debris_is_yellow_and_pale_yellow_is_absent(scene, setup):
    cv2.circle(scene, (180, 160), 30, BROWN, -1)
    cv2.rectangle(scene, (280, 138), (365, 182), BROWN, -1)
    cv2.circle(scene, (450, 160), 26, (160, 207, 219), -1)
    capture, cycle, _, _ = setup()
    result = capture("coarse")
    assert result["observations"] == []
    round_piece, wide_piece = result["foreign"]
    assert all(obj.kind == "brown" and not obj.is_hair and obj.core_area_mm2 > 1.2
               for obj in (round_piece, wide_piece))
    assert cycle.on_coarse(POSE, result["observations"]).removable_count == 0
    boxes = select_coarse_boxes(result["observations"], result["foreign"], cycle.in_pick_region)
    assert boxes == [(obj.bbox, "foreign") for obj in result["foreign"]]
    overlay = render(scene, [], coarse_boxes=boxes)
    for (x, y, _, _), _ in boxes:
        assert tuple(overlay[y - 10, x - 10]) == BOX_COLORS["foreign"]
    np.testing.assert_array_equal(overlay[125:195, 410:490], scene[125:195, 410:490])


def test_bubble_color_edges_are_rejected(scene, vision):
    cv2.circle(scene, (160, 210), 34, (175, 205, 230), 2)
    cv2.circle(scene, (160, 210), 31, (230, 205, 175), 2)
    cv2.line(scene, (260, 210), (380, 210), (67, 119, 150), 3)
    (obj,) = detect_foreign(scene, np.ones(scene.shape[:2], np.uint8), SCALE, vision.foreign_detector)
    assert obj.is_hair and obj.bbox[0] > 250


@pytest.mark.parametrize(("left", "width", "source"), [
    (258, 124, "legacy"), (295, 50, "foreign"), (175, 105, "legacy"),
])
def test_dedup_prefers_legacy_only_when_it_passes(scene, setup, left, width, source):
    _paint_hair(scene)
    capture, _, _, _ = setup(_legacy(left, 198, width, 24))
    for stage in ("coarse", "fine"):
        (obs,) = capture(stage)["observations"]
        assert obs.reason is None and obs.candidate.source == source


def test_legacy_dark_hair_and_overlapping_brown_block(scene, setup):
    cv2.rectangle(scene, (110, 188), (230, 231), (55, 55, 55), -1)
    cv2.ellipse(scene, (365, 210), (50, 17), 0, 0, 360, BROWN, -1)
    capture, cycle, _, _ = setup(_legacy(111, 189, 118, 42), _legacy(319, 199, 92, 22))
    result = capture("coarse")
    dark, debris = result["observations"]
    assert dark.status == "eligible" and dark.reason is None
    assert debris.status == "rejected" and debris.reason == "not_hair"
    assert cycle.on_coarse(POSE, result["observations"]).removable_count == 1
    assert _event(cycle, result, "coarse")["candidates"][1]["reject_reason"] == "不是毛"
    boxes = select_coarse_boxes(result["observations"], result["foreign"], cycle.in_pick_region)
    assert (debris.candidate.bbox, "foreign") in boxes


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

    monkeypatch.setattr("nest_clear.workers.vision.detect_foreign", Mock(side_effect=RuntimeError("测试故障")))
    broken, cycle, _, _ = setup(legacy)
    assert outcomes(broken, cycle) == expected
    assert broken("coarse")["foreign_error"] == "测试故障"
    assert any(record.levelname == "WARNING" and "测试故障" in record.message for record in caplog.records)


def test_fine_box_inside_hole_and_attempted_target(scene, setup, vision, monkeypatch):
    cv2.ellipse(scene, CENTER, (99, 19), 0, 0, 360, BROWN, 9)
    narrow, _, _, _ = setup(config=replace(vision, fine_box_half_mm=0.1))
    assert narrow("fine")["fine_result"].status == "fine_empty"
    capture, cycle, _, _ = setup()
    attempted = Mock(return_value=True)
    monkeypatch.setattr(cycle, "is_attempted", attempted)
    fine = capture("fine")
    assert fine["fine_result"].status == "fine_rejected"
    (obs,) = fine["observations"]
    attempted.assert_called_once_with(obs.identity)


def test_coarse_foreign_uses_reachability(scene, setup):
    _paint_hair(scene)
    capture, cycle, _, _ = setup(reachable=lambda xyz: False)
    coarse = capture("coarse")
    assert cycle.on_coarse(POSE, coarse["observations"]).removable_count == 0
    (obs,) = coarse["observations"]
    assert obs.status == "out_of_range"


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("min_length_mm", 20, "short"), ("min_area_mm2", 20, "small"), ("min_width_mm", 4, "thin"),
])
def test_foreign_size_gates_are_independent(scene, setup, vision, key, value, reason):
    _paint_hair(scene)
    pick = replace(vision.foreign_detector.pick, **{key: value})
    config = replace(vision, foreign_detector=replace(vision.foreign_detector, pick=pick))
    capture, _, _, _ = setup(_legacy(110, 150, 100, 21), config=config)
    old, new = capture("coarse")["observations"]
    assert old.reason is None and old.status == "eligible"
    assert new.reason == reason and new.status == "rejected"


@pytest.mark.parametrize("pick", [
    None, False, [], {"enabled": 1}, {"unknown": 1}, {2: True},
    {"min_length_mm": False}, {"min_area_mm2": 0}, {"min_width_mm": -1},
    {"min_width_mm": float("inf")}, {"min_length_mm": "2"},
])
def test_invalid_pick_configuration(pick):
    with pytest.raises(GuardError, match=r"vision\.foreign_detector\.pick"):
        _foreign_detector_config({"pick": pick})


def test_configurable_pale_and_hair_thresholds():
    cfg = _foreign_detector_config({"pale_max_d90": 0.19, "hair_min_aspect": 6, "pick": {"min_width_mm": 0.1}})
    assert cfg.pale_max_d90 == 0.19 and cfg.hair_min_aspect == 6
    assert cfg.pick == ForeignPickConfig(min_width_mm=0.1)


def test_panels_cover_yellow_boxes(scene):
    boxes = [((20, 20, 30, 75), "foreign"), ((620, 380, 630, 405), "foreign")]
    overlay = render(scene, [], coarse_boxes=boxes)
    background = render(scene, [], coarse_boxes=[])
    np.testing.assert_array_equal(overlay[:30, :45], background[:30, :45])
    np.testing.assert_array_equal(overlay[385:, 610:], background[385:, 610:])
    assert tuple(overlay[70, 10]) == BOX_COLORS["foreign"]


def test_run2_and_run3_match_v6(vision):
    reference_path = FIELD / "20261210_run3/foreign_ref_v6/reference.pkl"
    calibration_path = FIELD / "film_window/camera.yaml"
    if not reference_path.is_file() or not calibration_path.is_file():
        pytest.skip("v6 参考或实拍标定不存在")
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
                assert (obj.kind, obj.bbox, obj.is_hair) == (kinds[item["kind"]], tuple(item["b"]), item["hair"]), name
                assert obj.aspect == pytest.approx(item["asp"], abs=1e-3)
                core = item["core"]
                if core is None:
                    assert obj.pick_uv is None and obj.contour == ()
                    assert obj.core_length_mm == obj.core_area_mm2 == obj.core_width_mm == 0.
                else:
                    assert obj.pick_uv == core["pick"], (name, obj.bbox)
                    assert obj.core_mask.contains(obj.pick_uv)
                    np.testing.assert_array_equal(obj.contour, core["poly"])
                    assert (obj.core_length_mm, obj.core_area_mm2, obj.core_width_mm) == pytest.approx(
                        (core["cl"], core["ca"], core["cw"]), abs=1e-3)
