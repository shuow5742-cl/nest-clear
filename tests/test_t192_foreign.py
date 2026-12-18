"""粗拍异物的合成场景、生产接线和实拍参考回归。"""

from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path
import pickle
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.config import ForeignDetectorConfig, ForeignPickConfig, _foreign_detector_config, load_config
from nest_clear.flow.leaves import CommitReply
from nest_clear.flow.picking import FinishCapture
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision.film_window import FilmWindow, WindowLocation
from nest_clear.vision.fine import FineResult
from nest_clear.vision.foreign import ForeignObject, detect_foreign
from nest_clear.vision.geometry import Calibration, load_calibration, pixel_to_module
from nest_clear.vision.hair import HairCandidate
from nest_clear.vision.hair_integration import BOX_COLORS, COLORS, FINE_VIEW_COLOR, render, render_fine, select_coarse_boxes
from nest_clear.workers.vision import HairDetector, VisionWorker

FIELD = Path.home() / "nest-clear-field"
RUN = FIELD / "20261210_run2"
REFERENCE = FIELD / "20261210_run3/foreign_ref_v8/reference.pkl"
UM_PER_PX = 26.25
CONFIG_PATH = Path("config/nest_clear.yaml")


@pytest.fixture
def scene():
    image = np.full((240, 320, 3), 215, np.uint8)
    mask = np.ones(image.shape[:2], np.uint8)
    return image, mask


@pytest.fixture
def vision():
    config = load_config(CONFIG_PATH).vision
    return replace(config, exposure_gate=replace(config.exposure_gate, shadow_record=False),
                   pick_region_mm=None, ignore_regions_px=())


def test_gray_fibers_and_bubble_have_no_pigment(scene):
    image, mask = scene
    cv2.polylines(image, [np.array([(40, 110), (52, 98), (84, 93), (108, 107)])],
                  False, (110, 110, 110), 3, cv2.LINE_AA)
    cv2.circle(image, (180, 120), 25, (125, 125, 125), 3, cv2.LINE_AA)
    cfg = ForeignDetectorConfig()
    assert detect_foreign(image, mask, UM_PER_PX, cfg) == ()
    assert detect_foreign(image[:, :, 0], mask, UM_PER_PX, cfg) == ()
    assert detect_foreign(image, np.zeros_like(mask), UM_PER_PX, cfg) == ()


def test_detect_brown_dots_lines_and_blue(scene):
    image, mask = scene
    brown = (62, 120, 166)
    cv2.circle(image, (45, 55), 5, brown, -1)
    cv2.line(image, (105, 75), (115, 75), brown, 2)
    cv2.circle(image, (190, 75), 5, brown[::-1], -1)
    image[150:160, 175:185] = 0
    objects = detect_foreign(image, mask, UM_PER_PX, ForeignDetectorConfig())
    # v6 复核要求框内存在色差，纯灰度黑块在这一阶段被排除。
    expected = {"brown": [(45, 55), (110, 75)], "blue": [(190, 75)]}
    assert len(objects) == 3
    for obj in objects:
        x1, y1, x2, y2 = obj.bbox
        (point,) = [point for point in expected[obj.kind] if x1 <= point[0] < x2 and y1 <= point[1] < y2]
        expected[obj.kind].remove(point)
        assert obj.length_mm >= 0.2 and obj.area_mm2 > 0
        assert obj.strength > 0 and obj.darkness > 0
        assert obj.xyz is None
    assert not any(expected.values())
    with pytest.raises(FrozenInstanceError):
        objects[0].xyz = (0., 0., 0.)


def test_short_component_and_opposing_color_edge(scene):
    image, mask = scene
    brown = (62, 120, 166)
    image[80:84, 55:59] = brown
    image[110:128, 150:153] = brown
    image[110:128, 153:156] = brown[::-1]
    cfg = ForeignDetectorConfig()
    assert detect_foreign(image, mask, UM_PER_PX, cfg) == ()
    # 小棕点改变物方尺度后可报，成对的长色边依然被抑制。
    (obj,) = detect_foreign(image, mask, 40., cfg)
    assert obj.kind == "brown" and obj.bbox[0] < 55 < obj.bbox[2]


@pytest.mark.parametrize("value", [
    None, [], {"enabled": 1}, {"unknown": True}, {"min_length_mm": False},
    {"min_length_mm": 0}, {"brown_strength_clean": 0.21}, {"blue_strength": "0.18"},
    {"min_darkness": float("nan")}, {"max_color_edge_ratio": 1.1},
    {"max_transmission_ratio": -0.1}, {"black_strength": float("inf")},
    {"black_max_clutter": -0.1}, {"black_max_length_mm": 0.2},
])
def test_config_validation(value):
    with pytest.raises(GuardError, match=r"vision\.foreign_detector"):
        _foreign_detector_config(value)


def test_config_default_and_production(tmp_path, calibration_dir, vision):
    assert vision.foreign_detector == ForeignDetectorConfig(enabled=True, pick=ForeignPickConfig(enabled=True))
    data = yaml.safe_load(CONFIG_PATH.read_text())
    del data["vision"]["foreign_detector"]
    data["tool_calibration"]["directory"] = str(calibration_dir)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    assert load_config(path).vision.foreign_detector == ForeignDetectorConfig()


def _hair(x, y, width, height):
    pick = (x + width / 2, y + height / 2)
    bbox = (x, y, x + width, y + height)
    poly = ((x, y), (x + width, y), (x + width, y + height), (x, y + height))
    return HairCandidate(pick, None, poly, bbox, pick, width, width * height,
                         0.4, 0.8, None, "test")


def test_worker_isolates_foreign_from_pick_and_records_failures(scene, vision, monkeypatch, caplog, tmp_path):
    image, _ = scene
    cv2.circle(image, (125, 140), 5, (62, 120, 166), -1)
    # 第二个棕点仍在多边形内，腐蚀后应被排除。
    cv2.circle(image, (23, 144), 4, (62, 120, 166), -1)
    polygon = np.float32([(20, 20), (300, 20), (300, 220), (20, 220)])
    location = WindowLocation(polygon, polygon, "markers", 8, 0.2)
    cal = Calibration(np.diag([1000., 1000., 1.]), np.zeros(5), np.eye(3), np.zeros(3), UM_PER_PX)
    pose = (0., 0., 0.)

    def execute(config, *, matches_foreign=False, expect_out=False):
        detector = HairDetector(config.hair_detector)
        large = _hair(55, 110, 100, 22) if matches_foreign else _hair(25, 65, 100, 22)
        monkeypatch.setattr(detector, "detect", Mock(return_value=[large, _hair(145, 70, 10, 7)]))
        worker = VisionWorker(detector, cal, 0., 30, config)
        monkeypatch.setattr(worker._film_window, "locate", Mock(return_value=location))
        cycle = WorkCycle([pose], lambda xyz, current: current, lambda xyz: (xyz, xyz), config)
        cycle.start()
        result = worker.execute(dict(work_action="coarse", pose=pose, cycle=cycle, image=image))
        events = SimpleNamespace(emit=Mock())
        publisher = Mock(enabled=True)
        bb = {"actual": pose, "capture_id": "capture", "task_id": 1, "request_func": 20,
              "work_cycle": cycle, "work_action": "coarse", "detection": result, "image": image}
        finish = FinishCapture(SimpleNamespace(events=events, publisher=publisher,
                                               config=SimpleNamespace(vision=config, record_directory=tmp_path),
                                               calibration=cal))
        finish._blackboard = SimpleNamespace(read=bb.get, write=lambda key, value, _: bb.__setitem__(key, value))
        finish.perform()
        (row,) = [call.kwargs for call in events.emit.call_args_list if call.args == ("detection",)]
        reply = (bb["reply_func"], bb["reply_coordinates"])
        assert reply[0] == 9
        publisher.publish.assert_called_once()
        assert publisher.publish.call_args.kwargs["final"] is True
        bb.update(committed_func=9, started=time.monotonic())
        commit = CommitReply(events, finish.ctx)
        commit._blackboard = finish._blackboard
        commit.perform()
        publisher.publish.assert_called_once()
        if config.foreign_detector.enabled and "foreign_error" not in result:
            overlay = publisher.publish.call_args.args[1]
            for target in cycle.targets:
                x, y = map(round, target.candidate.bbox[:2])
                assert tuple(overlay[y, x]) == BOX_COLORS["pick"]
            if expect_out:
                (obj,) = result["foreign"]
                x, y = obj.bbox[:2]
                assert not cycle.in_pick_region(obj.xyz)
                assert tuple(overlay[y, x]) == BOX_COLORS["out"]
        return result, reply, row

    vision = replace(vision, foreign_detector=replace(vision.foreign_detector, pick=ForeignPickConfig()))
    disabled = replace(vision, foreign_detector=replace(vision.foreign_detector, enabled=False))
    off, old_reply, old_row = execute(disabled)
    on, reply, row = execute(vision)
    assert "foreign" not in off and "foreign" not in old_row
    assert [asdict(o) for o in on["observations"]] == [asdict(o) for o in off["observations"]]
    assert reply == old_reply and reply[1]["removable_count"] == 0
    (obj,) = on["foreign"]
    x1, y1, x2, y2 = obj.bbox
    assert x1 < 125 < x2 and y1 < 140 < y2
    assert obj.xyz == pixel_to_module((x1 + x2) / 2, (y1 + y2) / 2, pose, cal)
    assert row.pop("foreign") == {
        "count": 1, "by_kind": {"brown": 1}, "elapsed_ms": on["foreign_elapsed_ms"],
        "objects": [{"kind": obj.kind, "bbox_px": obj.bbox, "xyz": obj.xyz, "length_mm": obj.length_mm,
                     "area_mm2": obj.area_mm2, "strength": obj.strength, "pick_px": obj.pick_uv,
                     "core_length_mm": obj.core_length_mm, "core_area_mm2": obj.core_area_mm2,
                     "core_width_mm": obj.core_width_mm, "aspect": obj.aspect, "is_hair": obj.is_hair,
                     "red_strength": obj.red_strength, "thickness_mm": obj.thickness_mm}],
        "eligible_not_foreign": [],
    }
    old_row.pop("elapsed_ms")
    row.pop("elapsed_ms")
    old_row["film_window"].pop("elapsed_ms")
    row["film_window"].pop("elapsed_ms")
    assert row == old_row
    _, _, matched = execute(vision, matches_foreign=True)
    assert matched["foreign"]["eligible_not_foreign"] == []
    execute(replace(vision, pick_region_mm=((0., 3.), (0., 5.))), expect_out=True)

    monkeypatch.setattr("nest_clear.vision.modes.small.detect_foreign", Mock(side_effect=RuntimeError("模拟异物检测故障")))
    failed, reply, row = execute(vision)
    assert reply == old_reply
    assert [asdict(o) for o in failed["observations"]] == [asdict(o) for o in off["observations"]]
    assert failed["foreign"] == ()
    assert row["foreign"] == {"count": 0, "by_kind": {}, "elapsed_ms": failed["foreign_elapsed_ms"],
                              "objects": [], "error": "模拟异物检测故障",
                              "eligible_not_foreign": []}
    assert any(r.levelname == "WARNING" and "模拟异物检测故障" in r.message for r in caplog.records)


def _observation(status, bbox):
    x1, y1, x2, y2 = bbox
    return SimpleNamespace(status=status, reason="short" if status == "rejected" else None,
                           area=1., candidate=_hair(x1, y1, x2 - x1, y2 - y1))


def _foreign(bbox, *, kind="brown", out=False):
    return ForeignObject(kind, bbox, 0.6, 0.2, 0.3, 0.2, (30. if out else 10., 10., 0.))


@pytest.mark.parametrize(("status", "category"), [
    ("eligible", "pick"), ("covered", "covered"), ("hard", "hard"), ("out_of_range", "out"),
    ("failed", "foreign"), ("fine_failed", "foreign"), ("attempted", "foreign"),
    ("rejected", None), ("other_view", None),
])
def test_coarse_box_categories(status, category):
    bbox = (10, 10, 20, 20)
    obs = _observation(status, bbox)
    can_pick = lambda xyz: xyz[0] < 20
    expected = [(bbox, category)] if category else []
    assert select_coarse_boxes([obs], [], can_pick, exposure_gate=True) == expected
    if status in ("covered", "hard"):
        assert select_coarse_boxes([obs], [], can_pick) == []
    if status == "other_view":
        assert select_coarse_boxes([obs], [_foreign(bbox)], can_pick) == []
        assert select_coarse_boxes([obs], [_foreign(bbox, out=True)], can_pick) == [(bbox, "out")]
    if status == "rejected":
        assert select_coarse_boxes([obs], [_foreign(bbox)], can_pick) == [(bbox, "foreign")]


def test_coarse_box_overlap_priorities_keep_every_pick():
    green = (10, 10, 30, 30)
    second_green = (24, 20, 40, 35)
    covered = (60, 10, 80, 30)
    out = (100, 10, 120, 30)
    tried = (140, 10, 160, 30)
    isolated = (180, 10, 200, 30)
    observations = [_observation(status, bbox) for status, bbox in [
        ("failed", green), ("hard", green), ("out_of_range", green), ("eligible", green),
        ("eligible", second_green), ("covered", covered), ("out_of_range", covered),
        ("fine_failed", covered), ("out_of_range", out), ("attempted", out), ("failed", tried),
    ]]
    foreign = [_foreign(green), _foreign(second_green, out=True), _foreign(covered, out=True),
               _foreign((119, 20, 125, 32)), _foreign(tried, out=True),
               _foreign(isolated, kind="black"), _foreign((190, 20, 210, 35), kind="blue")]
    assert select_coarse_boxes(observations, foreign, lambda xyz: xyz[0] < 20, exposure_gate=True) == [
        (green, "pick"), (second_green, "pick"), (covered, "covered"),
        (out, "out"), (tried, "out"), (isolated, "foreign"),
    ]


def test_render_coarse_boxes_and_legacy_pixels(monkeypatch):
    image = np.full((420, 640, 3), 215, np.uint8)
    obs = [_observation(status, (x, 110, x + 25, 135)) for status, x in [
        ("rejected", 50), ("eligible", 115), ("failed", 180), ("other_view", 250),
        ("out_of_range", 320), ("covered", 385), ("hard", 450),
    ]]
    selected = obs[1]
    objects = [_foreign((250, 115, 270, 133)), _foreign((500, 110, 526, 135), out=True),
               _foreign((555, 110, 580, 135), kind="blue")]
    inner = np.float32([(12, 70), (620, 70), (620, 380), (12, 380)])
    inset = np.float32([(25, 85), (607, 85), (607, 367), (25, 367)])
    location = WindowLocation(inner, inset, "markers", 8, 0.2)
    old_overlay = render(image, obs, film_window=location)
    np.testing.assert_array_equal(render(image, obs, film_window=location, coarse_boxes=None,
                                         exposure_gate=True), old_overlay)
    assert tuple(old_overlay[112, 50]) == COLORS["rejected"]

    labels = []
    original = cv2.putText

    def collect(image, label, *args):
        labels.append(label)
        return original(image, label, *args)

    polylines = Mock(wraps=cv2.polylines)
    clip_line = Mock(wraps=cv2.clipLine)
    monkeypatch.setattr(cv2, "putText", collect)
    monkeypatch.setattr(cv2, "polylines", polylines)
    monkeypatch.setattr(cv2, "clipLine", clip_line)
    boxes = select_coarse_boxes(obs, objects, lambda xyz: xyz[0] < 20, exposure_gate=True)
    overlay = render(image, obs, selected, ((65, 140, 95, 160),), (selected,), film_window=location,
                     pick_region=((0, 1), (0, 1)), pose=(0., 0., 0.),
                     calibration=_display_calibration(), coarse_boxes=boxes, exposure_gate=True)
    polylines.assert_called_once()
    assert polylines.call_args.args[3] == (255, 255, 0)
    np.testing.assert_array_equal(polylines.call_args.args[1][0], inset * 16)
    clip_line.assert_not_called()

    for x in (50, 250):
        np.testing.assert_array_equal(overlay[112, x], image[112, x])
    for x, color in [(115, "pick"), (170, "foreign"), (320, "out"), (385, "covered"),
                     (450, "hard"), (500, "out"), (545, "foreign")]:
        assert tuple(overlay[114, x]) == BOX_COLORS[color]
    np.testing.assert_array_equal(overlay[130, 125], image[130, 125])
    np.testing.assert_array_equal(overlay[120, 190], image[120, 190])
    x, y = map(round, selected.candidate.pick_uv)
    assert tuple(overlay[y, x]) == BOX_COLORS["pick"]
    assert labels[0] == "1"
    assert labels[4:] == ["PICK 1  FOREIGN 2  OUT 2", "PICK", "FOREIGN", "OUT", "COVERED", "HARD"]
    labels.clear()
    render(image, obs, coarse_boxes=[])
    assert labels[3:] == ["PICK 0  FOREIGN 0  OUT 0", "PICK", "FOREIGN", "OUT"]


def _display_calibration():
    return Calibration(np.array([[1000., 0., 320.], [0., 1000., 210.], [0., 0., 1.]]),
                       np.zeros(5), np.eye(3), np.zeros(3), 100.)


def test_fine_window_hides_rejected_and_other_view_and_marks_selected_green():
    image = np.full((420, 640, 3), 215, np.uint8)
    cal = _display_calibration()
    pose = (0., 0., 0.)
    rejected = _observation("rejected", (230, 145, 245, 165))
    other = _observation("other_view", (260, 145, 275, 165))
    selected = _observation("other_view", (300, 130, 320, 165))
    result = FineResult("ok", selected.candidate, (309., 150.), (0., 0., 100.))
    inset = np.float32([(100, 90), (600, 90), (600, 350), (100, 350)])
    location = WindowLocation(inset, inset, "markers", 8, 0.2)
    observations = [rejected, other, selected]
    kwargs = dict(coarse_uv=(350, 170), film_window=location)
    output = render_fine(image, observations, result, pose, cal, 10., foreign_display=True, **kwargs)
    assert tuple(output[148, 230]) == (215, 215, 215)
    assert tuple(output[148, 260]) == (215, 215, 215)
    assert tuple(output[140, 300]) == BOX_COLORS["pick"]
    assert tuple(output[150, 309]) == (215, 215, 215)
    assert tuple(output[150, 316]) == (255, 255, 0)
    assert 140 <= output[170, 356, 0] < 215
    assert len(set(output[170, 356])) == 1
    assert tuple(output[210, 220]) == FINE_VIEW_COLOR
    legacy = render_fine(image, observations, result, pose, cal, 10., **kwargs)
    assert tuple(legacy[148, 230]) == COLORS["rejected"]
    without_window = render_fine(image, observations, result, pose, cal, 10., coarse_uv=(350, 170))
    np.testing.assert_array_equal(without_window, render_fine(
        image, observations, result, pose, cal, 10., coarse_uv=(350, 170), foreign_display=True))


def test_real_coarse_reference(vision):
    if not RUN.is_dir() or not REFERENCE.is_file() or not (FIELD / "film_window/camera.yaml").is_file():
        pytest.skip("实拍数据或 v8 参考不存在")
    paths = sorted((RUN / "images").glob("*_coarse_*_raw.png"))
    assert len(paths) == 12
    with REFERENCE.open("rb") as stream:
        reference = pickle.load(stream)
    kinds = {"棕": "brown", "蓝": "blue", "黑": "black"}
    events = [json.loads(line) for line in (RUN / "events.jsonl").read_text().splitlines()]
    poses = {Path(event["raw_path"]).name: tuple(event["actual_xyz"]) for event in events
             if event["event"] == "capture" and event["kind"] == "coarse"}
    cal = load_calibration(FIELD / "film_window/camera.yaml")
    cfg = vision.film_window
    window = FilmWindow(cfg.layout_data, cfg.margin_mm, cfg.min_markers, cfg.max_residual_px)
    for path in paths:
        image = cv2.imread(str(path))
        assert image is not None, path.name
        location = window.locate(image, poses[path.name], cal, None, cfg.tray_shift_mm)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.rint(location.inset).astype(np.int32).reshape(-1, 1, 2)], 1)
        mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
        objects = detect_foreign(image, mask, UM_PER_PX, vision.foreign_detector)
        expected = [(kinds[item["kind"]], tuple(item["b"])) for item in reference[RUN.name, path.name]]
        assert [(obj.kind, obj.bbox) for obj in objects] == expected, path.name
