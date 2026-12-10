"""粗拍异物的合成场景、生产接线和实拍参考回归。"""

from collections import defaultdict
from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.config import ForeignDetectorConfig, _foreign_detector_config, load_config
from nest_clear.flow.picking import record_detection
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision.film_window import FilmWindow, WindowLocation
from nest_clear.vision.foreign import ForeignObject, detect_foreign
from nest_clear.vision.geometry import Calibration, load_calibration, pixel_to_module
from nest_clear.vision.hair import HairCandidate
from nest_clear.vision.hair_integration import render
from nest_clear.workers.vision import HairDetector, VisionWorker

FIELD = Path.home() / "nest-clear-field"
RUN = FIELD / "20261210_run2"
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


def test_detect_brown_dots_lines_blue_and_black(scene):
    image, mask = scene
    brown = (62, 120, 166)
    cv2.circle(image, (45, 55), 5, brown, -1)
    cv2.line(image, (105, 75), (115, 75), brown, 2)
    cv2.circle(image, (190, 75), 5, brown[::-1], -1)
    image[150:160, 175:185] = 0
    objects = detect_foreign(image, mask, UM_PER_PX, ForeignDetectorConfig())
    expected = {"brown": [(45, 55), (110, 75)], "blue": [(190, 75)], "black": [(180, 155)]}
    assert len(objects) == 4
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
    assert vision.foreign_detector == replace(ForeignDetectorConfig(), enabled=True)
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


def test_worker_isolates_foreign_from_pick_and_records_failures(scene, vision, monkeypatch, caplog):
    image, _ = scene
    cv2.circle(image, (125, 140), 5, (62, 120, 166), -1)
    # 第二个棕点仍在多边形内，腐蚀后应被排除。
    cv2.circle(image, (23, 144), 4, (62, 120, 166), -1)
    polygon = np.float32([(20, 20), (300, 20), (300, 220), (20, 220)])
    location = WindowLocation(polygon, polygon, "markers", 8, 0.2)
    cal = Calibration(np.diag([1000., 1000., 1.]), np.zeros(5), np.eye(3), np.zeros(3), UM_PER_PX)
    pose = (0., 0., 0.)

    def execute(config):
        detector = HairDetector(config.hair_detector)
        monkeypatch.setattr(detector, "detect", Mock(return_value=[_hair(25, 25, 100, 22), _hair(145, 70, 10, 7)]))
        worker = VisionWorker(detector, cal, 0., 30, config)
        monkeypatch.setattr(worker._film_window, "locate", Mock(return_value=location))
        cycle = WorkCycle([pose], lambda xyz, current: current, lambda xyz: (xyz, xyz), config)
        cycle.start()
        result = worker.execute(dict(work_action="coarse", pose=pose, cycle=cycle, image=image))
        reply = cycle.on_coarse(pose, result["observations"], "capture")
        events = Mock()
        bb = {"actual": pose, "capture_id": "capture", "task_id": 1, "request_func": 20}
        record_detection(SimpleNamespace(events=events), SimpleNamespace(read=bb.get), cycle, result, "coarse", 0)
        events.emit.assert_called_once()
        assert events.emit.call_args.args == ("detection",)
        row = events.emit.call_args.kwargs
        return result, reply, row

    disabled = replace(vision, foreign_detector=replace(vision.foreign_detector, enabled=False))
    off, old_reply, old_row = execute(disabled)
    on, reply, row = execute(vision)
    assert "foreign" not in off and "foreign" not in old_row
    assert [asdict(o) for o in on["observations"]] == [asdict(o) for o in off["observations"]]
    assert reply == old_reply and reply.removable_count == 1
    (obj,) = on["foreign"]
    x1, y1, x2, y2 = obj.bbox
    assert x1 < 125 < x2 and y1 < 140 < y2
    assert obj.xyz == pixel_to_module((x1 + x2) / 2, (y1 + y2) / 2, pose, cal)
    assert row.pop("foreign") == {
        "count": 1, "by_kind": {"brown": 1}, "elapsed_ms": on["foreign_elapsed_ms"],
        "objects": [{"kind": obj.kind, "bbox_px": obj.bbox, "xyz": obj.xyz, "length_mm": obj.length_mm,
                     "area_mm2": obj.area_mm2, "strength": obj.strength}],
    }
    old_row.pop("elapsed_ms")
    row.pop("elapsed_ms")
    old_row["film_window"].pop("elapsed_ms")
    row["film_window"].pop("elapsed_ms")
    assert row == old_row

    monkeypatch.setattr("nest_clear.workers.vision.detect_foreign", Mock(side_effect=RuntimeError("模拟异物检测故障")))
    failed, reply, row = execute(vision)
    assert reply == old_reply
    assert [asdict(o) for o in failed["observations"]] == [asdict(o) for o in off["observations"]]
    assert failed["foreign"] == ()
    assert row["foreign"] == {"count": 0, "by_kind": {}, "elapsed_ms": failed["foreign_elapsed_ms"],
                              "objects": [], "error": "模拟异物检测故障"}
    assert any(r.levelname == "WARNING" and "模拟异物检测故障" in r.message for r in caplog.records)


def test_render_foreign_and_legacy_pixels(scene, monkeypatch):
    image, _ = scene
    rejected = SimpleNamespace(status="rejected", reason="short", area=0.1, candidate=_hair(45, 100, 28, 12))
    eligible = SimpleNamespace(status="eligible", reason=None, area=2., candidate=_hair(125, 100, 20, 18))
    failed = SimpleNamespace(status="failed", reason=None, area=2., candidate=_hair(55, 170, 20, 18))
    observations = [rejected, eligible, failed]
    old = render(image, observations)
    np.testing.assert_array_equal(render(image, observations, foreign=None), old)
    assert tuple(old[101, 45]) == (0, 255, 255)

    labels = []
    original = cv2.putText

    def collect(image, label, *args):
        labels.append(label)
        return original(image, label, *args)

    monkeypatch.setattr(cv2, "putText", collect)
    objects = (ForeignObject("brown", (135, 110, 155, 128), 0.62, 0.2, 0.3, 0.2),
               ForeignObject("blue", (190, 100, 210, 118), 0.60, 0.2, 0.3, 0.2),
               ForeignObject("black", (245, 100, 265, 118), 0.60, 0.2, 1., 1.))
    overlay = render(image, observations, foreign=objects)
    assert tuple(overlay[101, 45]) == (215, 215, 215)
    assert tuple(overlay[101, 125]) == (0, 255, 0)  # 绿候选压在棕框之上
    assert tuple(overlay[188, 65]) == (0, 0, 255)
    assert tuple(overlay[135, 165]) == (0, 140, 255)
    assert tuple(overlay[114, 180]) == (255, 120, 0)
    assert tuple(overlay[114, 235]) == (200, 0, 200)
    assert "FOREIGN 3" in labels and "FOREIGN" in labels and "GATE" not in labels
    assert not any(label.startswith("skip") for label in labels)
    empty = render(image, observations, foreign=())
    assert tuple(empty[101, 45]) == (215, 215, 215)
    assert "FOREIGN 0" in labels


def test_real_coarse_reference(vision):
    if not RUN.is_dir():
        pytest.skip("T192 实拍数据目录不存在")
    paths = sorted((RUN / "images").glob("*_coarse_*_raw.png"))
    assert len(paths) == 12
    with (RUN / "foreign_ref/reference.pkl").open("rb") as stream:
        reference = pickle.load(stream)
    kinds = {"棕": "brown", "蓝": "blue", "黑": "black"}
    expected = defaultdict(list)
    for item in reference:
        if item["why"] is None:
            expected[item["f"]].append((kinds[item["kind"]], tuple(item["b"])))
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
        assert [(obj.kind, obj.bbox) for obj in objects] == expected[path.name], path.name
