"""大毛基准、两套参数隔离、盘级事件与精拍标记。"""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from flow_fixtures import without_small_hair_classifier
from nest_clear import hair_mode
from nest_clear.config import load_config
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.main import ProductionAssembly
from nest_clear.vision.film_window import WindowLocation
from nest_clear.vision.geometry import Calibration, pixel_to_module
from nest_clear.vision.hair_integration import render_fine
from nest_clear.workers.vision import VisionWorker
from test_t141_next_tray_without_init import _Harness

CONFIG = Path("config/nest_clear.yaml")
POSE = (0., 0., 0.)


@pytest.fixture
def scene():
    image = np.full((480, 640, 3), 215, np.uint8)
    cv2.line(image, (244, 238), (384, 242), (15, 15, 15), 19)
    cv2.line(image, (567, 190), (600, 325), (15, 15, 15), 19)
    cv2.line(image, (350, 350), (460, 360), (45, 102, 145), 7)
    cal = Calibration(np.array([[1000., 0., 320.], [0., 1000., 240.], [0., 0., 1.]]),
                      np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    return image, cal


@pytest.fixture
def config():
    config = load_config(CONFIG)
    return replace(config, vision=replace(config.vision, exposure_gate=replace(config.vision.exposure_gate,
                                                                               shadow_record=False)))


def capture(config, scene, mode):
    image, cal = scene
    detector = ProductionAssembly().detector(config, cal, [POSE])
    worker = VisionWorker(detector, cal, 0., 30, config.vision)
    inset = np.float32([(10, 10), (629, 10), (629, 469), (10, 469)])
    worker._film_window.locate = lambda *args, **kwargs: WindowLocation(inset, inset, "markers", 8, 0.)
    cycle = WorkCycle([POSE], lambda xyz, pose: pose, lambda xyz: (xyz, xyz), config.vision, hair_mode=mode)
    target = SimpleNamespace(target=SimpleNamespace(xyz=pixel_to_module(320, 240, POSE, cal)),
                             candidate=SimpleNamespace(source="cv-dark"))
    cycle.current_target = lambda: target
    return tuple(worker.execute(dict(image=image, pose=POSE, work_action=stage, cycle=cycle))
                 for stage in ("coarse", "fine"))


def signature(results):
    keys = ("observations", "foreign", "fine_roi", "fine_result", "um_per_px")
    return tuple({key: frame[key] for key in keys if key in frame} for frame in results)


def test_big_hair_golden(config, scene):
    legacy = replace(config, vision=replace(config.vision, big_review=replace(config.vision.big_review, enabled=False)))
    coarse, fine = capture(legacy, scene, "big")
    expected = [
        ((235., 228., 394., 253.), "cv-dark", (314., 240.), (-.1572, 0., 26.2), "eligible", None),
        ((558., 181., 610., 335.), "cv-dark", (584., 258.), (6.9168, .4716, 26.2), "eligible", None),
        ((346., 346., 465., 365.), "cv-line", (405., 355.), (2.2270000000000003, 3.013, 26.2), "rejected", "small"),
    ]
    for frame in (coarse, fine):
        assert [(obs.candidate.bbox, obs.candidate.source, obs.candidate.pick_uv, obs.target.xyz,
                 obs.status, obs.reason) for obs in frame["observations"]] == expected
    assert [(obj.kind, obj.bbox) for obj in coarse["foreign"]] == [("brown", (345, 345, 466, 366))]
    assert "fine_roi" not in fine and "foreign" not in fine
    selected = fine["fine_result"]
    assert selected.candidate is fine["observations"][0].candidate
    assert (selected.status, selected.reason, selected.box_candidate_count) == ("ok", None, 2)
    assert selected.pick_uv == (291., 239.)
    assert selected.target_xyz == (-.7598, -.0262, 26.2)


def test_big_fine_roi_null_preserves_full_detection(config, scene):
    image, _ = scene
    # The selected contour extends past the ROI while a separate hair stays outside it.
    cv2.line(image, (90, 234), (250, 238), (15, 15, 15), 19)
    legacy = replace(config, vision=replace(config.vision, big_review=replace(config.vision.big_review, enabled=False)))
    full = replace(legacy, vision=replace(legacy.vision, big_fine_roi_mm=None))
    off = replace(legacy, vision=replace(legacy.vision, big_fine_roi_mm=0))
    local = replace(legacy, vision=replace(legacy.vision, big_fine_roi_mm=4))
    full_results = capture(full, scene, "big")
    coarse, fine = full_results
    assert signature(capture(off, scene, "big")) == signature(full_results)
    assert "fine_roi" not in fine
    assert fine["observations"] == coarse["observations"]
    local_results = capture(local, scene, "big")
    local_fine = local_results[1]
    assert signature(local_results)[0] == signature(full_results)[0]
    assert local_fine["fine_result"] == fine["fine_result"]
    assert len(local_fine["observations"]) < len(fine["observations"])
    assert fine["fine_result"].candidate.bbox[0] < local_fine["fine_roi"]["bbox_px"][0]


def test_mode_parameters_are_independent(config, scene):
    vision = without_small_hair_classifier(config.vision)
    config = replace(config, vision=vision)
    small = vision.small_hair
    big_before = signature(capture(config, scene, "big"))
    small_before = signature(capture(config, scene, "small"))
    assert any(
        o.candidate.source == "small-object" and o.rank_value >= small.objects.pick_min_span_mm and o.status == "eligible"
        for o in small_before[0]["observations"]
    )

    small_changes = replace(vision,
                            small_hair=replace(small, hair_detector=replace(small.hair_detector, min_area_mm2=50),
                                               fine_box_half_mm=.1),
                            foreign_detector=replace(vision.foreign_detector, enabled=False))
    small_config = replace(config, vision=small_changes)
    assert signature(capture(small_config, scene, "big")) == big_before
    assert signature(capture(small_config, scene, "small")) != small_before

    big_detector = replace(vision.big_hair_detector, min_area_mm2=50)
    big_changes = replace(vision, big_review=replace(vision.big_review, hair_detector=big_detector),
                          hair_detector=big_detector,
                          fine_box_half_mm=.1, big_foreign_detector=replace(vision.big_foreign_detector, enabled=False))
    big_config = replace(config, vision=big_changes)
    assert signature(capture(big_config, scene, "small")) == small_before
    assert signature(capture(big_config, scene, "big")) != big_before


def test_tray_latches_mode_and_records_events(tmp_path):
    harness = _Harness(tmp_path, lambda payload: {"observations": []})

    def complete(reply):
        while reply["func"] == 1:
            reply = harness.send(20, pose=reply["coordinates"]["scan_xyz"])
        assert reply["func"] == 9

    try:
        assert hair_mode.start_tray(tmp_path) == "small"
        assert not (tmp_path / "state/big_hair.json").exists()
        reply = harness.send(1)
        first = harness.bb.read("work_cycle")
        assert first.hair_mode == "small"
        assert hair_mode.tray_active(tmp_path, os.getpid())
        hair_mode.write_mode(tmp_path, True)
        assert first.hair_mode == "small"
        complete(reply)
        reply = harness.send(1)
        second = harness.bb.read("work_cycle")
        assert second.hair_mode == "big"
        hair_mode.write_mode(tmp_path, False)
        assert second.hair_mode == "big"
        complete(reply)
        events = harness.read_events()
        assert [row["mode"] for row in events if row["event"] == "hair_mode_tray"] == ["small", "big"]
        for started, expected in zip((row for row in events if row["event"] == "tray_start"), ("small", "big"),
                                     strict=True):
            tray_events = [row for row in events if row["tray_id"] == started["tray_id"]]
            modes = [row for row in tray_events if row["event"] == "hair_mode_tray"]
            detections = [row for row in tray_events if row["event"] == "detection"]
            assert started["seq_event"] < modes[0]["seq_event"] < detections[0]["seq_event"]
            assert {row["hair_mode"] for row in detections} == {expected}
        assert json.loads((tmp_path / "state/big_hair.json").read_text()) == {"enabled": False}
    finally:
        harness.close()


def test_hair_mode_does_not_change_film_vision(config, scene, monkeypatch):
    image, cal = scene
    detector = ProductionAssembly().detector(config, cal, [POSE])
    worker = VisionWorker(detector, cal, 0., 30, config.vision)
    film = SimpleNamespace(ring_uv=(320., 240.), marker=[(315, 235), (325, 235)], label="T02")
    monkeypatch.setattr("nest_clear.tooloffset.detection.detect", lambda *args, **kwargs: [film])
    results = []
    for mode in ("small", "big"):
        cycle = WorkCycle([POSE], lambda xyz, pose: pose, lambda xyz: (xyz, xyz), config.vision,
                          film_mode=True, hair_mode=mode)
        cycle.film_calibration = cal
        cycle.film_non_pickable = set()
        cycle.current_target = lambda: SimpleNamespace(film_label="T02", identity=(0., 0., 26.2))
        result = worker.execute(dict(image=image, pose=POSE, work_action="fine", cycle=cycle))
        assert result["fine_result"].status == "ok"
        results.append(result)
    assert signature(results)[0] == signature(results)[1]


@pytest.mark.parametrize(("section", "update", "error"), [
    ("small_hair", {"parallel_detect": "true"}, r"vision\.small_hair\.parallel_detect"),
    ("small_hair", {"parallel_detect": 1}, r"vision\.small_hair\.parallel_detect"),
    ("small_hair", {"fine_box_half_mm": False}, r"vision\.small_hair\.fine_box_half_mm"),
    ("small_hair", {"hair_detector": {"min_area_mm2": "bad"}}, r"vision\.small_hair\.hair_detector\.min_area_mm2"),
    ("big_foreign_detector", {"pick": {"enabled": True}}, r"(?s)pick.*vision\.big_foreign_detector"),
    ("foreign_detector", {"pick": {"fine_radius_mm": -1}}, r"vision\.foreign_detector\.pick\.fine_radius_mm"),
])
def test_mode_config_validation(tmp_path, section, update, error):
    data = yaml.safe_load(CONFIG.read_text())
    data["vision"][section].update(update)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match=error):
        load_config(path)


def test_legacy_configuration_keeps_small_hair_behavior(tmp_path):
    data = yaml.safe_load(CONFIG.read_text())
    old = data["vision"]
    del old["small_hair"], old["big_foreign_detector"]
    old["hair_detector"]["min_area_mm2"] = 2.4
    old["fine_box_half_mm"] = 3.5
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    vision = load_config(path).vision
    assert vision.small_hair_settings.hair_detector.min_area_mm2 == 2.4
    assert vision.small_hair_settings.fine_box_half_mm == 3.5
    assert vision.small_hair_settings.parallel_detect is False
    assert vision.foreign_detector.pick.enabled
    assert vision.big_foreign_detector.enabled


def test_fine_render_keeps_pick_center_clear(config, scene):
    image, cal = scene
    legacy = replace(config, vision=replace(config.vision, big_review=replace(config.vision.big_review, enabled=False)))
    _, fine = capture(legacy, scene, "big")
    result = fine["fine_result"]
    x, y = map(round, result.pick_uv)
    output = render_fine(image, fine["observations"], result, POSE, cal, 4., coarse_uv=(x + 6, y))
    np.testing.assert_array_equal(output[y - 3:y + 3, x - 3:x + 3], image[y - 3:y + 3, x - 3:x + 3])
    assert tuple(output[y, x - 10]) == (255, 255, 0)
    assert tuple(output[y, x]) == tuple(image[y, x])


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="需要 xvfb-run 的显示服务")
def test_system_python_home_hair_toggle(tmp_path):
    code = """
import json
import os
import sys
from pathlib import Path
from nest_clear.paths import main_status_file, supervisor_state_file
for module in ('cv2', 'numpy', 'yaml'):
    sys.modules[module] = None
from nest_clear import film_mode, hair_mode
from nest_clear.ui import app

directory = Path(sys.argv[1])
ui = app.App(directory)
ui.root.withdraw()
try:
    button = ui.hair_mode_button
    assert button.cget('text') == '当前：小毛'
    supervisor = supervisor_state_file(directory)
    supervisor.parent.mkdir(parents=True, exist_ok=True)
    supervisor.write_text(json.dumps({'pid': os.getpid(), 'child_pid': os.getpid(), 'child_state': '运行'}))
    main_status = main_status_file(directory)
    main_status.parent.mkdir(parents=True, exist_ok=True)
    main_status.write_text(json.dumps({'mode': '空闲'}))
    ui.refresh()
    assert button.cget('state') == 'normal'
    button.invoke()
    assert button.cget('text') == '当前：大毛'
    assert hair_mode.read_mode(directory)
    film_mode.start_tray(directory)
    ui.refresh()
    assert button.cget('state') == 'disabled'
    button.invoke()
    assert hair_mode.read_mode(directory)
    assert not film_mode.read_mode(directory)
finally:
    ui.root.destroy()
"""
    subprocess.run(["/usr/bin/python3", "-B", "-c", code, str(tmp_path)], check=True, timeout=15)


def test_system_python_hair_toggle_without_gui(tmp_path):
    code = """
import os
import sys
from pathlib import Path
from types import SimpleNamespace
for module in ('cv2', 'numpy', 'yaml'):
    sys.modules[module] = None
from nest_clear import film_mode, hair_mode
from nest_clear.ui import app

directory = Path(sys.argv[1])
ui = SimpleNamespace(directory=directory, root=None, refresh=lambda: None)
ui._toggle_tray_mode = lambda mode, event: app.App._toggle_tray_mode(ui, mode, event)
app.read_json = lambda path: {'pid': os.getpid(), 'child_pid': os.getpid(), 'mode': '空闲'}
warnings = []
app.messagebox.showwarning = lambda *args, **kwargs: warnings.append(args)
app.App.toggle_hair_mode(ui)
assert hair_mode.read_mode(directory)
film_mode.start_tray(directory)
app.App.toggle_hair_mode(ui)
assert hair_mode.read_mode(directory) and len(warnings) == 1
film_mode.end_tray(directory)
app.App.toggle_hair_mode(ui)
assert not hair_mode.read_mode(directory)
assert not film_mode.read_mode(directory)
"""
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    subprocess.run(["/usr/bin/python3", "-B", "-c", code, str(tmp_path)], env=env, check=True, timeout=15)
