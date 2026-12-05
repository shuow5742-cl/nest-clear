"""T188 使用内存 PLC、相机和头部界面替身验证完整闭环。"""
from dataclasses import replace
from datetime import date
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker.clock import BTClock
import numpy as np
import pytest
import yaml

from calibration_fixtures import seed_chain, write_camera
from nest_clear import film_mode, repeat_position_mode
from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.repeat_position import ALIGN, PREPOSITION
from nest_clear.guard import GuardError
from nest_clear.paths import main_status_file, supervisor_state_file
from nest_clear.record.events import EventRecorder
from nest_clear.record.images import ImageArchive
from nest_clear.record.repeat_position import append_result, read_results, reserve_round, statistics
from nest_clear.record.report import report
from nest_clear.record.summary import TraySummary
from nest_clear.tooloffset import detection
from nest_clear.vision.geometry import Calibration
from nest_clear.workers.vision import VisionWorker
from test_flow_recovery_no_tcp import MemoryCamera, MemoryPLC


@pytest.fixture
def simulate(tmp_path, monkeypatch):
    def run(*, approach="same", failure=None):
        cfg = load_config("config/nest_clear.yaml")
        cfg = replace(
            cfg, record_directory=str(tmp_path),
            tool_calibration=replace(cfg.tool_calibration, directory=str(tmp_path)),
            travel=((100., 121.), (40., 60.), (-10., 0.)),
            vision=replace(cfg.vision, responsibility_zone=False, ignore_regions_px=()),
            arrival_settle=dict(sample_interval_s=.003, settle_samples=4,
                                jitter_tol_mm=.02, settle_timeout_s=.25),
            repeat_position=dict(cfg.repeat_position, targets=["T00", "T03"], approach=approach,
                                 max_corrections=1 if failure == "未收敛" else 8),
            pick_accuracy=dict(cfg.pick_accuracy, target_center="ring"),
        )
        film_mode.write_mode(tmp_path, True)
        repeat_position_mode.write_mode(tmp_path, True)
        init_at = time.time() - 3
        supervisor_state_file(tmp_path).write_text(json.dumps({"plc_init_at": init_at}))
        cal = Calibration(np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]]),
                          np.zeros(5), np.eye(3), np.zeros(3), 20.)
        camera_path = write_camera(tmp_path / 'camera.yaml', cal)
        seed_chain(tmp_path, camera_path, cfg.tools)
        cfg = replace(cfg, vision=replace(cfg.vision, calibration=str(camera_path)))

        points = {"T03": (104., 49.), "T01": (101., 50.), "T00": (105., 51.)}
        if failure == "超行程":
            points["T00"] = (99.35, 51.)
        offset = np.array([.8, 0., 0.])
        following = np.array([.002, -.001, .002])
        state = SimpleNamespace(stage="coarse", command=None, label=None, reads=0)
        captures, detections, pushed = [], [], []

        class PLC(MemoryPLC):
            def execute(self, payload):
                if payload["operation"] == "actual":
                    state.reads += 1
                    jitter = .003 if state.reads % 2 else -.003
                    if state.stage == ALIGN and state.label == "T00" and failure == "坐标不稳定":
                        jitter *= 50
                    return tuple(state.command + following + (jitter, 0., 0.))
                return super().execute(payload)

        class Camera(MemoryCamera):
            def execute(self, payload):
                assert payload["stage"] == state.stage
                captures.append((state.stage, state.label, tuple(state.command), state.reads))
                return np.zeros((480, 640), np.uint8), {"pc_time_after": time.time()}

        def detect(image, *, sheet):
            assert sheet == "v6"
            assert state.stage in ("coarse", ALIGN)
            detections.append((state.stage, state.label))
            film_plane = batch.blackboard.read("work_cycle").film_calibration.plane_point[2]
            physical = state.command + following - offset
            px_per_mm = cal.K[0, 0] / (film_plane - physical[2])
            films = []
            for label, point in points.items():
                if state.stage == ALIGN and label == "T00" and failure == "识别失败":
                    continue
                center = np.array([320., 240.]) + (point - physical[:2]) * px_per_mm
                ring_bias = 0. if failure == "超行程" and label == "T00" else .18
                if label == "T00" and failure == "修正量过大":
                    ring_bias = 2.5
                if state.stage == ALIGN and label == "T00" and failure == "未收敛":
                    center = np.array([320. + .2 * px_per_mm, 240.])
                ring = tuple(center + (ring_bias * px_per_mm, 0.))
                noise = .2 if len(detections) % 2 else -.1
                films.append(SimpleNamespace(label=label, ring_uv=ring, cross_uv=tuple(center + (noise, -.1)),
                                             marker=[[0, 0], [4, 0], [4, 4], [0, 4]]))
            return films

        monkeypatch.setattr(detection, "detect", detect)
        monkeypatch.setattr(detection, "refine_cross_center", lambda image, film: (
            film.cross_uv, {"ok": True, "rms_mm": .01, "ring_cross_mm": .01}))
        board = WorldBoard()
        clock = BTClock(board)
        plc = PLC()
        events = EventRecorder(tmp_path, 'main', run=True)
        TraySummary(events)
        events.archive = ImageArchive(events, True, 'png', 1, 30, queue_size=128)
        publisher = SimpleNamespace(enabled=True, publish=lambda camera, image, **fields:
                                    pushed.append((camera, image, fields)))
        for worker in (plc, Camera(), VisionWorker(None, cal, 1., 20, cfg.vision, pick_accuracy=cfg.pick_accuracy)):
            clock.attach_worker(worker)
        path = [(103., 50., -3.), (108., 50., -3.)]
        batch = build_batch(board, cfg, path, RequestTracker(0), events, calibration=cal, publisher=publisher)
        clock.submit(batch)

        def request(task, func):
            plc.request = task, func, None
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                clock.tick_once()
                if task in plc.replies and not events.request_pending:
                    return plc.replies[task]
                time.sleep(.001)
            pytest.fail(f"任务 {task}（{state.stage}）未应答")

        try:
            reply, coordinates = request(1, 1)
            # 模拟外部改文件，验证本盘开关已锁定；顺便改父状态验证初始化时间快照。
            repeat_position_mode.write_mode(tmp_path, False)
            supervisor_state_file(tmp_path).write_text(json.dumps({"plc_init_at": time.time()}))
            for task in range(2, 48):
                assert reply == 1 and "scan_xyz" in coordinates
                state.command, state.reads = np.array(coordinates["scan_xyz"]), 0
                cycle = batch.blackboard.read("work_cycle")
                state.stage = cycle.expect(20)
                state.label = getattr(cycle.current_target(), "film_label", None)
                reply, coordinates = request(task, 20)
                if reply == 9:
                    break
            assert reply == 9 and coordinates == {"removable_count": 0}
            assert not batch.blackboard.read("fault_latched")
        finally:
            clock.shutdown()
            events.archive.close()
        assert {func for func, _ in plc.replies.values()} == {1, 9}
        assert all("pick1_xyz" not in coords and "pick2_xyz" not in coords for _, coords in plc.replies.values())
        rows = read_results(tmp_path, date.today())
        event_rows = [json.loads(line) for line in (events.run_directory / "events.jsonl").read_text().splitlines()]
        result_events = [row for row in event_rows if row["event"] == "repeat_position"]
        assert [{key: row[key] for key in result} for row, result in zip(result_events, rows)] == rows
        assert len(result_events) == len(rows)
        assert all(row["last_plc_init_at"] == init_at and row["round"] == 1 for row in rows)
        return SimpleNamespace(rows=rows, captures=captures, detections=detections, pushed=pushed,
                               expected={label: tuple(np.array(xy) + offset[:2]) for label, xy in points.items()})
    return run


@pytest.mark.parametrize("approach, directions", [
    ("same", [(-.3, -.3)]),
    ("four", [(-.3, 0.), (.3, 0.), (0., -.3), (0., .3)]),
])
def test_closed_loop_records_plc_coordinates_and_uses_preposition(simulate, tmp_path, approach, directions):
    result = simulate(approach=approach)
    rows = result.rows
    assert [(row["label"], tuple(row["approach"])) for row in rows] == [
        (label, direction) for label in ("T00", "T03") for direction in directions
    ]
    assert [capture[0] for capture in result.captures].count("coarse") == 2
    assert all(stage != PREPOSITION for stage, _ in result.detections)
    assert all(label != "T01" for _, label, _, _ in result.captures)
    fine = iter(capture for capture in result.captures if capture[0] != "coarse")
    for row in rows:
        assert row["outcome"] == "重合"
        assert 0 < row["corrections"] <= 2
        assert row["residual_px"] <= 1.
        assert row["plc_actual_xyz"][:2] == pytest.approx(result.expected[row["label"]], abs=.013)
        assert row["plc_actual_xyz"][0] - row["command_xyz"][0] == pytest.approx(.002)
        assert row["plc_actual_xyz"] != row["pixel_corrected_xyz"]
        assert row["settle_jitter_mm"] == pytest.approx([.006, 0., 0.])
        assert row["plc_actual_xyz"] == pytest.approx(np.mean([xyz for _, xyz in row["settle"]["samples"][-4:]], axis=0))
        raw_path = tmp_path / row["raw_path"]
        assert raw_path.is_file()
        assert raw_path.with_name(raw_path.name.replace("_raw.png", "_ovl.jpg")).is_file()
        for _ in range(row["corrections"] + 1):
            before, after = next(fine), next(fine)
            assert before[:2] == (PREPOSITION, row["label"])
            assert after[:2] == (ALIGN, row["label"])
            assert before[3] == 0 and after[3] >= 4
            assert np.subtract(before[2][:2], after[2][:2]) == pytest.approx(row["approach"])
            assert before[2][2] == after[2][2] == row["command_xyz"][2]
    assert next(fine, None) is None
    assert len(list(tmp_path.rglob("*repeat_preposition*_raw.png"))) == len(rows) + sum(row["corrections"] for row in rows)
    alignment_images = [(camera, image) for camera, image, meta in result.pushed if "重合" in meta["title"]]
    assert len(alignment_images) == len(rows)
    assert all(camera == "main" and image[240, 320, 2] > 200 for camera, image in alignment_images)


@pytest.mark.parametrize("failure", ["修正量过大", "未收敛", "识别失败", "坐标不稳定", "超行程"])
def test_alignment_failure_records_and_continues(simulate, failure):
    result = simulate(failure=failure)
    failed, success = result.rows
    assert (failed["label"], failed["outcome"], failed["corrections"]) == (
        "T00", failure, 1 if failure == "未收敛" else 0)
    assert set(failed["details"]) == {"reason_code", "what", "where", "hint"}
    assert (success["label"], success["outcome"]) == ("T03", "重合")
    if failure == "坐标不稳定":
        assert failed["plc_actual_xyz"] is None
        assert failed["settle"]["timed_out"]
        assert failed["raw_path"] and (ALIGN, "T00") not in result.detections
    if failure == "超行程":
        assert "预位" in failed["details"]["where"]
        assert all(label != "T00" for _, label, _, _ in result.captures)


def test_mode_ui_dependency_and_tray_lock(tmp_path, monkeypatch):
    from nest_clear.ui import app
    supervisor_state_file(tmp_path).write_text(json.dumps({"pid": 80, "child_pid": 81}))
    main_status_file(tmp_path).parent.mkdir()
    main_status_file(tmp_path).write_text(json.dumps({"mode": "空闲"}))
    warn, error = Mock(), Mock()
    monkeypatch.setattr(app.messagebox, "showwarning", warn)
    monkeypatch.setattr(app.messagebox, "showerror", error)
    ui = app.App.__new__(app.App)
    ui.directory, ui.root, ui.refresh = tmp_path, None, Mock()
    ui.toggle_repeat_position()
    assert not repeat_position_mode.read_mode(tmp_path)
    assert "先开启" in error.call_args.args[1]
    ui.toggle_film_mode()
    ui.toggle_repeat_position()
    assert film_mode.start_tray(tmp_path, include_repeat=True) == (True, True)
    import os
    supervisor_state_file(tmp_path).write_text(json.dumps({"pid": 80, "child_pid": os.getpid()}))
    ui.toggle_repeat_position()
    ui.toggle_film_mode()
    assert warn.call_count == 2
    assert film_mode.read_mode(tmp_path) and repeat_position_mode.read_mode(tmp_path)
    film_mode.end_tray(tmp_path)
    ui.toggle_film_mode()
    assert film_mode.start_tray(tmp_path, include_repeat=True) == (False, False)
    assert not repeat_position_mode.read_mode(tmp_path)


def test_daily_statistics_and_headless_records(tmp_path, monkeypatch):
    from nest_clear.ui import app
    from test_ui_headless import Widget
    day = date.today()
    assert reserve_round(tmp_path, day) == 1
    assert reserve_round(tmp_path, day) == 2
    assert reserve_round(tmp_path, day) == 3
    for number, label, xyz in [
        (1, "T00", (100., 40., -3.)), (1, "T10", (110., 45., -3.)),
        (2, "T00", (100.75, 40.25, -3.)), (2, "T10", (111.25, 45.25, -2.5)),
        (3, "T00", None),
    ]:
        append_result(tmp_path, day, {"round": number, "label": label, "approach": (-.3, -.3),
                                     "plc_actual_xyz": xyz, "outcome": "重合" if xyz else "识别失败"})
    stats = statistics(read_results(tmp_path, day))
    assert stats.ranges["T10"] == (1.25, .25, .5)
    assert stats.stddev["T10"] == (.625, .125, .25)
    assert stats.translations[2] == ((1., .25, .25), 2)
    assert stats.translations[3] == (None, 0)
    assert stats.residual_ranges == {"T00": (.25, 0., .25), "T10": (.25, 0., .25)}
    text = report(tmp_path, day)
    assert "重复定位测试" in text and "第 3 轮 X−Y−  识别失败" in text
    assert "第 2 轮  1.000 / 0.250 / 0.250（2 个匹配标签）" in text
    assert "极差 X/Y/Z  1.250 / 0.250 / 0.500    标准差 X/Y/Z  0.625 / 0.125 / 0.250" in text
    assert "扣除整体平移后的剩余极差（X/Y/Z）\n    T00  0.250 / 0.000 / 0.250" in text

    for module, names in ((app.tk, ("Toplevel", "Label", "Button")), (app.ttk, ("Treeview", "Scrollbar"))):
        for name in names:
            monkeypatch.setattr(module, name, Widget)
    monkeypatch.setattr(Widget, "xview", lambda self, *args: None, raising=False)
    ui = app.App.__new__(app.App)
    ui.directory, ui.root = tmp_path, Widget()
    ui.show_repeat_position_records()
    window = ui.root.children[0]
    tree = next(child for child in window.children if child.options.get("show") == "headings")
    assert tree.options["columns"] == ["标签", "第 1 轮 X/Y/Z", "第 2 轮 X/Y/Z", "第 3 轮 X/Y/Z", "极差 X/Y/Z"]
    assert tree.rows["0"]["values"][-2:] == ("X−Y−  识别失败", "0.750 / 0.250 / 0.000")
    append_result(tmp_path, day, {"round": 4, "label": "T00", "approach": (.3, 0.),
                                 "plc_actual_xyz": (100., 40., -3.), "outcome": "重合"})
    next(child for child in window.children if child.options.get("text") == "刷新").options["command"]()
    assert "第 4 轮 X/Y/Z" in tree.options["columns"]


@pytest.mark.parametrize("key, value", [
    ("targets", []), ("targets", ["T73"]), ("targets", ["T00", "T00"]),
    ("approach", "diagonal"), ("approach_offset_mm", 0), ("tolerance_px", float("nan")),
    ("max_step_mm", -1), ("max_corrections", -2), ("max_corrections", True),
])
def test_invalid_config_has_chinese_path(tmp_path, key, value):
    with open("config/nest_clear.yaml", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    data["repeat_position"][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match=rf"配置项 repeat_position\.{key}"):
        load_config(path)
