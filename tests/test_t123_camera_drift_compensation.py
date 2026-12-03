"""T123：换针对刀标定尖像素漂移补偿、基准保存 ref_cone_uv、现场回放与闭环仿真测试。"""
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from autoweaver.motion_policy.nodes.node import Status

from calibration_fixtures import seed_offset, with_chain, write_camera
from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoSearch, Sample
from nest_clear.baseline.ref_cone_guard import ConeClearance, ConeGap
from nest_clear.baseline.session import BaselineSession, DEFAULTS
from nest_clear.config import load_config
from nest_clear.devices.calib_cameras import CalibCamera
from nest_clear.flow.auto_baseline import AutoBaseline, AutoSession
from nest_clear.flow.calibration import (
    CheckPosition,
    ConfirmCalibration,
    DetectTips,
    SaveCompensation,
    SolveTips,
    StartCalibration,
)
from nest_clear.flow.modes import Mode
from nest_clear.tooltip import (
    LARGE_CAMERA_DRIFT_WARNING,
    MISSING_REF_CONE_WARNING,
    ToolTipBaseline,
    ViewCalib,
    apply_camera_drift,
    compute_compensation,
)
from nest_clear.tooltip.click import ClickResult
from nest_clear.tooltip.ref_cone import RefConeConfig, RefConeResult
from nest_clear.tooltip.schema import (
    load_baseline as schema_load_baseline,
    save_baseline as schema_save_baseline,
)
from nest_clear.tooltip.store import initialize_tools, load_baseline, load_tools, save_baseline, save_tools
from nest_clear.ui import model as ui_model
from nest_clear.workers.calib_camera import CaptureImages

ROOT = Path(__file__).resolve().parents[1]
P0 = (10.0, 20.0, 30.0)
J = {
    "front": ((74.0, 0.0, 0.0), (0.0, 0.0, 74.0)),
    "side": ((0.0, 74.0, 0.0), (0.0, 0.0, 74.0)),
}


class Board:
    def __init__(self, **values):
        self.data = values

    def read(self, key, default=None):
        return self.data.get(key, default)

    def write(self, key, value, name):
        self.data[key] = value


class Events:
    def __init__(self, root):
        self.directory = root
        self.run_directory = root / "run"
        self.rows = []

    def emit(self, name, **fields):
        self.rows.append((name, fields))

    def clock(self):
        return datetime.now().astimezone()

    def meta_update(self, **kw):
        pass


def _make_rig(tmp_path):
    config = load_config(ROOT / "config/nest_clear.yaml")
    for settings in config.tool_calibration.detection.values():
        settings["method"] = "silhouette"
    config = replace(
        config,
        travel=((-100.0, 100.0),) * 3,
        tool_calibration=replace(
            config.tool_calibration,
            enabled=True,
            directory=str(tmp_path),
            station_z_max_mm=100.0,
            tip_tolerance_mm=0.005,
        ),
        tools=((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
    )
    initialize_tools(tmp_path / "tools.yaml")
    save_tools(tmp_path / "tools.yaml", 1, (1.0, 2.0, 3.0), source="test")
    save_tools(tmp_path / "tools.yaml", 2, (4.0, 5.0, 6.0), source="test")
    events = Events(tmp_path)
    ctx = SimpleNamespace(config=config, events=events, calibration_path=tmp_path / "camera.yaml")
    write_camera(ctx.calibration_path)
    for tool in (1, 2):
        seed_offset(tmp_path, ctx.calibration_path, tool, config.tools[tool - 1])
    return ctx, tmp_path


def _draw_tip_and_cone(
    size=(480, 640),
    tip_uv=(320.0, 237.0),
    cone_uv=(320.0, 400.0),
):
    h, w = size
    image = np.full((h, w), 245, np.uint8)
    tx, ty = round(tip_uv[0]), round(tip_uv[1])
    cv2.line(image, (tx, 80), (tx, ty), 20, 6)
    cx, cy = round(cone_uv[0]), round(cone_uv[1])
    pts = np.array(
        [[cx - 3, cy], [cx + 3, cy], [cx + 38, h - 1], [cx - 38, h - 1]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, pts, 25)
    return image


def _run_change_session(
    tmp_path,
    *,
    tip_offset=(0.25, -0.18, 0.35),
    camera_shift=None,
    with_ref_cone=True,
):
    """闭环仿真整次换针对刀：支持对两路相机注入像面漂移，返回最终补偿、真值、事件与会话记录。"""
    camera_shift = camera_shift or {"front": (0.0, 0.0), "side": (0.0, 0.0)}
    ctx, root = _make_rig(tmp_path)
    ref_base = {"front": (320.0, 400.0), "side": (320.0, 400.0)}
    base_target = {"front": (320.0, 240.0), "side": (320.0, 240.0)}

    # 建立基准时的真实相机（无漂移），先测一次 ref_cone 与针尖以消除渲染亚像素偏置。
    base_cameras = {}
    for name, jac in J.items():
        cam = CalibCamera(
            name,
            {
                "backend": "mock",
                "target_uv": list(base_target[name]),
                "p0": P0,
                "jacobian": jac,
                "tip_offset": (0.0, 0.0, 0.0),
                "ref_tip_uv": list(ref_base[name]),
                "size": [480, 640],
            },
            lambda: P0,
        )
        cam.open()
        base_cameras[name] = cam

    from nest_clear.baseline.runout import measure_station_tip_frames
    from nest_clear.tooloffset.ref_tip_side import measure_ref_tip_frames, station_ref_config

    base_frames = {name: [base_cameras[name].capture() for _ in range(5)] for name in ("front", "side")}
    _, base_tip = measure_station_tip_frames(base_frames, ctx.config.tool_calibration.detection, 0.3, use_all_detected=True)
    _, base_ref = measure_ref_tip_frames(base_frames, station_ref_config(ctx.config), std_max=0.3, use_all_detected=True)
    measured_target = {v: tuple(base_tip["views"][v]["median_uv"]) for v in ("front", "side")}
    measured_ref_cone = {v: tuple(base_ref["views"][v]["median_uv"]) for v in ("front", "side")}

    views = [ViewCalib(name, measured_target[name], J[name]) for name in ("front", "side")]
    baseline = ToolTipBaseline(
        "tool1",
        P0,
        views,
        ctx.config.tools[0],
        ref_cone_uv=measured_ref_cone if with_ref_cone else None,
        ref_cone_frames={
            v: {
                "median_uv": list(measured_ref_cone[v]),
                "std_uv": base_ref["views"][v]["std_uv"],
                "identified_frames": base_ref["views"][v]["identified_frames"],
            }
            for v in ("front", "side")
        } if with_ref_cone else None,
    )
    save_baseline(with_chain(baseline, 1), root / "tool1_baseline.yaml", tool=1, source="test")

    # 换针后启动对刀：相机相对机架像面平移 camera_shift（针尖与标定尖同移）。
    actual = P0
    bb = Board(request_func=100, task_id=101, plc_tool_id=2, mode=Mode.IDLE, actual=actual)
    start = StartCalibration(ctx)
    start._blackboard = bb
    start.perform()
    check = CheckPosition(ctx, True)
    check._blackboard = bb
    check.perform()

    live_cameras = {}
    for name, jac in J.items():
        du, dv = camera_shift[name]
        cam = CalibCamera(
            name,
            {
                "backend": "mock",
                "target_uv": [base_target[name][0] + du, base_target[name][1] + dv],
                "p0": P0,
                "jacobian": jac,
                "tip_offset": tip_offset,
                "ref_tip_uv": [ref_base[name][0] + du, ref_base[name][1] + dv],
                "size": [480, 640],
            },
            lambda: bb.read("actual"),
        )
        cam.open()
        live_cameras[name] = cam

    for step_idx in range(12):
        images = CaptureImages()
        for name in ("front", "side"):
            images.frames[name] = [live_cameras[name].capture() for _ in range(5)]
            images[name] = images.frames[name][0]
        bb.write("tooltip_images", images, "test")
        bb.read("tooltip_session")["images"].append(
            {"raw": {}, "overlay": {}, "iteration": step_idx + 1}
        )
        detect = DetectTips(ctx)
        detect._blackboard = bb
        assert detect.on_start() == Status.SUCCESS, bb.read("error")

        confirm = ConfirmCalibration(ctx)
        confirm._blackboard = bb
        status = confirm.on_start()
        assert status == Status.SUCCESS, bb.read("error")
        reply = bb.read("reply_func")
        if reply == 111:
            break
        assert reply == 100
        bb.write("actual", bb.read("reply_coordinates")["calibration1_xyz"], "plc")
        bb.write("task_id", 102 + step_idx, "plc")
        bb.read("tooltip_session")["round_warnings"] = []
    else:
        raise AssertionError("换针对刀未在 12 轮内收敛")

    save_node = SaveCompensation(ctx)
    save_node._blackboard = bb
    save_node.perform()
    assert bb.read("reply_func") == 130

    new_comp = np.asarray(load_tools(root / "tools.yaml")["tools"]["tool1"]["offset_xyz"], dtype=float)
    # Mock 相机中 pixel = target + J @ (actual - p0 + tip_offset)，故物理对准在 actual = p0 - tip_offset。
    expected_p_final = np.asarray(P0, dtype=float) - np.asarray(tip_offset, dtype=float)
    true_comp = np.asarray(compute_compensation(baseline, expected_p_final).offset_xyz, dtype=float)
    record_path = ctx.events.run_directory / "tooltip" / "101" / "session_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    return new_comp, true_comp, ctx.events.rows, record


# ---------------------------------------------------------------------------
# 1. Schema / Store 读写与旧基准兼容
# ---------------------------------------------------------------------------
def test_schema_and_store_roundtrip_and_legacy_compat(tmp_path):
    views = [ViewCalib("front", (999.4, 541.5), J["front"]), ViewCalib("side", (755.9, 579.0), J["side"])]
    ref_uv = {"front": (961.67, 811.58), "side": (807.19, 827.62)}
    ref_frames = {
        "front": {"median_uv": [961.67, 811.58], "std_uv": [0.08, 0.05], "identified_frames": 5},
        "side": {"median_uv": [807.19, 827.62], "std_uv": [0.06, 0.09], "identified_frames": 5},
    }
    baseline = ToolTipBaseline("tool1", P0, views, (1.0, 2.0, 3.0), ref_cone_uv=ref_uv, ref_cone_frames=ref_frames)

    p1 = tmp_path / "schema_baseline.yaml"
    schema_save_baseline(baseline, p1)
    loaded1 = schema_load_baseline(p1)
    assert loaded1.ref_cone_uv == ref_uv
    assert loaded1.ref_cone_frames == ref_frames

    p2 = tmp_path / "store_baseline.yaml"
    save_baseline(baseline, p2, tool=1, source="test")
    loaded2 = load_baseline(p2)
    assert loaded2.ref_cone_uv == ref_uv
    assert loaded2.ref_cone_frames == ref_frames

    # 旧基准文件无 ref_cone_uv / ref_cone_frames 仍可正常加载
    legacy_path = tmp_path / "legacy_baseline.yaml"
    raw = yaml.safe_load(p2.read_text(encoding="utf-8"))
    raw.pop("ref_cone_uv")
    raw.pop("ref_cone_frames")
    legacy_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    legacy = load_baseline(legacy_path)
    assert legacy.ref_cone_uv is None
    assert legacy.ref_cone_frames is None


# ---------------------------------------------------------------------------
# 2. 手动与自动建基准均保存 ref_cone_uv 与 ref_cone_frames
# ---------------------------------------------------------------------------
def test_manual_baseline_saves_ref_cone_uv(tmp_path):
    cal = tmp_path / "cal"
    cal.mkdir()
    initialize_tools(cal / "tools.yaml")
    save_tools(cal / "tools.yaml", 1, [1.0, 2.0, 3.0], source="test")
    calibration = cal / "camera.yaml"
    write_camera(calibration)
    seed_offset(cal, calibration, 1, (1.0, 2.0, 3.0))
    detection = {v: {"method": "silhouette", "direction": [0, 1], "threshold": 127, "min_area": 5} for v in ("front", "side")}
    cfg = SimpleNamespace(
        tool_calibration=SimpleNamespace(directory=str(cal), detection=detection, click_timeout_s=2, frame_std_max_px=0.3),
        tool_offset={"settle_samples": 3, "settle_window_s": 0.03, "jitter_tol_mm": 0.02},
        tools=((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
    )

    class DualCameras:
        def open(self):
            pass

        def on_stop(self):
            pass

        def execute(self, payload):
            images = CaptureImages()
            count = payload.get("frames_per_view", 1)
            cones = {"front": (318.0, 398.0), "side": (324.0, 405.0)}
            for name in ("front", "side"):
                images.frames[name] = [_draw_tip_and_cone(cone_uv=cones[name]) for _ in range(count)]
                images.capture_times[name] = [time.monotonic() for _ in range(count)]
                images[name] = images.frames[name][0]
            return images

    class Plc:
        def execute(self, payload):
            return [1.0, 2.0, 3.0]

    events = Events(tmp_path)
    session = BaselineSession(
        cfg, DualCameras(), Plc(), events, calibration, DEFAULTS,
        click=lambda image, point, title: ClickResult(tuple(point), "manual", 8.0, 1.0),
    )

    def wait(pred, timeout=6.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return
            time.sleep(0.02)
        raise AssertionError("timeout waiting for BaselineSession")

    try:
        session.submit("baseline_select", {"tool": 1}, 1)
        wait(lambda: session.phase == "live")
        session.submit("baseline_measure", {}, 2)
        wait(lambda: session.phase == "success")
        session.submit("baseline_save", {}, 3)
        wait(lambda: session.phase == "confirm")
        session.submit("baseline_confirm", {"accept": True}, 4)
        wait(lambda: session.phase == "saved")
    finally:
        session.end()
        session.thread.join(5)

    saved = load_baseline(cal / "tool1_baseline.yaml")
    assert saved.ref_cone_uv is not None
    assert set(saved.ref_cone_uv) == {"front", "side"}
    assert abs(saved.ref_cone_uv["front"][0] - 318.0) < 3.0
    assert abs(saved.ref_cone_uv["side"][0] - 324.0) < 3.0
    assert saved.ref_cone_frames is not None
    assert saved.ref_cone_frames["front"]["identified_frames"] == 5
    assert saved.ref_cone_frames["side"]["std_uv"] is not None
    saved_events = [kw for name, kw in events.rows if name == "baseline_saved"]
    assert saved_events and "ref_cone_uv" in saved_events[-1]


def test_auto_baseline_saves_ref_cone_uv(tmp_path):
    ctx, root = _make_rig(tmp_path)
    node = AutoBaseline(ctx)
    bb = Board(task_id=42, mode=Mode.AUTO_BASELINE)
    node._blackboard = bb

    front_cone = RefConeResult(
        ok=True, point_uv=(961.67, 811.58), gap_resolvable=True,
        point_std_uv=(0.05, 0.04), identified_frames=5,
    )
    side_cone = RefConeResult(
        ok=True, point_uv=(807.19, 827.62), gap_resolvable=True,
        point_std_uv=(0.07, 0.06), identified_frames=5,
    )
    clearance = ConeClearance(
        front=ConeGap(mm=5.0, cone=front_cone),
        side=ConeGap(mm=5.0, cone=side_cone),
    )
    best_sample = Sample(
        P0,
        {
            "front": {"uv": [999.43, 541.53], "edge": 1.6, "focus": 0.98, "size": [1920, 1080], "identified_frames": 5, "measured_frames": 5, "reasons": []},
            "side": {"uv": [755.89, 578.99], "edge": 1.5, "focus": 0.97, "size": [1920, 1080], "identified_frames": 5, "measured_frames": 5, "reasons": []},
        },
        clearance=clearance,
    )
    session = AutoSession(ctx, 1, 42)
    search = session.search
    search.best = best_sample
    search.peaks = {
        "front": {"value": 0.98, "xyz": list(P0), "position": P0[1], "round": 1, "stage": "fine", "axis": "y", "attempt": 1},
        "side": {"value": 0.97, "xyz": list(P0), "position": P0[0], "round": 1, "stage": "fine", "axis": "x", "attempt": 1},
    }
    search.jacobian = {
        "front": {"matrix": [list(row) for row in J["front"]]},
        "side": {"matrix": [list(row) for row in J["side"]]},
    }
    search.jacobian_quality = {"passed": True, "condition_number": 1.2, "rms_px": {"front": 0.1, "side": 0.1}}
    node.session = session
    node.preparing = False
    node.confirming = True
    node.arrival = {"stable": True, "samples": 3, "spread_mm": [0.0, 0.0, 0.0]}

    images = CaptureImages()
    images["front"] = np.full((64, 64), 240, np.uint8)
    images["side"] = np.full((64, 64), 240, np.uint8)
    images.frames["front"] = [images["front"]]
    images.frames["side"] = [images["side"]]
    status = node.confirm(best_sample, images)
    assert status == Status.SUCCESS

    saved = load_baseline(root / "tool1_baseline.yaml")
    assert saved.ref_cone_uv == {"front": (961.67, 811.58), "side": (807.19, 827.62)}
    assert saved.ref_cone_frames["front"]["std_uv"] == [0.05, 0.04]
    assert saved.ref_cone_frames["side"]["identified_frames"] == 5
    saved_events = [kw for name, kw in ctx.events.rows if name == "baseline_saved"]
    assert saved_events and saved_events[-1]["ref_cone_uv"] == {"front": [961.67, 811.58], "side": [807.19, 827.62]}


# ---------------------------------------------------------------------------
# 3. 现场回放：20261201_change4 工具1 末轮 & 20261201_change5 工具2 末段
# ---------------------------------------------------------------------------
def _replay_solve(tmp_path, tool, p0, views, ref_cone_a, cone_live, observed_points):
    ctx, _ = _make_rig(tmp_path)
    base_no_comp = ToolTipBaseline(f"tool{tool}", p0, views, ctx.config.tools[tool - 1])
    base_with_comp = replace(base_no_comp, ref_cone_uv=ref_cone_a)

    def run_once(baseline):
        bb = Board(
            task_id=900,
            tooltip_baseline=baseline,
            tooltip_points=observed_points,
            tooltip_ref_points=cone_live,
            tooltip_focus={v: {"focused": True, "coarse": False, "width_px": None, "edge_width_px": 1.5} for v in ("front", "side")},
            tooltip_session={"tool": tool, "images": [{"raw": {}, "overlay": {}, "iteration": 1}]},
        )
        node = SolveTips(ctx)
        node._blackboard = bb
        node.perform()
        return bb.read("tooltip_result")

    return run_once(base_no_comp), run_once(base_with_comp)


def test_replay_20261201_change4_tool1_final_round(tmp_path):
    """回放 20261201_change4 (011235_22130) 工具1 末轮：补偿后侧面残差 |≤1px|、两路 Z 分歧 ≤0.015mm。"""
    p0 = (-11.307598749796549, 223.73861694335938, -34.425254821777344)
    views = [
        ViewCalib(
            "front",
            (999.4329827481878, 541.5279541015625),
            ((-80.2498456600429, -1.021207697968548, 1.033266142852677),
             (-0.41059560508930154, 1.1270522517934083, -80.50100154766643)),
        ),
        ViewCalib(
            "side",
            (755.890157072093, 578.9949951171875),
            ((2.7877079561034264, -72.39291395684641, 1.154370946860226),
             (-1.280950779135804, -0.026405995788621794, -75.12228808689832)),
        ),
    ]
    # VD1 测得的 A1 best 与 D1 标定尖 point_uv
    ref_cone_a1 = {"front": (961.6696676901445, 811.5844712080387), "side": (807.1898824608394, 827.6196340170181)}
    cone_live_d1 = {"front": (963.776952644128, 812.9048242899719), "side": (804.0246768071108, 824.6124464860337)}
    observed = {"front": (1000.5787980619517, 541.4591674804688), "side": (755.8421449658221, 574.1920166015625)}

    raw, comp = _replay_solve(tmp_path, 1, p0, views, ref_cone_a1, cone_live_d1, observed)
    assert abs(raw.residuals_uv["side"][1]) > 4.0
    assert raw.axis_disagreement["z"] > 0.055
    assert abs(comp.residuals_uv["side"][1]) <= 1.0
    assert comp.axis_disagreement["z"] <= 0.015


def test_replay_20261201_change5_tool2_final_round(tmp_path):
    """回放 20261201_change5 (014016_23719) 工具2 末段：补偿后侧面残差 |≤1px|、两路 Z 分歧 ≤0.015mm。"""
    p0 = (-10.497587521870932, 174.19918823242188, -34.52399826049805)
    views = [
        ViewCalib(
            "front",
            (994.7178196844313, 538.9656982421875),
            ((-82.47032473826958, -2.571419156160044, 1.2527377726201803),
             (-0.4637163179978866, 1.8890322312544825, -80.56309698747897)),
        ),
        ViewCalib(
            "side",
            (758.9386980954642, 576.810791015625),
            ((3.9071377013433874, -73.00316364567746, -0.8313379080071144),
             (-0.6974238020309442, 0.00764161626676696, -73.96092553942083)),
        ),
    ]
    # VD1 测得的 A2 best 标定尖 point_uv 与 change5 末轮在线 ref_measurement 中位数
    ref_cone_a2 = {"front": (962.5542210198171, 811.9740182265931), "side": (807.060386865037, 828.0214409275422)}
    cone_live_c5 = {"front": (963.8628813619501, 812.9427618271751), "side": (803.8033794982855, 824.5465897306708)}
    observed = {"front": (995.9821689195135, 538.5357055664061), "side": (758.3615726567208, 571.1799926757812)}

    raw, comp = _replay_solve(tmp_path, 2, p0, views, ref_cone_a2, cone_live_c5, observed)
    assert abs(raw.residuals_uv["side"][1]) > 4.5
    assert raw.axis_disagreement["z"] > 0.060
    assert abs(comp.residuals_uv["side"][1]) <= 1.0
    assert comp.axis_disagreement["z"] <= 0.015


# ---------------------------------------------------------------------------
# 4. 闭环仿真：有补偿收敛到真值（≤0.01mm），无补偿对照偏 ~0.06mm；旧基准提示；大漂移提示不报错
# ---------------------------------------------------------------------------
def test_simulation_drift_compensation_vs_uncompensated_control(tmp_path):
    shift = {"front": (0.0, 1.0), "side": (-4.4, -4.8)}
    comp_new, true_comp, events, record = _run_change_session(
        tmp_path / "compensated", camera_shift=shift, with_ref_cone=True,
    )
    err_comp = np.abs(comp_new - true_comp)
    assert np.all(err_comp <= 0.01), f"补偿后误差超限: {err_comp}"
    assert record["camera_drift"]["enabled"] is True
    assert record["camera_drift"]["large_drift"] is False
    assert record["camera_drift"]["drift_px"]["side"][0] == pytest.approx(-4.4, abs=0.5)
    assert record["camera_drift"]["drift_px"]["side"][1] == pytest.approx(-4.8, abs=0.5)
    assert any(name == "tooltip_detect" and kw.get("camera_drift", {}).get("enabled") for name, kw in events)
    assert any(name == "tooltip_state" and kw.get("phase") == "done" and kw.get("camera_drift", {}).get("enabled") for name, kw in events)

    # 对照组：旧基准无 ref_cone_uv，不补偿会偏 ~0.06mm，同时正常对刀并记录提示
    uncomp_new, true_comp2, legacy_events, legacy_record = _run_change_session(
        tmp_path / "uncompensated", camera_shift=shift, with_ref_cone=False,
    )
    err_uncomp = np.abs(uncomp_new - true_comp2)
    assert 0.04 <= err_uncomp[1] <= 0.08, f"无补偿对照 Y 偏差应约为 0.06mm，实际 {err_uncomp}"
    assert MISSING_REF_CONE_WARNING in legacy_record.get("baseline_warning", "")
    assert legacy_record["camera_drift"]["enabled"] is False
    assert any(
        name == "tooltip_settings_warning" and MISSING_REF_CONE_WARNING in kw.get("reason", "")
        for name, kw in legacy_events
    )


def test_simulation_large_drift_warns_without_failing(tmp_path):
    """漂移 >10px 只记录醒目提示，不报错，仍正常收敛到真值。"""
    shift = {"front": (0.0, 1.0), "side": (-8.0, -9.0)}  # side norm ≈ 12.04 px > 10 px
    comp_new, true_comp, events, record = _run_change_session(
        tmp_path / "large_drift", camera_shift=shift, with_ref_cone=True,
    )
    assert np.all(np.abs(comp_new - true_comp) <= 0.01)
    assert record["camera_drift"]["large_drift"] is True
    assert record["camera_drift"]["max_drift_px"] > 10.0
    assert any(
        name == "tooltip_advisory" and LARGE_CAMERA_DRIFT_WARNING in kw.get("quality_warning", "")
        for name, kw in events
    )


# ---------------------------------------------------------------------------
# 5. UI 格式化与显示（含无 cv2/numpy/yaml 依赖检查）
# ---------------------------------------------------------------------------
def test_ui_camera_drift_formatting_and_display(tmp_path, monkeypatch):
    from tests.test_ui_headless import Widget, Style
    from nest_clear.ui import app

    drift = {
        "enabled": True,
        "drift_px": {"front": [0.0, 1.0], "side": [-4.4, -4.8]},
        "drift_mm": {"front": [0.0, 0.013], "side": [-0.059, -0.065]},
        "large_drift": False,
    }
    formatted = ui_model.tooltip_camera_drift(drift)
    assert "相机漂移 正面(+0.00,+1.00) 侧面(-4.40,-4.80) px / 正面(+0.000,+0.013) 侧面(-0.059,-0.065) mm" == formatted

    large = {**drift, "large_drift": True, "warning": LARGE_CAMERA_DRIFT_WARNING}
    assert LARGE_CAMERA_DRIFT_WARNING in ui_model.tooltip_camera_drift(large)

    missing = {"enabled": False, "reason": MISSING_REF_CONE_WARNING}
    assert ui_model.tooltip_camera_drift(missing) == MISSING_REF_CONE_WARNING
    assert ui_model.tooltip_camera_drift(None) == ""

    # 验证 App.update_tip 在详情与提示栏中正确渲染漂移与大漂移醒目警告
    for name in ("Tk", "Frame", "Label", "Canvas", "Toplevel", "Text", "Button"):
        monkeypatch.setattr(app.tk, name, Widget)
    for name in ("Notebook", "Treeview", "Progressbar", "Scrollbar", "Button", "Entry", "Combobox", "Spinbox"):
        monkeypatch.setattr(app.ttk, name, Widget)
    monkeypatch.setattr(app.ttk, "Style", Style)
    monkeypatch.setattr(app.tkfont, "families", lambda root: ["Noto Sans Mono CJK SC"])

    class FakeCard(Widget):
        def __init__(self, parent, title, theme):
            super().__init__(parent)
            self.body = Widget(self)
            self.title_label = Widget(self)

    class FakePicture(Widget):
        def __init__(self, parent, path, theme):
            super().__init__(parent)
            self.image = None

        def poll(self):
            pass

    class FakeKeyValueGrid(Widget):
        def __init__(self, parent, keys, theme):
            super().__init__(parent)
            self.values_data = {}

        def set(self, values):
            self.values_data = values

    monkeypatch.setattr(app, "Card", FakeCard)
    monkeypatch.setattr(app, "Picture", FakePicture)
    monkeypatch.setattr(app, "KeyValueGrid", FakeKeyValueGrid)

    ui = app.App(tmp_path, ignore_before_ns=0)
    ui.update_tip({"phase": "wait_plc", "tool": 1, "message": "自动移动已下发", "camera_drift": drift})
    assert formatted in ui.tip_details.options["text"]

    ui.update_tip({"phase": "wait_plc", "tool": 1, "message": "自动移动已下发", "camera_drift": large})
    assert LARGE_CAMERA_DRIFT_WARNING in ui.tip_message.options["text"]
    assert ui.tip_message.options["fg"] == app.COLORS["yellow"]

    ui.update_tip({"phase": "wait_plc", "tool": 1, "message": "自动移动已下发", "camera_drift": missing})
    assert MISSING_REF_CONE_WARNING in ui.tip_details.options["text"]

    # 验证像素误差显示使用 target_uv (target_live)
    ui.update_tip({
        "phase": "wait_plc",
        "tool": 1,
        "message": "自动移动已下发",
        "target_uv": {"front": [1001.5, 542.8], "side": [752.7, 576.0]},
        "tip_readings": {"front": {"tip_uv": [1000.5, 541.8], "edge_width_px": 1.5}, "side": {"tip_uv": [752.2, 575.5], "edge_width_px": 1.4}},
    })
    assert "像素误差 (+1.00, +1.00) px" in ui.tip_readouts["front"].options["text"]
    assert "像素误差 (+0.50, +0.50) px" in ui.tip_readouts["side"].options["text"]

    # UI 源码不得引入 cv2/numpy/yaml
    for name in ("app.py", "model.py", "status.py"):
        src = (ROOT / "src/nest_clear/ui" / name).read_text(encoding="utf-8")
        for forbidden in ("import cv2", "import numpy", "import yaml", "from cv2", "from numpy", "from yaml"):
            assert forbidden not in src, f"{name} 不得包含 {forbidden}"
