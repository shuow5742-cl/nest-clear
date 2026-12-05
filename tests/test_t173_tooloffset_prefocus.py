"""T173：90 工具偏移标定预对焦（离焦判定+XY 聚焦 → Z 居中 → 复核焦 → 探测/对准）测试。"""

from dataclasses import replace
import json
import math
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock

from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoBaselineFailed, Sample, VIEWS
from nest_clear.baseline.ref_cone_guard import ConeClearance, ConeGap
from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.guard import GuardError
from nest_clear.record.events import EventRecorder
from nest_clear.tooloffset.alignment import AlignConfig, ToolAlignmentSession
from nest_clear.tooloffset.prefocus import ToolPrefocusSearch
from nest_clear.tooloffset.store import load_offset
from nest_clear.tooltip.ref_cone import RefConeResult
from nest_clear.tooltip.ref_cone_gap import SCALE_MODE
from nest_clear.tooltip.store import initialize_tools
from nest_clear.vision.geometry import Calibration
from nest_clear.workers.calib_camera import CaptureImages
from nest_clear.workers.tooloffset import ToolOffsetWorker


def _make_sample(
    xyz,
    *,
    tip_uvs,
    focus_vals,
    edge_vals,
    ref_uvs=None,
    size=(640, 480),
    mm_per_px=None,
    jacobians=None,
):
    mm_per_px = mm_per_px or {"front": 0.015, "side": 0.015}
    views = {}
    for name in VIEWS:
        uv = tip_uvs[name]
        views[name] = {
            "uv": list(uv) if uv is not None else None,
            "focus": focus_vals[name],
            "edge": edge_vals[name],
            "size": list(size),
            "frame_uvs": [list(uv)] * 5 if uv is not None else [None] * 5,
            "guard_uvs": [list(uv)] * 5 if uv is not None else [None] * 5,
            "identified_frames": 5 if uv is not None else 0,
            "measured_frames": 5 if focus_vals[name] is not None else 0,
            "total_frames": 5,
            "reasons": [],
            "frames": [],
        }
    clearance = None
    if ref_uvs is not None:
        gaps = {}
        for name in VIEWS:
            r_uv = ref_uvs[name]
            t_uv = tip_uvs[name]
            cone = RefConeResult(
                ok=True,
                point_uv=tuple(r_uv),
                axis_direction=(0.0, -1.0),
                gap_resolvable=True,
                identified_frames=5,
            )
            gap_mm = (r_uv[1] - t_uv[1]) * mm_per_px[name] if t_uv is not None else None
            gaps[name] = ConeGap(mm=gap_mm, mode=SCALE_MODE, cone=cone, tip_uv=tuple(t_uv) if t_uv is not None else None)
        clearance = ConeClearance.from_views(gaps, jacobians or {}, mm_per_px=mm_per_px)
    return Sample(tuple(float(v) for v in xyz), views, clearance)


class _SyntheticOpticalStation:
    """合成双路对刀相机光学模型：含景深清晰度曲线、倾斜焦面与标准尖间隙。"""

    def __init__(
        self,
        *,
        focus_xy=(100.0, 50.0),
        ref_xyz=(100.0, 50.0, -10.0),
        ref_uv=(320.0, 430.0),
        scale_px_per_mm=65.0,
        size=(640, 480),
        focus_slope_z=(0.0, 0.0),
    ):
        self.focus_xy = np.asarray(focus_xy, dtype=float)
        self.ref_xyz = np.asarray(ref_xyz, dtype=float)
        self.ref_uv = np.asarray(ref_uv, dtype=float)
        self.scale = float(scale_px_per_mm)
        self.size = size
        self.focus_slope_z = np.asarray(focus_slope_z, dtype=float)
        self.j_front = np.array([[self.scale, 0.0, 0.0], [0.0, 0.0, -self.scale]])
        self.j_side = np.array([[0.0, self.scale, 0.0], [0.0, 0.0, -self.scale]])
        self.mm_per_px = {"front": 1.0 / self.scale, "side": 1.0 / self.scale}

    def sample(self, xyz, *, jacobians=None):
        p = np.asarray(xyz, dtype=float)
        d = p - self.ref_xyz
        uv_f = self.ref_uv + self.j_front @ d
        uv_s = self.ref_uv + self.j_side @ d
        # front 景深轴 Y，side 景深轴 X；可选随 Z 漂移的焦面用于测试居中后复核焦
        fx = self.focus_xy[0] + self.focus_slope_z[0] * (p[2] - self.ref_xyz[2] - 3.0)
        fy = self.focus_xy[1] + self.focus_slope_z[1] * (p[2] - self.ref_xyz[2] - 3.0)
        dy = p[1] - fy
        dx = p[0] - fx
        focus_f = 120.0 * math.exp(-0.5 * (dy / 0.55) ** 2)
        focus_s = 120.0 * math.exp(-0.5 * (dx / 0.55) ** 2)
        edge_f = 1.6 + 2.8 * abs(dy)
        edge_s = 1.6 + 2.8 * abs(dx)
        return _make_sample(
            xyz,
            tip_uvs={"front": uv_f, "side": uv_s},
            focus_vals={"front": focus_f, "side": focus_s},
            edge_vals={"front": edge_f, "side": edge_s},
            ref_uvs={"front": self.ref_uv, "side": self.ref_uv},
            size=self.size,
            mm_per_px=self.mm_per_px,
            jacobians=jacobians,
        )


def test_prefocus_config_defaults_and_validation(tmp_path):
    cfg = load_config("config/nest_clear.yaml")
    assert cfg.tool_offset["prefocus"] == {"enabled": True, "focus_ratio": 0.7, "skip_edge_px": 3.0}
    assert cfg.tool_calibration.auto_baseline.pass_ratio == pytest.approx(0.90)

    raw = yaml.safe_load(open("config/nest_clear.yaml", encoding="utf-8"))
    # 省略 prefocus 时默认 enabled=True, focus_ratio=0.7, skip_edge_px=3.0
    raw["tool_offset"].pop("prefocus", None)
    p1 = tmp_path / "omit.yaml"
    p1.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(p1, require_tools=False).tool_offset["prefocus"] == {
        "enabled": True,
        "focus_ratio": 0.7,
        "skip_edge_px": 3.0,
    }

    # enabled=False 与自定义合法门限合法
    raw["tool_offset"]["prefocus"] = {"enabled": False, "focus_ratio": 0.8, "skip_edge_px": 2.5}
    p2 = tmp_path / "off.yaml"
    p2.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(p2, require_tools=False).tool_offset["prefocus"] == {
        "enabled": False,
        "focus_ratio": 0.8,
        "skip_edge_px": 2.5,
    }

    # 非法类型、越界值与未知键被拦截
    for bad in (
        True,
        {"enabled": "yes"},
        {"enabled": True, "extra": 1},
        {"enabled": True, "focus_ratio": 0.0},
        {"enabled": True, "focus_ratio": -0.2},
        {"enabled": True, "focus_ratio": 1.1},
        {"enabled": True, "skip_edge_px": 0.0},
        {"enabled": True, "skip_edge_px": -1.0},
    ):
        raw["tool_offset"]["prefocus"] = bad
        p_bad = tmp_path / "bad.yaml"
        p_bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(GuardError) as exc:
            load_config(p_bad, require_tools=False)
        assert exc.value.code == "CONFIG-INVALID"


def test_prefocus_skip_edge_px_boundary():
    """T173b：两路 edge ≤ skip_edge_px(3.0) 跳过 XY 聚焦；某路 > 3.0 触发 XY 聚焦。"""
    ref_xyz = (100.0, 50.0, -10.0)
    ref_uv = (320.0, 430.0)
    mm_per_px = {"front": 1.0 / 65.0, "side": 1.0 / 65.0}
    pose = (100.0, 50.0, -7.0)  # front v=235，已在中心内

    # 两路 edge 恰好 3.0px（≤ 3.0）-> 直接跳过 XY 聚焦且 0 步完成
    pf_skip = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, focus_ratio=0.7, skip_edge_px=3.0, mm_per_px=mm_per_px)
    s_ok = _make_sample(
        pose,
        tip_uvs={"front": (320.0, 235.0), "side": (320.0, 235.0)},
        focus_vals={"front": 80.0, "side": 80.0},
        edge_vals={"front": 3.0, "side": 2.9},
        ref_uvs={"front": ref_uv, "side": ref_uv},
        mm_per_px=mm_per_px,
    )
    assert pf_skip.step(s_ok) is None
    assert pf_skip.skipped_initial_xy is True
    assert pf_skip.moves == 0

    # front edge = 3.1px（> 3.0）-> 不跳过，开始 XY 聚焦扫描
    pf_scan = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, focus_ratio=0.7, skip_edge_px=3.0, mm_per_px=mm_per_px)
    s_blur = _make_sample(
        pose,
        tip_uvs={"front": (320.0, 235.0), "side": (320.0, 235.0)},
        focus_vals={"front": 75.0, "side": 80.0},
        edge_vals={"front": 3.1, "side": 2.5},
        ref_uvs={"front": ref_uv, "side": ref_uv},
        mm_per_px=mm_per_px,
    )
    nxt = pf_scan.step(s_blur)
    assert nxt is not None
    assert pf_scan.skipped_initial_xy is False
    assert pf_scan.stage == "scan_y"


def test_prefocus_focus_ratio_075_accepted_and_065_rejected():
    """T173b：聚焦合格线为 focus_ratio=0.7 → 0.75×峰值判合格、0.65×峰值不合格；扫描越峰且≥0.7×峰值可提前结束。"""
    mm_per_px = {"front": 1.0 / 65.0, "side": 1.0 / 65.0}
    ref_uv = (320.0, 430.0)
    pf = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, focus_ratio=0.7, skip_edge_px=3.0, mm_per_px=mm_per_px)
    pf.peaks = {
        "front": {"value": 100.0, "position": 50.0, "round": 1, "stage": "scan_y", "axis": "y", "attempt": 1},
        "side": {"value": 100.0, "position": 100.0, "round": 1, "stage": "scan_x", "axis": "x", "attempt": 1},
    }
    s_pass = _make_sample(
        (100.0, 50.0, -7.0),
        tip_uvs={"front": (320.0, 235.0), "side": (320.0, 235.0)},
        focus_vals={"front": 75.0, "side": 75.0},
        edge_vals={"front": 2.4, "side": 2.4},
        ref_uvs={"front": ref_uv, "side": ref_uv},
        mm_per_px=mm_per_px,
    )
    s_fail = _make_sample(
        (100.0, 50.0, -7.0),
        tip_uvs={"front": (320.0, 235.0), "side": (320.0, 235.0)},
        focus_vals={"front": 65.0, "side": 90.0},
        edge_vals={"front": 2.4, "side": 2.4},
        ref_uvs={"front": ref_uv, "side": ref_uv},
        mm_per_px=mm_per_px,
    )
    assert pf.step_accepted(s_pass) is True
    assert pf.is_post_z_focused(s_pass) is True
    assert pf.step_accepted(s_fail) is False
    assert pf.is_post_z_focused(s_fail) is False

    # 验证单轴扫描在越峰且当前点 ≥ 0.7×峰值时提前结束
    ref_xyz = (100.0, 50.0, -10.0)
    station = _SyntheticOpticalStation(focus_xy=(99.9, 50.0), ref_xyz=ref_xyz)
    pf_early = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, focus_ratio=0.7, skip_edge_px=3.0, mm_per_px=station.mm_per_px)
    pose = (99.9, 49.2, -7.0)  # front Y 离焦 0.8mm
    while True:
        nxt = pf_early.step(station.sample(pose, jacobians=pf_early.guard_jacobians))
        if nxt is None:
            break
        pose = tuple(float(np.float32(v)) for v in nxt)
    assert pf_early.best is not None
    assert pf_early.early_stopped_scans >= 1


def test_prefocus_defocused_runs_xy_focus_then_z_center_and_alignment_converges():
    """6b：P0 时一路离焦且 Z 偏离中心 → 先 XY 聚焦 → 再 Z 居中 → 探测/对准并收敛到真偏移。"""
    target_xy = (88.0, 58.0)
    true_offset = (12.0, -8.0)
    ref_xyz = (target_xy[0] + true_offset[0], target_xy[1] + true_offset[1], -10.0)
    # P0：Y 离焦 0.8mm（front edge ≈ 3.84px > 3.0px），Z=-7.8（front v≈287 vs 240，偏离中心）
    station = _SyntheticOpticalStation(focus_xy=(ref_xyz[0] - 0.1, ref_xyz[1] + 0.2), ref_xyz=ref_xyz)
    p0_arrival = (ref_xyz[0] - 0.1, ref_xyz[1] - 0.6, -7.8)

    pf = ToolPrefocusSearch(
        AutoBaselineConfig(),
        align_clearance_mm=2.0,
        mm_per_px=station.mm_per_px,
        station_xy_half_mm=3.0,
        station_z_max_mm=0.0,
    )
    pose = p0_arrival
    stage_order = []
    while True:
        sample = station.sample(pose, jacobians=pf.guard_jacobians)
        nxt = pf.step(sample)
        stage_order.append(pf.phase_name())
        if nxt is None:
            break
        pose = tuple(float(np.float32(v)) for v in nxt)

    assert pf.initial_focus_ok is False
    assert pf.skipped_initial_xy is False
    assert pf.z_centered is True
    assert pf.best is not None
    # 确认先预对焦再 Z 居中
    first_z = stage_order.index("z_center")
    assert first_z > 0 and all(s == "prefocus" for s in stage_order[:first_z])
    # Z 已居中到 front 竖直视野中心附近
    assert abs(pf.best.views["front"]["size"][1] / 2 - pf.best.views["front"]["uv"][1]) <= pf.cfg.z_center_tol_px

    # 将预对焦完成后的位置作为 ToolAlignmentSession 的 P0，完成探测+XY 对准
    align = ToolAlignmentSession(
        1,
        target_xy,
        None,
        AlignConfig(probe_step_xy_mm=0.2, probe_step_z_mm=2.0, align_clearance_mm=2.0),
        scales_um_per_px={"front": 1000.0 / station.scale, "side": 1000.0 / station.scale},
    )
    pose = pf.best.xyz
    while True:
        s = station.sample(pose)
        dec = align.step(
            pose,
            {"front": tuple(s.views["front"]["uv"]), "side": tuple(s.views["side"]["uv"])},
            {"front": tuple(station.ref_uv), "side": tuple(station.ref_uv)},
        )
        if dec["status"] == "converged":
            break
        assert dec["status"] == "move", dec
        pose = dec["target"]

    assert align.p0 == pytest.approx(pf.best.xyz, abs=1e-6)
    assert dec["offset_xy"] == pytest.approx(true_offset, abs=0.02)


def test_prefocus_already_focused_skips_initial_xy_focus():
    """6b：P0 已聚焦时跳过初次 XY 聚焦；若 Z 也已居中则 0 步直接完成。"""
    ref_xyz = (100.0, 50.0, -10.0)
    station = _SyntheticOpticalStation(focus_xy=(100.0, 50.0), ref_xyz=ref_xyz)

    # 1) 已聚焦但 Z 偏离中心 -> 跳过初次 XY 聚焦，仅做 Z 居中
    pf = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, mm_per_px=station.mm_per_px)
    pose = (100.0, 50.0, -7.8)  # front v=287 vs 240
    phases = []
    while True:
        nxt = pf.step(station.sample(pose, jacobians=pf.guard_jacobians))
        phases.append(pf.phase_name())
        if nxt is None:
            break
        pose = tuple(float(np.float32(v)) for v in nxt)
    assert pf.initial_focus_ok is True
    assert pf.skipped_initial_xy is True
    assert pf.z_centered is True
    assert pf.refocused_after_z is False
    assert pf.scans == []  # 未执行 XY 扫描

    # 2) 已聚焦且 Z 已在中心（v=235 vs 240，误差 5px <= 15px）-> 0 步直接完成
    pf0 = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, mm_per_px=station.mm_per_px)
    assert pf0.step(station.sample((100.0, 50.0, -7.0))) is None
    assert pf0.moves == 0
    assert pf0.skipped_initial_xy is True
    assert pf0.z_centered is False


def test_prefocus_refocuses_after_z_center_when_focus_degrades():
    """Z 居中后若焦面倾斜导致清晰度下降不合格，复核焦触发二次 XY 聚焦。"""
    ref_xyz = (100.0, 50.0, -10.0)
    # 焦面随 Z 倾斜 0.9 mm/mm，使得 Z 居中抬高 1mm 后 Y 离焦
    station = _SyntheticOpticalStation(
        focus_xy=(100.0, 50.0),
        ref_xyz=ref_xyz,
        focus_slope_z=(0.0, 0.9),
    )
    # Z=-7.0 时 ref_xyz[2]+3.0=-7.0，焦面恰好在 (100, 50)；但 Z=-7.9 时先离焦或 Z=-7.0 时先对焦？
    # 调整 ref_uv 使 Z=-7.0 处 v=300（需抬 Z 约 0.92mm 居中，抬后焦面移至 y=50.83 -> 离焦！）
    station.ref_uv = np.array([320.0, 495.0])
    pf = ToolPrefocusSearch(AutoBaselineConfig(), align_clearance_mm=2.0, mm_per_px=station.mm_per_px)
    pose = (100.0, 50.0, -7.0)
    while True:
        nxt = pf.step(station.sample(pose, jacobians=pf.guard_jacobians))
        if nxt is None:
            break
        pose = tuple(float(np.float32(v)) for v in nxt)
    assert pf.skipped_initial_xy is True
    assert pf.z_centered is True
    assert pf.refocused_after_z is True
    assert pf.accepted(pf.best, pf.cfg.pass_ratio)


def test_prefocus_low_clearance_lifts_z_and_z_center_clamps_floor():
    """6c：预对焦中预测间隙不足 → 先抬 Z 而非失败；Z 居中向下受 align_clearance_mm 约束。"""
    ref_xyz = (100.0, 50.0, -10.0)
    station = _SyntheticOpticalStation(focus_xy=(100.0, 50.0), ref_xyz=ref_xyz)
    # P0 间隙不足且 front 离焦，第一条指令必须是原地抬 Z。
    pf = ToolPrefocusSearch(
        AutoBaselineConfig(),
        align_clearance_mm=2.0,
        mm_per_px=station.mm_per_px,
        station_z_max_mm=0.0,
    )
    start = pose = (100.0, 49.0, -8.6)
    targets = []
    recorded_lifts = []
    while True:
        target = pf.step(station.sample(pose, jacobians=pf.guard_jacobians))
        if target is None:
            break
        pose = tuple(float(np.float32(v)) for v in target)
        targets.append(pose)
        if pf.last_lift_info is not None:
            recorded_lifts.append(pf.last_lift_info['lifted_z'])
            assert pf.guard_predicted_mm == pytest.approx(2.2)
        arrived = station.sample(pose)
        assert all(view["uv"][1] >= pf.cfg.edge_margin_px for view in arrived.views.values())
    lift, first_xy = targets[:2]
    assert lift[:2] == pytest.approx(start[:2])
    assert lift[2] == pytest.approx(-7.608, abs=1e-5)
    assert first_xy[:2] != pytest.approx(lift[:2])
    assert first_xy[2] == pytest.approx(lift[2])
    assert recorded_lifts == [lift[2]]
    assert pf.lift_count == len(recorded_lifts)

    # 相机画面中心低于间隙下限，Z 居中应只下行到安全下限。
    station_low = _SyntheticOpticalStation(focus_xy=(100.0, 50.0), ref_xyz=ref_xyz, ref_uv=(320.0, 320.0))
    pf_clamp = ToolPrefocusSearch(
        AutoBaselineConfig(),
        align_clearance_mm=2.0,
        mm_per_px=station_low.mm_per_px,
        station_z_max_mm=0.0,
    )
    pose = (100.0, 50.0, -6.5)
    down_targets = []
    while True:
        target = pf_clamp.step(station_low.sample(pose, jacobians=pf_clamp.guard_jacobians))
        if target is None:
            break
        arrived = tuple(float(np.float32(v)) for v in target)
        if arrived[2] < pose[2]:
            assert arrived[:2] == pytest.approx(pose[:2])
            down_targets.append(arrived)
        pose = arrived
    assert down_targets == [pytest.approx((100.0, 50.0, -7.95), abs=1e-5)]
    assert pf_clamp.best.xyz == down_targets[0]
    assert pf_clamp.cone_gap() == pytest.approx(2.0)


def test_prefocus_cannot_lift_z_fails_with_stage_name():
    """6c：预对焦中预测间隙不足且抬不上去（受 Z 上限 0.0 限制）→ 失败且文案含阶段名。"""
    ref_xyz = (100.0, 50.0, -1.3)  # 当前 Z=0.0 时原始间隙仅 1.3mm，无法再抬高 Z
    station = _SyntheticOpticalStation(focus_xy=(100.0, 50.0), ref_xyz=ref_xyz)
    pf = ToolPrefocusSearch(
        AutoBaselineConfig(),
        align_clearance_mm=2.0,
        mm_per_px=station.mm_per_px,
        station_z_max_mm=0.0,
    )
    with pytest.raises(AutoBaselineFailed) as exc:
        pf.step(station.sample((100.0, 50.0, 0.0)))
    msg = str(exc.value)
    assert "预对焦" in msg
    assert "间隙不足" in msg
    assert pf.guard_error_kind == "间隙不足"


class _MockPLC(AsyncRequestWorker):
    name = "plc"

    def __init__(self):
        super().__init__()
        self.request = (0, 0, None)
        self.actual = (100.0, 50.0, -7.0)
        self.replies = {}
        self.diagnostic = None

    def execute(self, payload):
        op = payload["operation"]
        if op == "request":
            task, code, tool_id = self.request
            return task, code, tool_id, None
        if op == "actual":
            return self.actual
        if op == "reply":
            self.replies[payload["task_id"]] = (payload["func"], payload["coordinates"])
            self.diagnostic = payload["diagnostic"]


class _MockCalibCamera(AsyncRequestWorker):
    name = "calib_camera"

    def __init__(self, plc, render_fn):
        super().__init__()
        self.plc = plc
        self.render_fn = render_fn

    def execute(self, payload):
        n = int(payload.get("frames_per_view", 5))
        pose = self.plc.actual
        imgs = CaptureImages()
        imgs.frames = {}
        imgs.capture_times = {}
        for view in ("front", "side"):
            frame = self.render_fn(view, pose)
            imgs.frames[view] = [frame.copy() for _ in range(n)]
            imgs.capture_times[view] = [time.monotonic()] * n
            imgs[view] = frame
        return imgs


@pytest.mark.parametrize("prefocus_enabled", [False, True])
def test_tooloffset_flow_prefocus_e2e(tmp_path, prefocus_enabled):
    """6a + 6b 流程级闭环（无 TCP）：关闭时与旧行为一致，开启时先预对焦/Z 居中再探测对准并记录事件。"""
    from calibration_fixtures import write_camera
    from test_tooloffset_alignment import _render_backlit_scene

    cfg = load_config("config/nest_clear.yaml")
    cal_dir = tmp_path / "calibration"
    cal_dir.mkdir()
    initialize_tools(cal_dir / "tools.yaml")
    camera_path = cal_dir / "camera.yaml"
    cal = Calibration(
        np.array([[2000.0, 0.0, 2000.0], [0.0, 2000.0, 1500.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        np.diag([1.0, -1.0, -1.0]),
        np.zeros(3),
        -105.0,
    )
    write_camera(camera_path, cal)

    from nest_clear.baseline.session import station_scales_um_per_px
    from nest_clear.flow.calibration import view_settings

    target_xy = (90.0, 60.0)
    true_offset = (10.0, -6.0)
    aligned_xyz = (target_xy[0] + true_offset[0], target_xy[1] + true_offset[1], -10.0)
    focus_xy = (aligned_xyz[0] - 0.1, aligned_xyz[1] + 0.1)
    ref_uv = (320.0, 960.0)
    scales_um = station_scales_um_per_px(view_settings())
    scale_front = 1000.0 / scales_um["front"]
    scale_side = 1000.0 / scales_um["side"]
    j_front = np.array([[scale_front, 0.0, 0.0], [0.0, 0.0, -scale_front]])
    j_side = np.array([[0.0, scale_side, 0.0], [0.0, 0.0, -scale_side]])

    def render_view(view, pose):
        d = np.asarray(pose, dtype=float) - np.asarray(aligned_xyz, dtype=float)
        J = j_front if view == "front" else j_side
        tool_uv = np.asarray(ref_uv, dtype=float) + J @ d
        img = _render_backlit_scene(tuple(tool_uv), ref_uv, size=(640, 1080), tilt_deg=0.0)
        # 开启预对焦时模拟 front 沿 Y 离焦，关闭时保持清晰
        if prefocus_enabled:
            defocus_mm = abs(pose[1] - focus_xy[1]) if view == "front" else abs(pose[0] - focus_xy[0])
            sigma = 0.2 + 2.2 * defocus_mm
            if sigma > 0.4:
                # 仅模糊针尖上半部分，保持标定锥清晰可识别
                split = int(ref_uv[1] - 25)
                img[:split, :] = cv2.GaussianBlur(img[:split, :], (0, 0), sigmaX=sigma, sigmaY=sigma)
        return img

    auto_cfg = replace(
        cfg.tool_calibration.auto_baseline,
        first_half_mm=1.0,
        first_step_mm=0.25,
        next_half_mm=0.3,
        next_step_mm=0.1,
        max_rounds=2,
        arrival_tol_mm=0.02,
    )
    cfg = replace(
        cfg,
        tool_calibration=replace(cfg.tool_calibration, directory=str(cal_dir), auto_baseline=auto_cfg),
        vision=replace(cfg.vision, calibration=str(camera_path)),
        tool_offset={
            **cfg.tool_offset,
            "settle_window_s": 0.001,
            "settle_samples": 2,
            "prefocus": {"enabled": prefocus_enabled},
        },
    )

    events = EventRecorder(tmp_path, run=True)
    board = WorldBoard()
    plc = _MockPLC()
    calib_cam = _MockCalibCamera(plc, render_view)
    worker = ToolOffsetWorker()
    clock = BTClock(board)
    for w in (plc, calib_cam, worker):
        clock.attach_worker(w)

    batch = build_batch(board, cfg, [], RequestTracker(0), events, calibration=cal, calibration_path=camera_path)
    handle = clock.submit(batch)

    def until(predicate, timeout=20.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            clock.tick_once()
            assert handle.result is None
            if predicate():
                return
            time.sleep(0.001)
        raise AssertionError("等待超时")

    task_seq = 0

    def send_req(func, tool_id=1):
        nonlocal task_seq
        task_seq += 1
        plc.request = (task_seq, func, tool_id)
        until(lambda: task_seq in plc.replies)
        return plc.replies[task_seq]

    try:
        # 直接构造 90 三角定位已完成等待 100/110 的会话状态，专注测试对刀相机阶段
        from nest_clear import calibration_chain
        now = events.clock()
        batch.blackboard.write("mode", Mode.TOOL_OFFSET, "test")
        batch.blackboard.write("tooloffset_session", {
            "phase": "wait_tool_start",
            "cone_depth_mode": False,
            "tool": None,
            "plc_tool_id": 1,
            "path": cal_dir / "tool_offset.yaml",
            "hash": calibration_chain.camera_digest(camera_path),
            "shots": 0,
            "commands": [],
            "abort_requested": False,
            "start_time": now.isoformat(),
            "directory": now.strftime("%Y%m%d_%H%M%S_%f"),
            "requests": [],
            "replies": [],
            "tri_session": None,
            "triangulation_state": {
                "target_xy": list(target_xy),
                "xyz": [target_xy[0], target_xy[1], -10.0],
                "max_residual_mm": 0.01,
                "views": [],
            },
            "cone_focus_session": None,
            "cone_focus_state": None,
            "cone_approach_session": None,
            "cone_approach_state": None,
            "cone_approach_fit": None,
            "cone_approach_stops": None,
            "cone_summary": None,
            "cone_warnings": [],
            "z_cone_cam": None,
            "target_exposure_us": 10000.0,
            "initial_exposure_us": None,
            "initial_exposure_auto": None,
            "exposure_changed": False,
            "exposure_restored": False,
            "exposure_restore_error": None,
            "current_exposure_us": None,
            "align_session": None,
            "alignment_state": None,
            "prefocus_enabled": prefocus_enabled,
            "prefocus_session": None,
            "prefocus_state": None,
            "prefocus_record": None,
            "prefocus_done": False,
            "triangulation_record": None,
            "alignment_record": None,
            "p0": None,
            "p_final": None,
            "plc_final": None,
            "offset_xy": None,
            "old_offset_xy": None,
        }, "test")

        # 初始到达 P0：Y 偏离焦点 0.7mm，Z=-7.4（v≈622 vs 中心 540，偏离中心）
        p0_start = (aligned_xyz[0] - 0.1, focus_xy[1] - 0.7, -7.4)
        plc.actual = p0_start

        first_reply_coords = None
        seen_phases = []
        for _ in range(80):
            func, coords = send_req(100, 1)
            seen_phases.append(events.status.data.get("tooloffset", {}).get("phase"))
            if func == 111:
                break
            assert func == 100, events.status.data.get("tooloffset")
            nxt = coords["calibration1_xyz"]
            if first_reply_coords is None:
                first_reply_coords = nxt
            plc.actual = tuple(float(np.float32(v)) for v in nxt)
        assert func == 111

        func130, _ = send_req(130, 1)
        assert func130 == 130

        off = load_offset(cal_dir / "tool_offset.yaml", 1)
        assert off == pytest.approx(true_offset, abs=0.05)

        rec_path, = (events.run_directory / "tooloffset").glob("*/session_record.json")
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if not prefocus_enabled:
            # 6a：预对焦关闭时直接进入探测，第一步即 P0 + (probe_step_xy, 0, 0)
            assert rec["prefocus"] is None
            assert first_reply_coords == pytest.approx(
                (p0_start[0] + cfg.tool_offset["align"]["probe_step_xy_mm"], p0_start[1], p0_start[2]),
                abs=1e-4,
            )
            assert "prefocus" not in seen_phases and "z_center" not in seen_phases
        else:
            # 6b：预对焦开启时记录了预对焦步骤（清晰度、accepted、移动目标）且包含预对焦/Z 居中阶段
            assert rec["prefocus"] is not None
            assert rec["prefocus"]["skipped_initial_xy"] is False
            assert len(rec["prefocus"]["steps"]) >= 3
            assert any(step["stage"] == "预对焦" for step in rec["prefocus"]["steps"])
            for step in rec["prefocus"]["steps"]:
                assert "accepted" in step and "views" in step and "target_xyz" in step
            assert "prefocus" in seen_phases
            # 预对焦完成后的位置成为 ToolAlignmentSession 的 P0
            assert rec["p0_xyz_mm"] == pytest.approx(rec["prefocus"]["final_xyz"], abs=1e-4)
    finally:
        clock.shutdown()
