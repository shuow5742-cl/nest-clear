"""T124 标定尖下针标定模式仿真测试：模式开关、90 清晰度扫描、100/110 Z 逼近三点外推、130 汇总与 UI 契约。"""
from __future__ import annotations

import ast
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock

from nest_clear.cone_depth_mode import (
    clear_stale_session,
    end_session,
    may_change_mode,
    read_mode,
    session_active,
    start_session,
    write_mode,
)
from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.paths import live_image_file
from nest_clear.record.events import EventRecorder
from nest_clear.tooloffset.cone_depth import (
    ConeApproachSession,
    ConeDepthConfig,
    ConeFocusScanSession,
    OUT_OF_RANGE_MSG,
    compute_pick_z_summary,
    cone_roi_metrics,
    fit_cone_focus_curve,
    fit_contact_z,
)
from nest_clear.tooltip.store import initialize_tools
from nest_clear.vision.geometry import Calibration
from nest_clear.workers.tooloffset import ToolOffsetWorker


# ---------------------------------------------------------------------------
# 1. 模式开关持久化与互斥
# ---------------------------------------------------------------------------

def test_cone_depth_mode_persistence_and_locking(tmp_path):
    assert read_mode(tmp_path) is False
    write_mode(tmp_path, True)
    assert read_mode(tmp_path) is True
    assert json.loads((tmp_path / "state" / "cone_depth_mode.json").read_text(encoding="utf-8")) == {"enabled": True}

    write_mode(tmp_path, False)
    assert read_mode(tmp_path) is False

    (tmp_path / "state" / "cone_depth_mode.json").write_text('{"enabled": "bad"}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_mode(tmp_path)

    write_mode(tmp_path, True)
    sup_idle = {"pid": 100, "child_pid": 200, "child_state": "运行"}
    assert may_change_mode(sup_idle, {"mode": "空闲"}, active_session=False) is True
    assert may_change_mode(sup_idle, {"mode": "空闲"}, active_session=True) is False
    assert may_change_mode(sup_idle, {"mode": "工具偏移标定中"}, active_session=False) is False
    assert may_change_mode({}, {"mode": "空闲"}, active_session=False) is False

    enabled = start_session(tmp_path)
    assert enabled is True
    import os
    assert session_active(tmp_path, os.getpid()) is True
    assert session_active(tmp_path, os.getpid() + 1) is False
    end_session(tmp_path)
    assert session_active(tmp_path, os.getpid()) is False

    (tmp_path / "state" / "cone_depth_session.pid").write_text("999999", encoding="ascii")
    clear_stale_session(tmp_path)
    assert not (tmp_path / "state" / "cone_depth_session.pid").exists()


# ---------------------------------------------------------------------------
# 2. 锥尖 ROI 清晰度指标（Tenengrad + ERF）与饱和像素剔除
# ---------------------------------------------------------------------------

def _synth_cone_roi_image(
    z_mm: float,
    z_peak_mm: float,
    *,
    size: int = 320,
    center: tuple[float, float] = (160.0, 160.0),
    sigma0: float = 0.85,
    k_blur: float = 2.2,
    add_saturation: bool = True,
) -> np.ndarray:
    """合成带同心锐利边缘与可选饱和高光斑的锥尖图，模糊度随 |z - z_peak| 按双曲线变化。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot(xx - center[0], yy - center[1])
    base = np.full((size, size), 185.0, dtype=np.float32)
    # 中心暗锥与同心环边缘，提供丰富高对比度边缘
    base[r < 42.0] = 65.0
    base[(r >= 24.0) & (r < 32.0)] = 165.0
    base[r < 14.0] = 45.0
    sigma = math.sqrt(sigma0 * sigma0 + (k_blur * (z_mm - z_peak_mm)) ** 2)
    blurred = cv2.GaussianBlur(base, (0, 0), sigmaX=sigma, sigmaY=sigma)
    img = np.clip(np.round(blurred), 0, 240).astype(np.uint8)
    if add_saturation:
        # 在 ROI 内加入一小块 >=250 的高光饱和区，验证剔除饱和后仍能准确定位峰位
        cv2.circle(img, (int(center[0] + 35), int(center[1] - 35)), 6, 255, -1)
    return img


def test_cone_roi_metrics_excludes_saturation_and_finds_peak():
    z_true = -18.37
    zs = np.linspace(z_true - 0.6, z_true + 0.6, 25)
    rows = []
    for z in zs:
        img = _synth_cone_roi_image(float(z), z_true, add_saturation=True)
        m = cone_roi_metrics(img, (160.0, 160.0), radius_px=60, saturation_level=250)
        assert m["saturated_fraction"] > 0.0
        assert m["erf_width_px"] is not None
        assert m["tenengrad"] > 0.0
        rows.append({"z_actual": float(z), "frame_cv": 0.0, **m})

    fit = fit_cone_focus_curve(rows, config=ConeDepthConfig(), scan_rows=rows)
    assert fit["ok"] is True
    assert abs(fit["z_cone_cam"] - z_true) <= 0.03
    assert fit["erf"]["z_peak"] is not None and abs(fit["erf"]["z_peak"] - z_true) <= 0.03
    assert fit["tenengrad"]["z_peak"] is not None and abs(fit["tenengrad"]["z_peak"] - z_true) <= 0.05
    assert fit["primary_metric"] == "tenengrad"
    assert fit["erf"]["usage"] == "仅参考"


def test_cone_focus_curve_boundary_and_flat_reject():
    rows_boundary = [
        {"z_actual": float(z), "tenengrad": 1 - 0.9 * (z + 41.76)**2, "frame_cv": 0.0}
        for z in np.linspace(-42.0, -41.0, 21)
    ]
    fit_b = fit_cone_focus_curve(rows_boundary, config=ConeDepthConfig(), scan_rows=rows_boundary)
    assert fit_b["ok"] is False
    assert "距 Z 边界不足" in fit_b["reason"]

    rows_flat = [
        {"z_actual": float(z), "tenengrad": 0.10 + 0.001 * math.exp(-((z + 10.0)**2)), "frame_cv": 0.0}
        for z in np.linspace(-10.6, -9.4, 21)
    ]
    fit_f = fit_cone_focus_curve(rows_flat, config=ConeDepthConfig(), scan_rows=rows_flat)
    assert fit_f["ok"] is False
    assert "两端未各下降" in fit_f["reason"]


# ---------------------------------------------------------------------------
# 3. 100/110 Z 逼近三点外推精度（比例尺误差 5% + 像素噪声 0.3px → 误差 <= 0.01mm）与防撞 >= 0.15mm
# ---------------------------------------------------------------------------

def test_cone_approach_extrapolation_accuracy_and_safety():
    rng = np.random.default_rng(20261201)
    true_scale_um = 15.2  # 真实 15.2 um/px → 65.7895 px/mm
    true_px_per_mm = 1000.0 / true_scale_um
    # 标定比例尺与雅可比存在 5% 误差
    err_px_per_mm = true_px_per_mm * 1.05
    j_front = np.array([[err_px_per_mm, 0.0, 0.0], [0.0, 0.0, -err_px_per_mm]], dtype=float)
    j_side = np.array([[0.0, err_px_per_mm, 0.0], [0.0, 0.0, -err_px_per_mm]], dtype=float)
    jacs = {"front": j_front, "side": j_side}
    scales_um = {"front": true_scale_um / 1.05, "side": true_scale_um / 1.05}

    z_touch_true = -25.432
    ref_uv = {"front": (960.0, 720.0), "side": (960.0, 720.0)}

    errors = []
    for _ in range(25):
        sess = ConeApproachSession(1, jacs, ConeDepthConfig(), scales_um_per_px=scales_um)
        cur_xyz = (120.0, 60.0, z_touch_true + 1.8)
        for _step in range(50):
            true_gap = cur_xyz[2] - z_touch_true
            # 模拟 5 帧中位数：每帧噪声 0.3px（中位数噪声约 0.3 / sqrt(5) * 1.25）
            tool_uv = {}
            for view in ("front", "side"):
                v_frames = ref_uv[view][1] - true_gap * true_px_per_mm + rng.normal(0.0, 0.3, size=5)
                u_frames = ref_uv[view][0] + rng.normal(0.0, 0.3, size=5)
                tool_uv[view] = (float(np.median(u_frames)), float(np.median(v_frames)))
            dec = sess.step(cur_xyz, tool_uv, ref_uv)
            if dec["status"] == "move":
                # 所有下发步预测保守间隙必须 >= 0.15mm
                assert dec["predicted_gap_mm"] >= 0.15 - 1e-9
                dz = abs(dec["target"][2] - cur_xyz[2])
                assert dz <= 0.5 + 1e-9
                if dec["current_gap_mm"] <= 1.0:
                    assert dz <= 0.1 + 1e-9
                cur_xyz = tuple(dec["target"])
            else:
                assert dec["status"] == "done"
                break
        assert sess.fit is not None
        assert len(sess.stops) == 3
        errors.append(abs(sess.fit["z_touch_mm"] - z_touch_true))

    assert max(errors) <= 0.01, f"最大 Z_touch 误差 {max(errors):.5f} mm 超过 0.01 mm"


def test_cone_approach_never_commands_below_015_floor():
    px_per_mm = 1000.0 / 15.2
    jacs = {
        "front": np.array([[px_per_mm, 0.0, 0.0], [0.0, 0.0, -px_per_mm]], dtype=float),
        "side": np.array([[0.0, px_per_mm, 0.0], [0.0, 0.0, -px_per_mm]], dtype=float),
    }
    z_touch_true = -20.0
    ref_uv = {"front": (960.0, 720.0), "side": (960.0, 720.0)}
    # 设置目标停稳点包含 0.10mm（低于安全底线 0.15mm），验证绝不下发预测保守间隙 < 0.15mm 的步
    cfg = ConeDepthConfig(approach_target_gaps_mm=(0.6, 0.4, 0.10), min_safe_predicted_gap_mm=0.15)
    sess = ConeApproachSession(1, jacs, cfg)
    cur_xyz = (120.0, 60.0, z_touch_true + 0.70)
    for _ in range(30):
        gap = cur_xyz[2] - z_touch_true
        tool_uv = {v: (ref_uv[v][0], ref_uv[v][1] - gap * px_per_mm) for v in ("front", "side")}
        dec = sess.step(cur_xyz, tool_uv, ref_uv)
        if dec["status"] == "move":
            assert dec["predicted_gap_mm"] >= 0.15 - 1e-9
            cur_xyz = tuple(dec["target"])
        else:
            assert dec["status"] == "done"
            break
    assert sess.fit is not None
    assert abs(sess.fit["z_touch_mm"] - z_touch_true) <= 0.005


# ---------------------------------------------------------------------------
# 4. 160 plane.json 汇总公式与符号验证
# ---------------------------------------------------------------------------

def test_compute_pick_z_summary_with_160_plane(tmp_path):
    plane_dir = tmp_path / "2026-12-01" / "depthcal" / "120000_000000_1"
    plane_dir.mkdir(parents=True)
    plane_doc = {
        "final": {"a": 0.001, "b": -0.0005, "c": -6.0, "surface_type": "charuco"},
        "target_type": "charuco",
        "board_thickness_mm": 3.15,
    }
    (plane_dir / "plane.json").write_text(json.dumps(plane_doc), encoding="utf-8")

    cfg = load_config("config/nest_clear.yaml")
    summary = compute_pick_z_summary(-18.0, -25.0, tmp_path, scan_cfg=cfg.scan)
    assert summary["available"] is True
    assert summary["production_written"] is False
    assert summary["board_thickness_mm"] == pytest.approx(3.15)
    assert summary["board_thickness_sign"] == -1.0
    assert len(summary["points"]) == 5  # 四角 + 中心
    for pt in summary["points"]:
        z_board = 0.001 * pt["x_mm"] - 0.0005 * pt["y_mm"] - 6.0
        z_tray = z_board - 3.15
        z_pick = -25.0 + (z_tray - (-18.0))
        assert pt["z_board_mm"] == pytest.approx(z_board, abs=1e-4)
        assert pt["z_tray_mm"] == pytest.approx(z_tray, abs=1e-4)
        assert pt["z_pick_mm"] == pytest.approx(z_pick, abs=1e-4)


# ---------------------------------------------------------------------------
# 5. 端到端行为树协议流仿真（90→91→100→111→130、边界失败回 99、100/110 致命错误回 131、关闭模式行为不变）
# ---------------------------------------------------------------------------

class FakePLC(AsyncRequestWorker):
    name = "plc"

    def __init__(self, start_xyz=(130.0, 70.0, -18.0)):
        super().__init__()
        self.request = (0, 0, None)
        self.actual = tuple(start_xyz)
        self.replies = {}
        self.diagnostic = None
        self.transient = iter(())

    def jitter_on_arrival(self):
        x, y, z = self.actual
        self.transient = iter(((x, y, z + .3), (x, y, z - .06), (x, y, z + .06)))

    def execute(self, payload):
        op = payload["operation"]
        if op == "request":
            return (*self.request, None)
        if op == "actual":
            return next(self.transient, self.actual)
        if op == "reply":
            self.replies[payload["task_id"]] = (payload["func"], payload["coordinates"])
            self.diagnostic = payload["diagnostic"]


class FakeMainCam(AsyncRequestWorker):
    name = "camera"

    def __init__(self, plc, *, z_peak_mm=-18.35, cone_world_xy=(131.5, 69.0)):
        super().__init__()
        self.plc = plc
        self.z_peak_mm = z_peak_mm
        self.cone_world_xy = cone_world_xy
        self.exposure_us = 6000.0
        self.exposure_auto = "Off"
        self.restored = False

    def execute(self, payload):
        op = payload.get("operation")
        if op == "get_exposure_state":
            return None, {"exposure_us": self.exposure_us, "exposure_auto": self.exposure_auto}
        if op == "set_exposure":
            self.exposure_us = float(payload["exposure_us"])
            return None, {"exposure_us": self.exposure_us, "exposure_auto": "Off"}
        if op == "restore_exposure_state":
            self.exposure_us = float(payload["exposure_us"])
            self.exposure_auto = payload.get("exposure_auto", "Off")
            self.restored = True
            return None, {"exposure_us": self.exposure_us, "exposure_auto": self.exposure_auto}
        # 合成清晰度随 Z 变化的锥尖图像
        z = self.plc.actual[2]
        # 按简化针孔投影把锥尖投影到画面
        u = 200.0 + 20.0 * (self.cone_world_xy[0] - self.plc.actual[0]) + 9.0 * (z - self.z_peak_mm)
        v = 200.0 - 20.0 * (self.cone_world_xy[1] - self.plc.actual[1])
        img = _synth_cone_roi_image(z, self.z_peak_mm, size=400, center=(u, v), add_saturation=True)
        return img, {"exposure_us": self.exposure_us}


class FakeCalibCam(AsyncRequestWorker):
    name = "calib_camera"

    def __init__(self, plc):
        super().__init__()
        self.plc = plc

    def execute(self, payload):
        blank = np.full((100, 100), 200, np.uint8)
        return SimpleNamespace(
            frames={"front": [blank] * 5, "side": [blank] * 5},
            capture_times={"front": [0.0] * 5, "side": [0.0] * 5},
        )


class StubToolOffsetWorker(ToolOffsetWorker):
    """复写真实 ConeFocus/ConeApproach 计算，仅跳过复杂实拍同心纹/三叉检测器直接按物理模型给出像素坐标。"""

    def __init__(self, *, cone_world_xy=(131.5, 69.0), z_touch_true=-25.40, align_target_xy=(130.2, 70.1), fail_detect_tool=False):
        super().__init__()
        self.cone_world_xy = cone_world_xy
        self.z_touch_true = z_touch_true
        self.align_target_xy = align_target_xy
        self.fail_detect_tool = fail_detect_tool
        self.first_detection = None

    @staticmethod
    def _synth_tip_uv(image):
        ys, xs = np.nonzero(image < 120)
        return (float(np.mean(xs)), float(np.mean(ys))) if len(xs) else None

    def _track_cone_tip(self, detector, image, predicted_uv, search_px, *, rings):
        uv = self._synth_tip_uv(image)
        return uv if uv is not None and math.dist(uv, predicted_uv) <= search_px else None

    def _execute_triangulate_shot(self, payload):
        if payload.get("subdir") == "conedepth":
            images = [item[0] if isinstance(item, tuple) else item for item in payload["frames"]]
            h, w = images[0].shape[:2]
            # 直接从图像暗锥质心估锥尖像素（与 FakeMainCam 投影一致）
            gray = images[0]
            uv, size = self.first_detection or (self._synth_tip_uv(gray), (w, h))
            return {
                "ok": uv is not None,
                "reason": "",
                "backend": "rings",
                "uv": uv,
                "std_uv": (0.05, 0.05),
                "quality": 0.95,
                "image_mean": float(np.mean(gray)),
                "frame_count": len(images),
                "success_count": len(images),
                "frames": [],
                "raw_paths": [None] * len(images),
                "raw_path": None,
                "overlay_path": None,
                "overlay_frame": 1,
                "size": size,
            }
        return super()._execute_triangulate_shot(payload)

    def _dual_points(self, actual, scales_um_per_px):
        ref = {"front": (960.0, 720.0), "side": (960.0, 720.0)}
        dx = actual[0] - self.align_target_xy[0]
        dy = actual[1] - self.align_target_xy[1]
        gap = actual[2] - self.z_touch_true
        tool = {}
        for view, delta in (("front", dx), ("side", dy)):
            px_per_mm = 1000.0 / scales_um_per_px[view]
            tool[view] = (ref[view][0] + delta * px_per_mm, ref[view][1] - gap * px_per_mm)
        return tool, ref

    def _execute_align_step(self, payload):
        if not payload.get("cone_depth_mode"):
            return super()._execute_align_step(payload)
        if self.fail_detect_tool:
            return {"ok": False, "reason": "正面相机未识别到工具尖", "warnings": [], "tool_points": {}, "ref_points": {}, "raw_paths": {}, "overlay_paths": {}, "decision": None, "per_view_delta": {}, "per_view_gap": {}}
        actual = tuple(float(v) for v in payload["actual"])
        session = payload["align_session"]
        tool_pts, ref_pts = self._dual_points(actual, session.scales_um_per_px)
        decision = session.step(actual, tool_pts, ref_pts)
        return {
            "ok": True,
            "reason": "",
            "warnings": [],
            "tool_points": {k: list(v) for k, v in tool_pts.items()},
            "ref_points": {k: list(v) for k, v in ref_pts.items()},
            "raw_paths": {},
            "overlay_paths": {},
            "decision": decision,
            "per_view_delta": {},
            "per_view_gap": {},
        }

    def _execute_cone_approach_step(self, payload):
        if self.fail_detect_tool:
            return {"ok": False, "reason": "侧面相机未识别到标定尖", "warnings": [], "tool_points": {}, "ref_points": {}, "raw_paths": {}, "overlay_paths": {}, "decision": None, "per_view_gap": {}, "camera_drift": None}
        actual = tuple(float(v) for v in payload["actual"])
        tool_pts, ref_pts = self._dual_points(actual, payload["approach_session"].scales_um_per_px)
        decision = payload["approach_session"].step(actual, tool_pts, ref_pts)
        return {
            "ok": True,
            "reason": "",
            "warnings": [],
            "tool_points": {k: list(v) for k, v in tool_pts.items()},
            "ref_points": {k: list(v) for k, v in ref_pts.items()},
            "raw_paths": {},
            "overlay_paths": {},
            "decision": decision,
            "per_view_gap": {},
            "camera_drift": None,
        }


def _make_e2e_rig(tmp_path, *, z_peak_mm=-18.35, start_xyz=(130.0, 70.0, -18.0), z_touch_true=-25.40,
                  cone_enabled=True, fail_detect_tool=False, focus_config=None):
    cfg = load_config("config/nest_clear.yaml")
    cal_dir = tmp_path / "calibration"
    cal_dir.mkdir(parents=True)
    initialize_tools(cal_dir / "tools.yaml")
    camera_path = cal_dir / "camera.yaml"
    camera_path.write_text("test", encoding="utf-8")

    # 写 160 plane.json 供汇总验证
    plane_dir = tmp_path / "2026-12-01" / "depthcal" / "120000_000000_1"
    plane_dir.mkdir(parents=True)
    (plane_dir / "plane.json").write_text(json.dumps({
        "final": {"a": 0.001, "b": -0.0005, "c": -6.0, "surface_type": "charuco"},
        "target_type": "charuco",
        "board_thickness_mm": 3.15,
    }), encoding="utf-8")

    write_mode(tmp_path, cone_enabled)
    cfg = replace(
        cfg,
        record_directory=str(tmp_path),
        tools=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        tool_calibration=replace(cfg.tool_calibration, directory=str(cal_dir)),
        tool_offset={
            **cfg.tool_offset,
            "settle_window_s": 0.001,
            "cone_depth": {
                **cfg.tool_offset["cone_depth"],
                "fine_half_range_mm": 0.4,
                "fine_step_mm": 0.05,
                "frames_per_step": 2,
                **(focus_config or {}),
            },
        },
    )
    cal = Calibration(
        np.array([[2000.0, 0.0, 200.0], [0.0, 2000.0, 200.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        np.diag([1.0, -1.0, -1.0]),
        np.zeros(3),
        -118.0,
        placeholder=False,
    )
    events = EventRecorder(tmp_path, run=True)
    board = WorldBoard()
    plc = FakePLC(start_xyz=start_xyz)
    cam = FakeMainCam(plc, z_peak_mm=z_peak_mm)
    events.main_camera = cam
    calib_cam = FakeCalibCam(plc)
    worker = StubToolOffsetWorker(z_touch_true=z_touch_true, fail_detect_tool=fail_detect_tool)
    clock = BTClock(board)
    for w in (plc, cam, calib_cam, worker):
        clock.attach_worker(w)
    batch = build_batch(board, cfg, [], RequestTracker(0), events, calibration=cal, calibration_path=camera_path)
    handle = clock.submit(batch)

    task_counter = [0]

    def request(code, tool_id=1):
        task_counter[0] += 1
        tid = task_counter[0]
        plc.request = (tid, code, tool_id)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            clock.tick_once()
            assert handle.result is None
            if tid in plc.replies:
                return plc.replies[tid]
            time.sleep(0.001)
        raise AssertionError(f"等待请求 {code} 超时")

    return SimpleNamespace(plc=plc, cam=cam, worker=worker, batch=batch, events=events, request=request, clock=clock, cal_dir=cal_dir, root=tmp_path)


@pytest.mark.parametrize("uv", [(2016.0, 2126.5), (2016.0, 2936.0), None])
def test_e2e_cone_depth_first_90_at_field_pose(tmp_path, uv):
    actual = (-26.000, 199.932, -41.369)
    rig = _make_e2e_rig(tmp_path, start_xyz=actual, z_peak_mm=-36.0)
    rig.worker.first_detection = (uv, (4024, 3036))
    if uv == (2016.0, 2126.5):
        def capture_field_frame(payload, execute=rig.cam.execute):
            image, meta = execute(payload)
            if image is not None:
                image = np.pad(_synth_cone_roi_image(actual[2], -36.0, center=(200, 200)),
                               ((1926, 790), (1816, 1888)), constant_values=185)
            return image, meta

        rig.cam.execute = capture_field_frame
    rig.events.status.data["tooloffset"]["failure_code"] = "PREVIOUS-FAILURE"
    try:
        reply_func, coords = rig.request(90)
        if uv == (2016.0, 2126.5):
            assert reply_func == 90
            assert coords["scan_xyz"] == pytest.approx((*actual[:2], -40.869))
            sess = rig.batch.blackboard.read("tooloffset_session")["cone_focus_session"]
            assert sess.phase == "search"
            assert sess.roi_center_uv == pytest.approx(uv, abs=0.6)
            assert "failure_code" not in rig.events.status.data["tooloffset"]
        else:
            assert reply_func == 99
            assert "scan_xyz" not in coords
            assert rig.plc.diagnostic["reason_code"] == "CONEDEPTH-CONE-DETECT"
            if uv is not None:
                assert "锥尖靠近画面边缘，请调整 PLC 90 拍照位置" in rig.plc.diagnostic["what"]
            assert rig.cam.restored is True
    finally:
        rig.clock.shutdown()


@pytest.mark.parametrize(
    ("axis", "value", "error_code"),
    [(0, 130.002, "CONEDEPTH-XY-GUARD"), (2, -42.001, "CONEDEPTH-Z-LIMIT")],
)
def test_e2e_cone_depth_scan_guard_replies_99(tmp_path, monkeypatch, axis, value, error_code):
    original = ConeFocusScanSession.add_scan_sample

    def corrupt_target(session, *args, **kwargs):
        result = original(session, *args, **kwargs)
        target = list(session.target_pose)
        target[axis] = value
        session.target_pose = tuple(target)
        return result

    monkeypatch.setattr(ConeFocusScanSession, "add_scan_sample", corrupt_target)
    rig = _make_e2e_rig(tmp_path)
    try:
        reply_func, coords = rig.request(90)
        assert reply_func == 99
        assert "scan_xyz" not in coords
        assert rig.plc.diagnostic["reason_code"] == error_code
        assert rig.cam.restored is True
    finally:
        rig.clock.shutdown()


def test_cone_focus_tracks_each_frame_and_reuses_last_center_on_miss(tmp_path, monkeypatch):
    cfg = load_config("config/nest_clear.yaml")
    assert cfg.tool_offset["cone_depth"]["track_search_px"] == 80
    cfg.tool_offset["cone_depth"]["track_search_px"] = 30
    ctx = SimpleNamespace(config=cfg, events=EventRecorder(tmp_path, run=True))
    worker = ToolOffsetWorker()
    # 第三帧有候选，但距第二帧更新后的中心超过配置半径。第四帧没有候选。
    points = iter(((260.0, 250.0), (280.0, 250.0), (311.0, 250.0), None))
    rois = []

    def detect(image, *, roi):
        rois.append(roi)
        point = next(points)
        return SimpleNamespace(focused=point is not None, point_uv=point)

    detector = SimpleNamespace(config=SimpleNamespace(crop_half_px=190), detect=detect)
    monkeypatch.setattr(worker, "_make_ref_tip_top_detector", lambda cfg: detector)
    frames = [_synth_cone_roi_image(-18.0, -18.0, size=600, center=uv) for uv in
              ((260.0, 250.0), (280.0, 250.0), (311.0, 250.0), (280.0, 250.0))]
    payload = {
        "context": ctx, "session": {"directory": "scan"}, "center_uv": (250.0, 250.0),
        "z_actual": -18.0, "step_index": 1,
    }
    tracked = worker._execute_cone_focus_shot({**payload, "frames": frames[:2]})
    assert tracked["roi_center_uv"] == (280.0, 250.0)
    assert tracked["track_ok"] is True
    assert [frame["roi_box"][0] for frame in tracked["metrics"]["per_frame"]] == [200, 220]
    lost = worker._execute_cone_focus_shot({
        **payload, "center_uv": tracked["roi_center_uv"], "frames": frames[2:], "step_index": 2,
    })
    assert lost["roi_center_uv"] == tracked["roi_center_uv"]
    assert lost["track_ok"] is False
    assert [frame["roi_box"][0] for frame in lost["metrics"]["per_frame"]] == [220, 220]
    assert [roi[0] for roi in rois] == [30, 40, 60, 60]


@pytest.mark.usefixtures('legacy_station_scales')
@pytest.mark.parametrize('unstable_final', [False, True])
def test_e2e_cone_depth_full_protocol_90_100_130(tmp_path, monkeypatch, unstable_final):
    from nest_clear.flow import tool_offset

    writes = []
    original_write_live = tool_offset.write_live

    def track_live(root, name, image):
        writes.append((root, name, image.shape))
        return original_write_live(root, name, image)

    monkeypatch.setattr(tool_offset, 'write_live', track_live)
    rig = _make_e2e_rig(tmp_path, z_peak_mm=-18.35, start_xyz=(130.0, 70.0, -18.0), z_touch_true=-25.40, cone_enabled=True)
    try:
        tools_before = (rig.cal_dir / "tools.yaml").read_text(encoding="utf-8")
        track_tip = rig.worker._track_cone_tip
        misses = iter((True, True))

        def miss_first_scan_point(*args, **kwargs):
            return None if next(misses, False) else track_tip(*args, **kwargs)

        monkeypatch.setattr(rig.worker, "_track_cone_tip", miss_first_scan_point)

        # 阶段 1：90 识别后搜峰、中扫、细扫 → 91
        rig.plc.jitter_on_arrival()
        reply_func, coords = rig.request(90, 1)
        assert reply_func == 90
        live_curve = live_image_file(rig.events.directory, 'tooloffset_cone_curve')
        first_curve = cv2.imread(str(live_curve))
        assert first_curve.shape == (600, 1600, 3)
        assert coords["scan_xyz"] == (130.0, 70.0, -17.5)
        focus = rig.batch.blackboard.read("tooloffset_session")["cone_focus_session"]
        initial_roi = focus.roi_center_uv
        rig.plc.actual = (130.02, 70.0, coords["scan_xyz"][2])

        for _ in range(80):
            reply_func, coords = rig.request(90, 1)
            if reply_func == 91:
                break
            assert reply_func == 90
            assert coords["scan_xyz"][:2] == (130.0, 70.0)
            assert -42.0 <= coords["scan_xyz"][2] <= 0.0
            rig.plc.actual = tuple(coords["scan_xyz"])
        assert reply_func == 91
        assert rig.cam.restored is True
        sdir = next((rig.events.run_directory / "conedepth").iterdir())
        focus = json.loads((sdir / "focus_fit.json").read_text(encoding="utf-8"))
        focus_writes = 1 + focus["search_count"] + focus["medium_count"] + focus["fine_count"]
        assert len(writes) == focus_writes
        assert cv2.imread(str(sdir / "focus_curve.png")).shape == (600, 1600, 3)

        # 阶段 2：100+40905=1 测姿（第四步改为 P0+4）+ XY 对准 + Z 逼近 → 111
        rig.plc.actual = (130.0, 70.0, -21.5)  # 初始间隙 3.9 mm，向下探测达不到 2.0 mm
        for step in range(60):
            rig.plc.jitter_on_arrival()
            reply_func, coords = rig.request(100, 1)
            assert reply_func in (100, 111), rig.events.status.data["tooloffset"]["message"]
            arrival = rig.batch.blackboard.read("tooloffset_session")["arrivals"][-1]
            assert arrival["actual"] == pytest.approx(rig.plc.actual)
            assert arrival["sample_count"] >= 9
            if reply_func == 111:
                break
            if step == 3:
                assert coords["calibration1_xyz"][2] == pytest.approx(-17.5)
                assert "抬 Z 探测再识别" in rig.events.status.data["tooloffset"]["message"]
            rig.plc.actual = tuple(coords["calibration1_xyz"])
        assert reply_func == 111
        assert cv2.imread(str(sdir / "approach_fit.png")).shape == (600, 1600, 3)
        assert not np.array_equal(cv2.imread(str(live_curve)), first_curve)

        # 阶段 3：130 核对 → 130
        rig.plc.jitter_on_arrival()
        if unstable_final:
            from itertools import cycle
            x, y, z = rig.plc.actual
            rig.plc.transient = cycle(((x, y, z - .06), (x, y, z + .06)))
        reply_func, _ = rig.request(130, 1)
        assert reply_func == (99 if unstable_final else 130)
        assert rig.batch.blackboard.read("mode") == Mode.IDLE

        # 验证结果文件完整且生产文件未被修改
        assert (rig.cal_dir / "tools.yaml").read_text(encoding="utf-8") == tools_before
        assert not (rig.cal_dir / "tool_offset.yaml").exists()
        if unstable_final:
            assert not (sdir / "result.json").exists()
            assert rig.plc.diagnostic["reason_code"] == "TOOLOFFSET-SETTLE"
            return

        conedepth_dirs = list((rig.events.run_directory / "conedepth").iterdir())
        assert len(conedepth_dirs) == 1
        sdir = conedepth_dirs[0]
        with (sdir / "focus_curve.csv").open(encoding="utf-8", newline="") as stream:
            curve = list(csv.DictReader(stream))
        assert {row["pass"] for row in curve} == {"search", "medium", "fine"}
        assert curve[0]["track_ok"] == "false"
        assert (float(curve[0]["roi_u"]), float(curve[0]["roi_v"])) == initial_roi
        assert {row["track_ok"] for row in curve[1:]} == {"true"}
        assert len({row["roi_u"] for row in curve}) > 1
        assert all(float(row["roi_v"]) == pytest.approx(220.0, abs=1.0) for row in curve)
        assert (sdir / "focus_fit.json").is_file()
        assert (sdir / "approach.json").is_file()
        assert (sdir / "result.json").is_file()
        assert (sdir / "session_record.json").is_file()

        result = json.loads((sdir / "result.json").read_text(encoding="utf-8"))
        assert result["tool"] == 1
        assert result["production_written"] is False
        assert result["plc_final_xyz_mm"] == pytest.approx(rig.plc.actual)
        assert abs(result["z_cone_cam_mm"] - (-18.35)) <= 0.03
        assert abs(result["z_touch_mm"] - (-25.40)) <= 0.01
        assert len(result["stops"]) == 3
        assert len(writes) == focus_writes + len(result["stops"])
        assert all(call == (rig.events.directory, 'tooloffset_cone_curve', (600, 1600, 3)) for call in writes)
        assert result["summary"]["available"] is True
        assert len(result["summary"]["points"]) == 5

        # 下一次 90 立即清空上一会话的逼近外推。
        assert rig.request(90, 1)[0] == 90
        assert np.array_equal(cv2.imread(str(live_curve))[:, 806:], first_curve[:, 806:])
    finally:
        rig.clock.shutdown()


def test_e2e_cone_depth_90_peak_at_boundary_fails_99(tmp_path):
    rig = _make_e2e_rig(tmp_path, z_peak_mm=-42.5, start_xyz=(130.0, 70.0, -40.8), cone_enabled=True)
    try:
        reply_func, coords = rig.request(90, 1)
        assert reply_func == 90
        rig.plc.actual = tuple(coords["scan_xyz"])
        for _ in range(40):
            reply_func, coords = rig.request(90, 1)
            if reply_func == 99:
                break
            assert reply_func == 90
            rig.plc.actual = tuple(coords["scan_xyz"])
        assert reply_func == 99
        assert OUT_OF_RANGE_MSG in rig.plc.diagnostic["what"]
        assert rig.cam.restored is True
        sdir = next((rig.events.run_directory / "conedepth").iterdir())
        assert (sdir / "focus_curve.csv").is_file()
        assert (sdir / "focus_fit.json").is_file()
        assert cv2.imread(str(sdir / "focus_curve.png")).shape == (600, 1600, 3)
        assert (sdir / "session_record.json").is_file()
    finally:
        rig.clock.shutdown()


@pytest.mark.usefixtures('legacy_station_scales')
@pytest.mark.parametrize("failure", ["detect", "z_limit", "unstable"])
def test_e2e_cone_depth_100_errors_reply_131(tmp_path, failure):
    from itertools import cycle

    rig = _make_e2e_rig(tmp_path, fail_detect_tool=failure == "detect")
    try:
        rf, coords = rig.request(90, 1)
        while rf == 90:
            rig.plc.actual = tuple(coords["scan_xyz"])
            rf, coords = rig.request(90, 1)
        assert rf == 91
        rig.plc.actual = (130.0, 70.0, -43.0 if failure == "z_limit" else -23.0)
        if failure == "unstable":
            x, y, z = rig.plc.actual
            rig.plc.transient = cycle(((x, y, z - .06), (x, y, z + .06)))
        rf, coords = rig.request(100, 1)
        assert (rf, coords) == (131, {"pc_tool_id": 1})
        if failure == "unstable":
            assert rig.plc.diagnostic["reason_code"] == "TOOLOFFSET-SETTLE"
            assert not list(rig.events.run_directory.rglob("approach.json"))
    finally:
        rig.clock.shutdown()


def test_mode_off_keeps_normal_triangulate_phase(tmp_path):
    rig = _make_e2e_rig(tmp_path, cone_enabled=False)
    try:
        rig.request(90, 1)
        state = rig.events.status.data["tooloffset"]
        assert state.get("cone_depth_mode") is False
        assert state.get("phase") != "cone_focus"
        assert not live_image_file(rig.events.directory, 'tooloffset_cone_curve').exists()
    finally:
        rig.clock.shutdown()


def test_cone_plot_error_does_not_change_90_reply(tmp_path, monkeypatch, caplog):
    from nest_clear.flow import tool_offset

    def fail_plot(*args, **kwargs):
        raise RuntimeError('test render failure')

    monkeypatch.setattr(tool_offset, 'render_cone_depth_plot', fail_plot)
    rig = _make_e2e_rig(tmp_path, cone_enabled=True)
    try:
        reply, coords = rig.request(90, 1)
        assert reply == 90 and 'scan_xyz' in coords
        assert '生成标定尖下针曲线图失败' in caplog.text
    finally:
        rig.clock.shutdown()


def test_cone_curve_saved_when_scan_interrupted(tmp_path):
    rig = _make_e2e_rig(tmp_path, cone_enabled=True)
    try:
        assert rig.request(90, 1)[0] == 90
        rig.events.abort_tooloffset('会话中断')
        assert rig.cam.restored is True
        sdir = next((rig.events.run_directory / 'conedepth').iterdir())
        assert cv2.imread(str(sdir / 'focus_curve.png')).shape == (600, 1600, 3)
    finally:
        rig.clock.shutdown()


# ---------------------------------------------------------------------------
# 6. UI 不依赖 cv2/numpy/yaml 与无头界面测试
# ---------------------------------------------------------------------------

def test_ui_and_cone_depth_mode_no_heavy_imports():
    forbidden = {"cv2", "numpy", "yaml"}
    paths = [
        Path("src/nest_clear/cone_depth_mode.py"),
        *(p for p in Path("src/nest_clear/ui").glob("*.py") if p.name != "demo.py"),
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{path} 导入了禁止模块 {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{path} 导入了禁止模块 {node.module}"


def test_ui_toggle_cone_depth_mode_and_summary_display(tmp_path):
    from nest_clear.ui import app as ui_app

    class DummyWidget:
        def __init__(self):
            self.props = {}
            self.visible = False

        def config(self, **kw):
            self.props.update(kw)

        def grid(self, *a, **kw):
            self.visible = True

        def grid_remove(self):
            self.visible = False

    from nest_clear.paths import main_status_file, supervisor_state_file
    sup_path = supervisor_state_file(tmp_path)
    sup_path.parent.mkdir(parents=True, exist_ok=True)
    sup_path.write_text(json.dumps({"pid": 1, "child_pid": 2, "child_state": "运行"}), encoding="utf-8")
    main_path = main_status_file(tmp_path)
    main_path.parent.mkdir(parents=True, exist_ok=True)
    main_path.write_text(json.dumps({"mode": "空闲"}), encoding="utf-8")

    ui = object.__new__(ui_app.App)
    ui.directory = tmp_path
    ui.root = DummyWidget()
    ui.offset_dialog = None
    ui.offset_pending = 0
    ui.offset_heading = DummyWidget()
    ui.offset_plc_id = DummyWidget()
    ui.offset_stage = DummyWidget()
    ui.offset_abort = DummyWidget()
    ui.offset_message = DummyWidget()
    ui.offset_failure_detail = DummyWidget()
    ui.offset_warning = DummyWidget()
    ui.offset_caution = DummyWidget()
    ui.offset_cone_summary = DummyWidget()
    ui.offset_tri_labels = [DummyWidget() for _ in range(6)]
    ui.offset_tri_pics = [DummyWidget() for _ in range(6)]
    ui.offset_tri_grid = SimpleNamespace(set=lambda v: None)
    ui.offset_align_grid = SimpleNamespace(set=lambda v: None)
    ui.offset_compare_grid = SimpleNamespace(set=lambda v: None)
    ui.refresh = lambda: None

    assert read_mode(tmp_path) is False
    ui.toggle_cone_depth_mode()
    assert read_mode(tmp_path) is True
    event_files = list(tmp_path.glob("*/events.jsonl"))
    assert event_files
    events = [json.loads(line) for line in event_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e.get("event") == "cone_depth_mode_change" and e.get("enabled") is True for e in events)

    ui.update_offset({
        "plc_tool_id": 1,
        "tooloffset": {
            "phase": "done",
            "tool": 1,
            "plc_tool_id": 1,
            "cone_depth_mode": True,
            "cone_depth": {
                "z_cone_cam_mm": -18.35,
                "focus": {"erf_z_peak": -18.35, "tenengrad_z_peak": -18.34},
                "approach_fit": {"z_touch_mm": -25.40, "z_touch_front_mm": -25.398, "z_touch_side_mm": -25.402, "view_diff_mm": 0.004},
                "summary": {"available": True, "points": [{"label": "中心", "z_pick_mm": -16.20}]},
            },
        },
    })
    assert ui.offset_cone_summary.visible is True
    assert "Z_cone_cam=-18.3500" in ui.offset_cone_summary.props["text"]
    assert "Z_touch=-25.4000" in ui.offset_cone_summary.props["text"]
    assert "中心:-16.200" in ui.offset_cone_summary.props["text"]
