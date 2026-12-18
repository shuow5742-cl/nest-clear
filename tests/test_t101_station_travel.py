"""T101 对刀站使用独立行程范围的回归测试。"""

from dataclasses import replace
import math
from pathlib import Path
import re
import threading
import time

import numpy as np
import pytest
import yaml

from calibration_fixtures import LEGACY_STATION_MM_PER_PX, seed_offset, with_chain, write_camera
from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import VIEWS
from nest_clear.camcal import CalibResult, save_calibration
from nest_clear.config import Scan, load_config
from nest_clear.flow.calibration import (
    CalibrationFailed,
    CheckPosition,
    ConfirmCalibration,
    PrepareCalibrationReply,
    StartCalibration,
)
from nest_clear.flow.modes import Mode
from nest_clear.flow.picking import calculate_pick_coords
from nest_clear.guard import GuardError, station_travel
from nest_clear.main import Application
from nest_clear.plan.scan_path import guard_position
from nest_clear.tooloffset.alignment import ToolAlignmentSession
from nest_clear.tooloffset.commands import send
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.store import initialize_tools, load_baseline, load_tools, save_baseline, save_tools
from nest_clear.vision.geometry import Calibration, scale_um_per_px
from sim.fake_plc import FakePLC

from autoweaver.motion_policy.nodes.node import Status

from test_auto_baseline import FocusPlanes, MemoryCamera, MemoryRegisters, physical_cone_rows, run_plc_search
from test_tooloffset_alignment import _oblique_main_cal, _render_backlit_scene, _render_cone_for_pose, _tilted_jacobians
from test_tooltip_change import Board, Events as TooltipEvents, capture as tooltip_capture, frame as tooltip_frame

ROOT = Path(__file__).resolve().parents[1]
STATION_ORIGIN = (-27.0, 200.0, -41.0)


def test_station_travel_helper_and_config_defaults(tmp_path: Path) -> None:
    config_path = ROOT / "config/nest_clear.yaml"
    cfg = load_config(config_path, require_tools=False)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    half = raw["tool_calibration"]["station_xy_half_mm"]
    z_max = raw["tool_calibration"].get("station_z_max_mm", 0.0)
    assert cfg.tool_calibration.station_xy_half_mm == half
    assert cfg.tool_calibration.station_z_max_mm == z_max
    assert cfg.travel == ((45.0, 170.0), (-42.0, 221.0), (-13.0, 0.0))

    x, y, z = STATION_ORIGIN
    bounds = station_travel(STATION_ORIGIN, xy_half=half, z_max=z_max)
    assert bounds == ((x - half, x + half), (y - half, y + half), (-math.inf, z_max))
    message = re.escape(_station_limit_message(half, z_max))

    guard_position(STATION_ORIGIN, bounds, "测试")
    guard_position((x - half, y + half, z_max), bounds, "测试边界")

    with pytest.raises(GuardError, match=rf"{message}：X="):
        guard_position((x - half - 0.1, y, z), bounds, "测试 X 越界")
    with pytest.raises(GuardError, match=rf"{message}：Y="):
        guard_position((x, y + half + 0.2, z), bounds, "测试 Y 越界")
    with pytest.raises(GuardError, match=rf"{message}：Z="):
        guard_position((x, y, z_max + 0.1), bounds, "测试 Z 上限越界")

    raw["tool_calibration"]["directory"] = str(tmp_path)
    raw["tool_calibration"]["station_xy_half_mm"] = 0.0
    p_bad = tmp_path / "bad_station.yaml"
    p_bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(GuardError, match="station_xy_half_mm"):
        load_config(p_bad, require_tools=False)


def _station_limit_message(half, z_max):
    return f"超出对刀站允许范围（起点 X0±{half:g}/Y0±{half:g}，Z≤{z_max:g}）"


class StationFocusPlanes(FocusPlanes):
    """把双路焦点和 Z 居中中心放到 STATION_ORIGIN 附近（Z=-41）。"""

    def __init__(self, origin=STATION_ORIGIN, angle=15):
        super().__init__(angle=angle, optimum=origin[:2], noise=0.0)
        self.origin = origin
        self.j = {
            "front": np.array([[74.0, 3.0, 2.0], [3.0, -1.0, 74.0]]),
            "side": np.array([[1.0, 74.0, -2.0], [-2.0, 3.0, 74.0]]),
        }

    def point(self, name, xyz, center):
        return np.array(center) + self.j[name] @ (np.asarray(xyz) - np.asarray(self.origin))


class StationGuardPlanes(StationFocusPlanes):
    def point(self, name, xyz, center):
        u, _ = super().point(name, xyz, center)
        scale = LEGACY_STATION_MM_PER_PX[name]
        return np.array((u, center[1] - (xyz[2] - self.origin[2]) / scale))


def _make_auto_loop(tmp_path: Path, monkeypatch, *, guard_mode: str = "required"):
    from autoweaver.motion_policy.world_board import WorldBoard
    from autoweaver.worker.clock import BTClock
    from nest_clear.baseline.auto_capture import FocusCapture
    from nest_clear.comm import load_contract
    from nest_clear.flow.batch import build_batch
    from nest_clear.flow.context import RequestTracker
    from nest_clear.record.events import EventRecorder
    from nest_clear.workers.plc import PlcWorker

    raw = load_config(ROOT / "config/nest_clear.yaml")
    init_dir = tmp_path / "cal"
    init_dir.mkdir(parents=True, exist_ok=True)
    initialize_tools(init_dir / "tools.yaml")
    for tool in (1, 2):
        (init_dir / f"tool{tool}_baseline.yaml").write_bytes(
            (ROOT / f"config/calibration/examples/tool{tool}_baseline.yaml").read_bytes()
        )
    automatic = replace(
        raw.tool_calibration.auto_baseline,
        arrival_window_s=0.0001,
        arrival_timeout_s=0.25,
        max_rounds=3,
        ref_cone_guard=guard_mode,
    )
    config = replace(
        raw,
        tool_calibration=replace(raw.tool_calibration, directory=str(init_dir), auto_baseline=automatic),
    )
    camera_path = write_camera(init_dir / 'camera.yaml')
    config = replace(config, vision=replace(config.vision, calibration=str(camera_path)))
    for tool in (1, 2):
        seed_offset(init_dir, camera_path, tool, config.tools[tool - 1])
    registers = MemoryRegisters()
    board = WorldBoard()
    clock = BTClock(board)
    events = EventRecorder(tmp_path / "runs", run=True)
    plc = PlcWorker(Handshake_from_registers(registers, events))
    camera = MemoryCamera(StationGuardPlanes(STATION_ORIGIN, 15))
    clock.attach_worker(plc)
    clock.attach_worker(camera)
    batch = build_batch(board, config, [(120.0, 40.0, -3.0)], RequestTracker(0), events)
    handle = clock.submit(batch)
    monkeypatch.setattr(FocusCapture, "measure", lambda self, images, xyz: images.sample)
    task = 0

    def send_request(func: int, position: tuple[float, float, float], tool_id: int = 3) -> int:
        nonlocal task
        task += 1
        registers.write_real32_block(40911, position)
        registers.writes.clear()
        registers.words.update({40903: task, 40904: func, 40905: tool_id})
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            clock.tick_once()
            if registers.read_u16(40933) == task and not events.request_pending:
                return registers.read_u16(40934)
            assert handle.result is None
            time.sleep(0.0003)
        pytest.fail(f"未提交应答 {task} / {func}")

    return send_request, registers, camera, batch, events, config, clock


def Handshake_from_registers(registers, events):
    from nest_clear.comm import load_contract
    from nest_clear.comm.handshake import Handshake

    return Handshake(registers, load_contract(ROOT / "config/plc_contract.yaml"), events=events)


@pytest.mark.usefixtures('legacy_station_scales')
def test_auto_baseline_works_at_station_outside_global_travel_and_guards(tmp_path: Path, monkeypatch) -> None:
    """40905=3 在 (-27, 200, -41) 完成并检查对刀站边界与标准尖间隙。"""
    request, registers, camera, batch, events, config, clock = _make_auto_loop(tmp_path, monkeypatch, guard_mode="required")
    tc = config.tool_calibration
    station_limit = _station_limit_message(tc.station_xy_half_mm, tc.station_z_max_mm)
    try:
        # 1) 正常在 (-27, 200, -41 + 1.0) 完成：Z 居中至 ~-41.0，远远超出全局 travel (80..180, -10..150, -15..0)
        camera.cone_rows = physical_cone_rows(950)
        start = (STATION_ORIGIN[0] - 0.5, STATION_ORIGIN[1] + 0.4, STATION_ORIGIN[2] + 1.0)
        p0 = run_plc_search((request, registers, camera, batch, events, config), 1, start=start)
        assert math.dist(p0, STATION_ORIGIN) < 0.20
        assert request(130, p0) == 130
        saved = load_baseline(Path(config.tool_calibration.directory) / "tool1_baseline.yaml")
        assert math.dist(saved.p0, STATION_ORIGIN) < 0.20
        assert all(v.focus_percent >= 90.0 for v in saved.views)

        # 2) T171: 标准尖保守间隙不足时先保持 XY 只抬 Z，连续抬升 2 次仍不足才回 131 且不写目标寄存器
        def assert_latched_and_clear(expected_code: int, *, verify_reject: bool = False) -> None:
            bb = batch.blackboard
            assert bb.read("fault_latched") is True
            assert bb.read("fault_code") == expected_code
            if verify_reject:
                assert request(100, STATION_ORIGIN) == 999
            # 模拟 PLC 初始化清除故障锁存（T179b/T179c）
            bb.write("fault_latched", False, "test")
            bb.write("fault_code", None, "test")
            bb.write("fault_reason", None, "test")

        camera.cone_rows = physical_cone_rows(497)
        low_pose = (*STATION_ORIGIN[:2], STATION_ORIGIN[2] + 1.0)
        assert request(110, low_pose) == 110
        lifted = registers.read_real32_block(40954, 3)
        assert lifted[:2] == pytest.approx(STATION_ORIGIN[:2], abs=1e-4)
        assert lifted[2] > low_pose[2]
        assert request(110, low_pose) == 110
        assert request(110, low_pose) == 131
        assert registers.writes == [40935, 40934, 40933]
        assert "已尝试抬高 Z 仍不足" in events.status.data["auto_baseline"]["message"]
        assert "比例尺模式" in events.status.data["auto_baseline"]["message"]
        assert_latched_and_clear(131, verify_reject=True)

        # 3) Z 起点超上限时回 131，且不写目标寄存器
        z_max = tc.station_z_max_mm
        camera.model = StationGuardPlanes((*STATION_ORIGIN[:2], z_max - 0.1), 15)
        camera.cone_rows = physical_cone_rows(950)
        assert request(100, (*STATION_ORIGIN[:2], z_max + 0.5)) == 131
        assert registers.writes == [40935, 40934, 40933]
        assert station_limit in events.status.data["auto_baseline"]["message"]
        assert "Z=" in events.status.data["auto_baseline"]["message"]
        assert_latched_and_clear(131)

        # 4) Z 探测目标超上限时回 131，且不写目标寄存器
        assert request(100, (*STATION_ORIGIN[:2], z_max - 0.1)) == 131
        assert registers.writes == [40935, 40934, 40933]
        assert station_limit in events.status.data["auto_baseline"]["message"]
        assert_latched_and_clear(131)

        # 5) 首轮忽略滞后样本，以稳定位置建立 X0。下一轮稳定在对刀站行程外时拦截。
        camera.model = StationGuardPlanes(STATION_ORIGIN, 15)
        outside = (STATION_ORIGIN[0] - tc.station_xy_half_mm - 0.1, *STATION_ORIGIN[1:])
        registers.actual_reads = [outside]
        assert request(100, STATION_ORIGIN) == 100
        assert request(100, outside) == 131
        assert registers.writes == [40935, 40934, 40933]
        assert station_limit in events.status.data["auto_baseline"]["message"]
        assert batch.blackboard.read("fault_latched") is True
        assert batch.blackboard.read("fault_code") == 131
    finally:
        clock.shutdown()


@pytest.mark.usefixtures('legacy_station_scales')
def test_tool_offset_alignment_at_station_outside_global_travel_and_guards(tmp_path: Path) -> None:
    """40905=1：90 走全局行程，100/110 使用对刀站行程，低间隙时抬 Z 探测。"""
    main_cal, main_size = _oblique_main_cal()
    tip_true = (92.0, 30.0, 12.0)
    tool_offset_true = (-119.35, 169.58)
    ref_uv = {"front": (320.0, 555.0), "side": (320.0, 555.0)}
    j_front, j_side = _tilted_jacobians(tilt_deg=3.0, scale_px_per_mm=50.0)
    tip_z_contact = -44.2

    save_calibration(CalibResult(main_cal, {}), tmp_path / "camera.yaml", tmp_path / "history")
    initialize_tools(tmp_path / "tools.yaml")
    save_tools(tmp_path / "tools.yaml", 1, (0.0, 0.0, -9.2), source="init")
    save_tools(tmp_path / "tools.yaml", 2, (0.0, 0.0, -9.8), source="init")
    for tool in (1, 2):
        (tmp_path / f"tool{tool}_baseline.yaml").write_bytes(
            (ROOT / f"config/calibration/examples/tool{tool}_baseline.yaml").read_bytes()
        )

    cfg = load_config(ROOT / "config/nest_clear.yaml")
    scan = Scan(((160.0, 0.0), (100.0, 0.0), (160.0, 140.0)), 60.0, 70.0, 110.0)
    expected_scale = scale_um_per_px(main_cal, main_cal.plane_z, scan.z)
    small = cfg.vision.small_hair_settings
    tc = replace(
        cfg.tool_calibration,
        enabled=True,
        directory=str(tmp_path),
        cameras={"front": {"backend": "mock"}, "side": {"backend": "mock"}},
    )
    cfg = replace(
        cfg,
        tools=((0.0, 0.0, -9.2), (0.0, 0.0, -9.8)),
        # 严格保持全局行程在 (80..260, -20..160, -15..150)，验证 (-27, 200, -41) 远超全局行程仍能完成 100/110
        travel=((50.0, 260.0), (-20.0, 160.0), (-15.0, 150.0)),
        scan=scan,
        vision=replace(
            cfg.vision,
            calibration=str(tmp_path / "camera.yaml"),
            camera_backend="mock",
            responsibility_zone=False,
            small_hair=replace(small, hair_detector=replace(small.hair_detector,
                                                           expected_um_per_px=expected_scale)),
        ),
        tool_calibration=tc,
        record_directory=str(tmp_path / "runs"),
        tool_offset={
            **cfg.tool_offset,
            "prefocus": {"enabled": False},
            "ref_tip_top": {**cfg.tool_offset["ref_tip_top"], "backend": "legacy"},
            "settle_window_s": 0.005,
            "triangulation": {
                **cfg.tool_offset["triangulation"],
                "approx_tip_z_mm": 12.0,
                "max_ray_residual_mm": 0.15,
            },
            "align": {
                **cfg.tool_offset["align"],
                "max_align_iterations": 10,
                "align_tol_mm": 0.05,
                "consistency_tolerance_mm": 0.05,
                "min_gap_mm": 1.0,
            },
        },
    )

    with FakePLC() as plc:
        cfg = replace(cfg, plc=replace(cfg.plc, ip=plc.host, port=plc.port))
        app = Application(cfg, ROOT / "config/nest_clear.yaml")

        def mock_main_execute(payload):
            pose = app.io.read_real32_block(plc.contract["actual_x"].address, 3)
            return _render_cone_for_pose(pose, tip_true, main_cal, main_size), {}

        app.camera.execute = mock_main_execute

        tip_z_state = {"z": tip_z_contact}

        def make_calib_capture(view: str):
            J = j_front if view == "front" else j_side

            def cap():
                pose = np.asarray(app.io.read_real32_block(plc.contract["actual_x"].address, 3), dtype=float)
                aligned = np.array(
                    [tip_true[0] + tool_offset_true[0], tip_true[1] + tool_offset_true[1], tip_z_state["z"]],
                    dtype=float,
                )
                tool_uv = np.asarray(ref_uv[view], dtype=float) + J @ (pose - aligned)
                return _render_backlit_scene(tuple(tool_uv), ref_uv[view], size=(640, 620), tilt_deg=2.0)

            return cap

        for view_name in ("front", "side"):
            app.calib_camera.cameras[view_name].capture = make_calib_capture(view_name)

        stop = threading.Event()
        errors = []

        def loop():
            try:
                while not stop.is_set():
                    app.step()
                    time.sleep(0.002)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=loop)
        thread.start()
        try:
            # 1) 主相机完成 90 三角定位后，切到全局行程外的对刀站做 100/110。
            def run_triangulation():
                plc.set_actual_xyz((162.0, 70.0, 122.0))
                while True:
                    rep = plc.wait_reply(plc.request(90, tool_id=1), 8)
                    if rep["func_code"] == 91:
                        break
                    assert rep["func_code"] == 90
                    plc.set_actual_xyz(rep["scan_xyz"])

            run_triangulation()
            p0 = (tip_true[0] + tool_offset_true[0] - 0.65, tip_true[1] + tool_offset_true[1] + 0.55, -41.0)
            assert p0[0] < cfg.travel[0][0] and p0[1] > cfg.travel[1][1] and p0[2] < cfg.travel[2][0]
            plc.set_actual_xyz(p0)
            while True:
                rep = plc.wait_reply(plc.request(100, tool_id=1), 8)
                if rep["func_code"] == 111:
                    break
                assert rep["func_code"] == 100, app.events.status.data.get("tooloffset")
                plc.set_actual_xyz(rep["calibration1_xyz"])
            p_final = plc.io.read_real32_block(plc.contract["actual_x"].address, 3)
            plc.set_calibration_final(1, p_final)
            assert plc.wait_reply(plc.request(130, tool_id=1), 8)["func_code"] == 130

            # 2) Z>0（如 P0 Z=-1.0 时探测步 Z+2 -> +1.0 > 0）被拦截回 99，且不写目标寄存器
            tip_z_state["z"] = -4.2
            run_triangulation()
            plc.set_actual_xyz((p0[0], p0[1], -1.0))
            got_99 = False
            for _ in range(5):
                plc.writes.clear()
                rep = plc.wait_reply(plc.request(100, tool_id=1), 8)
                if rep["func_code"] == 99:
                    written_addrs = [a for a, _ in plc.writes]
                    assert plc.contract["calibration1_x"].address not in written_addrs
                    got_99 = True
                    break
                plc.set_actual_xyz(rep["calibration1_xyz"])
            assert got_99
            assert _station_limit_message(tc.station_xy_half_mm, tc.station_z_max_mm) in app.events.status.data["tooloffset"]["message"]

            # T179b/T179c：99 失败触发故障锁存，后续请求回 999，模拟 PLC 初始化清锁存后再测场景 3
            bb = app.handle.batch.blackboard
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (
                not bb.read("fault_latched") or app.events.request_pending
            ):
                time.sleep(0.002)
            assert bb.read("fault_latched") is True
            assert bb.read("fault_code") == 99
            assert plc.wait_reply(plc.request(90, tool_id=1), 5)["func_code"] == 999
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and app.events.request_pending:
                time.sleep(0.002)
            time.sleep(0.01)
            bb.write("fault_latched", False, "test")
            bb.write("fault_code", None, "test")
            bb.write("fault_reason", None, "test")

            # 3) 对刀站低间隙：第四步改为 P0+4 mm，继续到 111。
            tip_z_state["z"] = tip_z_contact
            run_triangulation()
            plc.set_actual_xyz((p0[0], p0[1], -42.0))
            for step in range(10):
                rep = plc.wait_reply(plc.request(100, tool_id=1), 8)
                if rep["func_code"] == 111:
                    break
                assert rep["func_code"] == 100, app.events.status.data["tooloffset"]["message"]
                if step == 3:
                    assert rep["calibration1_xyz"][2] == pytest.approx(-38.0)
                    assert "抬 Z 探测再识别" in app.events.status.data["tooloffset"]["message"]
                plc.set_actual_xyz(rep["calibration1_xyz"])
            assert rep["func_code"] == 111
        finally:
            stop.set()
            thread.join(3)
            app.close()
            assert not errors

    # 4) 直接校验 AlignmentSession(travel=None) 拦截超出配置行程的位置。
    align_sess = ToolAlignmentSession(
        1, (92.0, 30.0), None, cfg.tool_offset["align"],
        station_xy_half_mm=tc.station_xy_half_mm, station_z_max_mm=tc.station_z_max_mm,
    )
    station_limit = _station_limit_message(tc.station_xy_half_mm, tc.station_z_max_mm)
    assert align_sess.step(STATION_ORIGIN, {"front": (320.0, 200.0), "side": (320.0, 200.0)}, ref_uv)["status"] == "move"
    x, y, z = STATION_ORIGIN
    out_x = align_sess.step((x + tc.station_xy_half_mm + 0.2, y, z), {"front": (320.0, 200.0), "side": (320.0, 200.0)}, ref_uv)
    assert out_x["status"] == "failed" and station_limit in out_x["reason"] and "X=" in out_x["reason"]
    out_z = align_sess.step((x, y, tc.station_z_max_mm + 0.2), {"front": (320.0, 200.0), "side": (320.0, 200.0)}, ref_uv)
    assert out_z["status"] == "failed" and station_limit in out_z["reason"] and "Z=" in out_z["reason"]


@pytest.mark.usefixtures('legacy_station_scales')
def test_tooltip_change_at_station_outside_global_travel_and_guards(tmp_path: Path) -> None:
    """40905=2 换针对刀在 (-27, 200, -41) 正常完成，靠近 Z 上限时向下探测，撞标定尖回 131。"""
    from nest_clear.devices.calib_cameras import CalibCamera

    config = load_config(ROOT / "config/nest_clear.yaml")
    for settings in config.tool_calibration.detection.values():
        settings["method"] = "silhouette"
    config = replace(
        config,
        tool_calibration=replace(config.tool_calibration, enabled=True, directory=str(tmp_path), tip_tolerance_mm=0.03),
        tools=((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
    )
    camera_path = write_camera(tmp_path / 'camera.yaml')
    config = replace(config, vision=replace(config.vision, calibration=str(camera_path)))
    seed_offset(tmp_path, camera_path, 1, config.tools[0])
    j = {"front": ((74.0, 0.0, 0.0), (0.0, 0.0, 74.0)), "side": ((0.0, 74.0, 0.0), (0.0, 0.0, 74.0))}
    views = [ViewCalib(n, (320.0, 242.0), jac) for n, jac in j.items()]
    save_baseline(with_chain(ToolTipBaseline("tool1", STATION_ORIGIN, views, config.tools[0]), 1), tmp_path / "tool1_baseline.yaml", tool=1, source="test")
    events = TooltipEvents(tmp_path)
    ctx = type("Ctx", (), {"config": config, "events": events})()

    bb = Board(request_func=100, plc_tool_id=2, task_id=1, mode=Mode.IDLE, actual=STATION_ORIGIN)
    start = StartCalibration(ctx)
    start._blackboard = bb
    start.perform()
    check0 = CheckPosition(ctx, True)
    check0._blackboard = bb
    check0.perform()

    cameras = {}
    for name, jac in j.items():
        cam = CalibCamera(
            name,
            {"backend": "mock", "target_uv": [320, 240], "p0": STATION_ORIGIN, "jacobian": jac, "tip_offset": [-0.3, 0.2, 0.0], "ref_tip_uv": [320, 400]},
            lambda: bb.read("actual"),
        )
        cam.open()
        cameras[name] = cam

    # 1) 在 (-27, 200, -41) 完成对准 -> 111
    node = tooltip_frame(ctx, bb, cameras)
    assert not node.aligned
    assert node.start_status == Status.SUCCESS
    assert bb.read("reply_func") == 100
    bb.write("actual", bb.read("reply_coordinates")["calibration1_xyz"], "test")
    check1 = CheckPosition(ctx, False)
    check1._blackboard = bb
    check1.perform()
    node2 = tooltip_frame(ctx, bb, cameras)
    assert node2.aligned
    assert node2.start_status == Status.SUCCESS
    assert bb.read("reply_func") == 111

    # 2) 靠近 Z 上限时向下探测
    p_near_zero = (-27.0, 200.0, -0.1)
    save_baseline(
        with_chain(ToolTipBaseline("tool1", p_near_zero, [ViewCalib(n, (320.0, 242.0), None) for n in j], config.tools[0], jacobian_pending=True), 1),
        tmp_path / "tool1_baseline.yaml",
        tool=1,
        source="test",
    )
    bb_z = Board(request_func=100, plc_tool_id=2, task_id=2, mode=Mode.IDLE, actual=p_near_zero)
    s_z = StartCalibration(ctx)
    s_z._blackboard = bb_z
    s_z.perform()
    c_z = CheckPosition(ctx, True)
    c_z._blackboard = bb_z
    c_z.perform()
    for name, jac in j.items():
        cameras[name].config.update(p0=p_near_zero, tip_offset=[0.0, 0.0, 0.0])
        cameras[name].position = lambda: bb_z.read("actual")
    for _ in range(2):
        n_z = tooltip_frame(ctx, bb_z, cameras)
        assert n_z.start_status == Status.SUCCESS
        bb_z.write("actual", bb_z.read("reply_coordinates")["calibration1_xyz"], "test")
    n_z3 = tooltip_frame(ctx, bb_z, cameras)
    assert n_z3.start_status == Status.SUCCESS
    assert bb_z.read("reply_coordinates")["calibration1_xyz"] == pytest.approx(p_near_zero)
    bb_z.write("actual", bb_z.read("reply_coordinates")["calibration1_xyz"], "test")
    n_z4 = tooltip_frame(ctx, bb_z, cameras)
    assert n_z4.start_status == Status.SUCCESS
    assert bb_z.read("reply_coordinates")["calibration1_xyz"] == pytest.approx((-27, 200, -.3))

    # 3) 超过单步上限的修正自动拆步
    bb_p = Board(
        task_id=3,
        request_func=100,
        plc_tool_id=2,
        actual=STATION_ORIGIN,
        tooltip_session={"tool": 1, "iterations": 0, "offset": False, "ended": False, "station_origin": STATION_ORIGIN, "rounds": [], "task_ids": [3], "images": []},
        tooltip_result=type("Res", (), {"delta_xyz": np.array([config.tool_calibration.station_xy_half_mm + 0.2, 0.0, 0.0])})(),
        tooltip_focus={"front": {"focused": True, "edge_width_px": 2.0, "max_edge_width_px": 10.0}, "side": {"focused": True, "edge_width_px": 2.0, "max_edge_width_px": 10.0}},
        tooltip_points={"front": (320.0, 240.0), "side": (320.0, 240.0)},
        tooltip_ref_points={"front": (320.0, 400.0), "side": (320.0, 400.0)},
        tooltip_ref_error=None,
    )
    prep = PrepareCalibrationReply(ctx)
    prep._blackboard = bb_p
    prep.perform()
    assert bb_p.read("reply_func") == 100
    assert bb_p.read("reply_coordinates")["calibration1_xyz"] == pytest.approx(
        (STATION_ORIGIN[0] + config.tool_calibration.max_step_mm, *STATION_ORIGIN[1:]))

    # 4) 防撞拒绝移动，返回 131
    bb_col = Board(
        task_id=4,
        request_func=100,
        plc_tool_id=2,
        mode=Mode.CALIBRATING_1,
        actual=STATION_ORIGIN,
        tooltip_session={"tool": 1, "iterations": 0, "offset": False, "ended": False, "station_origin": STATION_ORIGIN, "rounds": [], "task_ids": [4], "images": []},
        tooltip_baseline=ToolTipBaseline("tool1", STATION_ORIGIN, views, config.tools[0]),
        tooltip_result=type("Res", (), {"delta_xyz": np.array([0.0, 0.0, -.6])})(),
        tooltip_focus={"front": {"focused": True, "edge_width_px": 2.0, "max_edge_width_px": 10.0}, "side": {"focused": True, "edge_width_px": 2.0, "max_edge_width_px": 10.0}},
        tooltip_points={"front": (320.0, 240.0), "side": (320.0, 240.0)},
        tooltip_ref_points={"front": (320.0, 250.0), "side": (320.0, 250.0)},
        tooltip_ref_error=None,
    )
    prep_col = PrepareCalibrationReply(ctx)
    prep_col._blackboard = bb_col
    with pytest.raises(GuardError, match="标准尖间隙不足"):
        prep_col.perform()
    bb_col.write("error", "会碰到标定尖", "test")
    fail_col = CalibrationFailed(ctx)
    fail_col._blackboard = bb_col
    fail_col.perform()
    assert bb_col.read("reply_func") == 131


def test_production_still_uses_global_travel() -> None:
    """T102 的拍照范围变更独立于生产挑取的全局行程。"""
    cfg = load_config(ROOT / "config/nest_clear.yaml", require_tools=False)
    with pytest.raises(GuardError, match="POSITION-TRAVEL"):
        guard_position(STATION_ORIGIN, cfg.travel, "生产扫描/挑取")
    with pytest.raises(GuardError, match="POSITION-TRAVEL"):
        calculate_pick_coords(STATION_ORIGIN, cfg.tools, cfg.pick_depth_z, cfg.travel, task_id=1)
