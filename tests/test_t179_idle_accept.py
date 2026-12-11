"""T179：流程正常结束回空闲、任意起始请求准入、以及 999 故障锁存与初始化解除测试。"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Any

from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock
import numpy as np
import pytest

from calibration_fixtures import seed_chain, write_camera
from nest_clear.comm.function_codes import uses_pickacc_tool_id
from nest_clear.config import load_config
from nest_clear.film_mode import tray_active, write_mode
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.flow.work_cycle import State
from nest_clear.record.events import EventRecorder
from nest_clear.record.summary import TraySummary
from nest_clear.tooloffset.commands import send as send_ui_command
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.store import save_baseline
from nest_clear.vision.detector import ModuleTarget, PixelTarget
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import load_calibration
from nest_clear.vision.hair import HairCandidate
from nest_clear.vision.hair_integration import Observation
from nest_clear.workers.calib_camera import CaptureImages
from nest_clear.workers.camcal import CamcalWorker

ROOT = Path(__file__).resolve().parents[1]


def _make_obs(x: float, y: float = 0.0, area: float = 50.0, status: str = "eligible") -> Observation:
    u, v = int(300 + x * 10), int(300 + y * 10)
    candidate = HairCandidate(
        (u, v), None,
        ((u - 10, v - 5), (u + 10, v - 5), (u + 10, v + 5), (u - 10, v + 5)),
        (u - 10, v - 5, u + 10, v + 5), (u, v), 20, 400, 0.4, 0.6, None, "test",
    )
    return Observation(
        ModuleTarget(PixelTarget(u, v, 0.9), (x, y, 0.0)),
        (x, y, 0.0), candidate, 3.0, area, None, status=status,
    )


class _FakePlcWorker(AsyncRequestWorker):
    name = "plc"

    def __init__(self) -> None:
        super().__init__()
        self.pending: tuple[int, int, int | None, int | None] = (0, 0, None, None)
        self.actual_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.fail_actual: bool = False
        self.replies: list[dict[str, Any]] = []

    def execute(self, payload: dict[str, Any]) -> Any:
        op = payload["operation"]
        if op == "request":
            return self.pending
        if op == "actual":
            if self.fail_actual:
                raise RuntimeError("模拟 PLC 实时坐标读取失败")
            return self.actual_pose
        if op == "actual_probe":
            return [{"xyz": list(self.actual_pose), "words": [0] * 6} for _ in range(payload.get("count", 1))]
        if op == "reply":
            self.replies.append(dict(payload))
            return payload["func"]
        raise AssertionError(f"未知 PLC 操作：{op}")


class _FakeCameraWorker(AsyncRequestWorker):
    name = "camera"

    def __init__(self) -> None:
        super().__init__()
        self.fail: bool = False
        self.exposure_us: float = 1000.0

    def execute(self, payload: dict[str, Any]) -> Any:
        if self.fail:
            raise RuntimeError("模拟主相机采图失败")
        op = payload.get("operation")
        if op == "set_exposure":
            self.exposure_us = float(payload["exposure_us"])
            return np.zeros((16, 16), dtype=np.uint8), {"exposure_us": self.exposure_us, "exposure_auto": 0}
        if op == "restore_exposure_state":
            if payload.get("exposure_us") is not None:
                self.exposure_us = float(payload["exposure_us"])
            return np.zeros((16, 16), dtype=np.uint8), {"exposure_us": self.exposure_us, "exposure_auto": 0}
        if op == "get_exposure_state":
            return np.zeros((16, 16), dtype=np.uint8), {"exposure_us": self.exposure_us, "exposure_auto": 0}
        return np.zeros((48, 64, 3), dtype=np.uint8), {"pc_time_after": time.time()}


class _FakeVisionWorker(AsyncRequestWorker):
    name = "vision"

    def __init__(self, handler: Any) -> None:
        super().__init__()
        self.handler = handler

    def execute(self, payload: dict[str, Any]) -> Any:
        return self.handler(payload)


class _FakeCalibCameraWorker(AsyncRequestWorker):
    name = "calib_camera"

    def __init__(self) -> None:
        super().__init__()
        self.fail: bool = False

    def execute(self, payload: dict[str, Any]) -> Any:
        if self.fail:
            raise RuntimeError("模拟对刀相机采图失败")
        images = CaptureImages()
        n = payload.get("frames_per_view", 5)
        for view in ("front", "side"):
            images.frames[view] = [np.zeros((20, 20), dtype=np.uint8) for _ in range(n)]
            images[view] = images.frames[view][0]
        return images


class _FakeToolOffsetWorker(AsyncRequestWorker):
    name = "tooloffset"

    def __init__(self, handler: Any = None) -> None:
        super().__init__()
        self.handler = handler

    def execute(self, payload: dict[str, Any]) -> Any:
        if self.handler is not None:
            return self.handler(payload)
        op = payload.get("operation")
        if op == "triangulate_shot":
            return {
                "ok": True,
                "uv": (2000.0, 1500.0),
                "std_uv": (0.1, 0.1),
                "quality": {},
                "size": (4000, 3000),
                "raw_path": None,
                "raw_paths": [],
                "overlay_path": None,
                "frame_results": [],
                "success_count": 3,
                "frame_count": 3,
                "reason": "",
            }
        if op == "align_step":
            return {
                "ok": True,
                "tool_points": {"front": (0.0, 0.0), "side": (0.0, 0.0)},
                "ref_points": {"front": (0.0, 500.0), "side": (0.0, 500.0)},
                "raw_paths": {},
                "overlay_paths": {},
                "per_view_delta": {},
                "per_view_gap": {},
                "decision": {
                    "status": "converged",
                    "p_final": list(payload["actual"]),
                    "offset_xy": [1.0, 2.0],
                    "delta_xy_mm": [0.0, 0.0],
                    "offset_xy_uncorrected": [1.0, 2.0],
                },
            }
        # PickAccuracy detection
        return {"targets": {}, "size": (64, 48)}


class _FakeCamcalSession:
    outcome = "done"
    target = (1.0, 0.0, 0.0)
    calibration: Any = None

    def __init__(self, cfg, nominal, image_size, start_xyz):
        self.samples = []
        self.start = start_xyz

    def add(self, image, actual_xyz):
        self.samples.append(actual_xyz)
        kw = dict(target_xyz=None, result=None, code=None, reason=None, detail={"count": len(self.samples)}, overlay=None)
        if self.outcome == "fail":
            return SimpleNamespace(kind="fail", **{**kw, "code": "CAMCAL-GLARE", "reason": "亮斑，请调整光源"})
        if len(self.samples) == 1:
            return SimpleNamespace(kind="move", **{**kw, "target_xyz": self.target})
        result = SimpleNamespace(
            calibration=self.calibration,
            report={"rms_px": 0.1, "axis_scale": {"x": 1}, "camera_tilt_deg": 2, "um_per_px_at_principal": 10},
        )
        return SimpleNamespace(kind="done", **{**kw, "result": result})

    def session_record(self):
        return {"samples": self.samples}


class _PreciseTipDetector:
    max_edge_width_px = 6

    def __init__(self, missing: bool = False) -> None:
        self.missing = missing

    def detect(self, image: Any) -> Any:
        return SimpleNamespace(
            point_uv=None if self.missing else (0.0, 0.0),
            focused=not self.missing,
            edge_width_px=1.0,
            width_px=20.0,
            coarse=False,
            axis_rms_px=0.1,
            diagnostic="",
        )


class _Harness:
    """集成全部在用流程行为树的内存测试夹具。"""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        vision_handler: Any = None,
        vision_overrides: dict[str, Any] | None = None,
        tooloffset_handler: Any = None,
        camcal_outcome: str = "done",
        tip_missing: bool = False,
    ) -> None:
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.cal_dir = tmp_path / "calibration"
        shutil.copytree(ROOT / "config/calibration/examples", self.cal_dir)
        cfg = load_config(ROOT / "config/nest_clear.yaml")
        for settings in cfg.tool_calibration.detection.values():
            settings["method"] = "silhouette"
        self.camera_path = write_camera(self.cal_dir / "camera.yaml")
        self.tools = ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
        seed_chain(self.cal_dir, self.camera_path, self.tools)
        # 写入可立即对准的 tool1/tool2 基准（p0=(0,0,0), target_uv=(0,0)），带有效雅可比与链 ID
        from nest_clear import calibration_chain
        for tool_no in (1, 2):
            state = calibration_chain.inspect(
                replace(cfg, tools=self.tools, tool_calibration=replace(cfg.tool_calibration, directory=str(self.cal_dir))),
                self.camera_path,
            )[tool_no]
            views = [
                ViewCalib("front", (0.0, 0.0), ((74.0, 0.0, 0.0), (0.0, 0.0, 74.0)), width_px=20.0),
                ViewCalib("side", (0.0, 0.0), ((0.0, 74.0, 0.0), (0.0, 0.0, 74.0)), width_px=20.0),
            ]
            baseline = ToolTipBaseline(
                f"tool{tool_no}", (0.0, 0.0, 0.0), views, self.tools[tool_no - 1],
                tool_offset_lineage_id=state.offset_lineage,
                baseline_chain_id=state.baseline.baseline_chain_id,
                ref_cone_uv={"front": (0.0, 500.0), "side": (0.0, 500.0)},
            )
            save_baseline(baseline, self.cal_dir / f"tool{tool_no}_baseline.yaml", tool=tool_no, source="test")

        vision_cfg = replace(
            cfg.vision,
            calibration=str(self.camera_path),
            camera_backend="mock",
            detector="stub",
            allow_placeholder_calibration=True,
            responsibility_zone=False,
            pick_region_mm=None,
            **(vision_overrides or {}),
        )
        self.config = replace(
            cfg,
            travel=((-500.0, 500.0),) * 3,
            record_directory=str(tmp_path),
            tools=self.tools,
            vision=vision_cfg,
            camera_calibration={**cfg.camera_calibration, "start_xyz": [0.0, 0.0, 0.0], "travel": ((-500.0, 500.0),) * 3},
            tool_offset={**cfg.tool_offset, "settle_window_s": 0.001},
            tool_calibration=replace(
                cfg.tool_calibration,
                enabled=True,
                directory=str(self.cal_dir),
                change_z_min_mm=-100.0,
                station_z_max_mm=100.0,
            ),
        )
        self.calibration = load_calibration(self.camera_path)
        self.path = [(10.0, 20.0, 0.0), (30.0, 40.0, 0.0)]
        self.tip_missing = tip_missing

        monkeypatch.setattr(
            "nest_clear.baseline.runout.make_tip_detector",
            lambda _cfg: _PreciseTipDetector(self.tip_missing),
        )
        monkeypatch.setattr(
            "nest_clear.tooloffset.ref_tip_side.measure_ref_tip_frames",
            lambda frames, cfg, **kwargs: (
                {},
                {"views": {"front": {"median_uv": [0.0, 500.0]}, "side": {"median_uv": [0.0, 500.0]}}, "rejected": False, "reason": ""},
            ),
        )

        self.camcal_cls = type(
            "FakeCamcal",
            (_FakeCamcalSession,),
            {"outcome": camcal_outcome, "calibration": self.calibration},
        )
        self.vision_handler = vision_handler or (lambda payload: {"observations": []})
        self.tooloffset_handler = tooloffset_handler

        self.plc = _FakePlcWorker()
        self.camera = _FakeCameraWorker()
        self.vision = _FakeVisionWorker(self.vision_handler)
        self.calib_camera = _FakeCalibCameraWorker()
        self.tooloffset_worker = _FakeToolOffsetWorker(self.tooloffset_handler)
        self.camcal_worker = CamcalWorker()
        self._task_id = 0
        self._start_process()

    def _start_process(self) -> None:
        """启动（或模拟 PLC 初始化后重启）主程序行为树实例。"""
        if getattr(self, "clock", None) is not None:
            self.clock.shutdown()
        self.events = EventRecorder(self.tmp_path, machine_id=self.config.machine_id, run=True)
        self.summary = TraySummary(self.events)
        self.tracker = RequestTracker(self._task_id)
        self.board = WorldBoard()
        self.clock = BTClock(self.board)
        for worker in (self.plc, self.camera, self.vision, self.calib_camera, self.tooloffset_worker, self.camcal_worker):
            self.clock.attach_worker(worker)

        def save_camcal(result, path, history):
            # 保持现有有效相机标定文件，不破坏标定链
            return None

        self.handle = self.clock.submit(
            build_batch(
                self.board,
                self.config,
                self.path,
                self.tracker,
                self.events,
                calibration=self.calibration,
                camcal_factory=self.camcal_cls,
                camcal_save=save_camcal,
                calibration_path=self.camera_path,
            )
        )

    def simulate_plc_init(self) -> None:
        """模拟 supervisor 收到 PLC 初始化上升沿：终止旧主程序并拉起全新主程序实例。"""
        self._start_process()

    @property
    def bb(self) -> Any:
        return self.handle.batch.blackboard

    def send(
        self,
        func: int,
        *,
        tool_id: int | None = None,
        pickacc_tool_id: int | None = None,
        pose: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        self._task_id += 1
        if pose is not None:
            self.plc.actual_pose = pose
        if pickacc_tool_id is None and uses_pickacc_tool_id(func):
            pickacc_tool_id = tool_id if tool_id is not None else 1
        before = len(self.plc.replies)
        self.plc.pending = (self._task_id, func, tool_id, pickacc_tool_id)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self.clock.tick_once()
            if len(self.plc.replies) > before and not self.events.request_pending:
                self.clock.tick_once()
                return self.plc.replies[-1]
            time.sleep(0.001)
        raise TimeoutError(f"等待功能码 {func} 应答超时")

    def run_tray(self) -> list[dict[str, Any]]:
        replies = [self.send(1)]
        for _ in range(40):
            code = replies[-1]["func"]
            if code in (9, 10, 999):
                return replies
            if code == 1:
                replies.append(self.send(20, pose=replies[-1]["coordinates"]["scan_xyz"]))
            elif code == 3:
                replies.append(self.send(60))
            elif code == 60:
                replies.append(self.send(1))
            else:
                raise AssertionError(f"未预期应答码：{code}")
        raise AssertionError("盘内步数超限")

    def read_events(self) -> list[dict[str, Any]]:
        path = self.events.run_directory / "events.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def close(self) -> None:
        self.clock.shutdown()


def _assert_latched_blocks_all(h: _Harness, expected_code: int | None = None) -> None:
    """验证锁存后发任何功能码都回 999，原因含原始失败码与“需 PLC 重新初始化”，并记录事件。"""
    assert h.bb.read("fault_latched") is True
    if expected_code is not None:
        assert h.bb.read("fault_code") == expected_code
    for func, kw in (
        (1, {}),
        (100, {"tool_id": 2}),
        (90, {"tool_id": 1}),
        (80, {}),
        (150, {"pickacc_tool_id": 1}),
    ):
        reply = h.send(func, **kw)
        assert reply["func"] == 999, f"锁存状态下功能码 {func} 应回 999，实际 {reply['func']}"
        what = (reply["diagnostic"] or {}).get("what", "")
        assert "需 PLC 重新初始化" in what
        if expected_code is not None:
            assert f"应答 {expected_code}" in what
    events = h.read_events()
    assert any(e["event"] == "fault_latched" and (expected_code is None or e.get("reply_func") == expected_code) for e in events)
    rejected = [e for e in events if e["event"] == "fault_latch_rejected"]
    assert len(rejected) >= 5


# ===========================================================================
# 1. 主流程回 9 后可进入任意流程
# ===========================================================================

def test_picking_reply_9_allows_tooltip_tooloffset_camcal_pickacc_and_new_tray(tmp_path, monkeypatch):
    # (a) 回 9 -> 发 100(40905=2) 进入换针对刀并完成 -> 再发 1 开新盘
    h = _Harness(tmp_path / "case_tooltip", monkeypatch)
    try:
        r = h.run_tray()
        assert r[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("work_cycle") is None
        assert h.events.active_cycle is not None

        r100 = h.send(100, tool_id=2, pose=(0.0, 0.0, 0.0))
        assert r100["func"] == 111
        assert h.bb.read("mode") == Mode.CALIBRATING_1
        r130 = h.send(130, tool_id=2, pose=(0.0, 0.0, 0.0))
        assert r130["func"] == 130
        assert h.bb.read("mode") == Mode.IDLE

        r_new = h.send(1)
        assert r_new["func"] == 1
        assert h.bb.read("mode") == Mode.PICKING
    finally:
        h.close()

    # (b) 回 9 -> 发 90(40905=1) 进入工具偏移
    h = _Harness(tmp_path / "case_tooloffset", monkeypatch)
    try:
        assert h.run_tray()[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        r90 = h.send(90, tool_id=1, pose=(0.0, 0.0, 0.0))
        assert r90["func"] == 90
        assert h.bb.read("mode") == Mode.TOOL_OFFSET
    finally:
        h.close()

    # (c) 回 9 -> 发 80 进入相机标定并完成 -> 发 150 进入挑取精度
    h = _Harness(tmp_path / "case_camcal_pickacc", monkeypatch)
    try:
        assert h.run_tray()[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        r80_1 = h.send(80, pose=(0.0, 0.0, 0.0))
        assert r80_1["func"] == 80
        assert h.bb.read("mode") == Mode.CAMERA_CALIBRATING
        r80_2 = h.send(80, pose=(1.0, 0.0, 0.0))
        assert r80_2["func"] == 81
        assert h.bb.read("mode") == Mode.IDLE

        r150 = h.send(150, pickacc_tool_id=1)
        assert r150["func"] == 150
        assert h.bb.read("mode") == Mode.PICK_ACCURACY
    finally:
        h.close()


# ===========================================================================
# 2. 菲林测试模式回 9 -> 发 100(40905=2) 进入换针对刀
# ===========================================================================

def test_film_mode_reply_9_allows_tooltip(tmp_path, monkeypatch):
    write_mode(tmp_path, True)
    h = _Harness(tmp_path, monkeypatch)
    try:
        r = h.run_tray()
        assert r[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        assert h.events.active_cycle.film_mode is True
        assert not tray_active(tmp_path, os.getpid())

        r100 = h.send(100, tool_id=2, pose=(0.0, 0.0, 0.0))
        assert r100["func"] == 111
        assert h.bb.read("mode") == Mode.CALIBRATING_1
    finally:
        h.close()


# ===========================================================================
# 3. 回 10（需换针）-> 发 100 / 110(40905=2) 换针对刀，完成后可开新盘
# ===========================================================================

@pytest.mark.parametrize(("func", "expected_reply", "expected_mode"), [
    (100, 111, Mode.CALIBRATING_1),
    (110, 121, Mode.CALIBRATING_2),
])
def test_picking_reply_10_allows_tooltip_change_and_resume(tmp_path, monkeypatch, func, expected_reply, expected_mode):
    def vision_tc(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["work_action"] == "coarse":
            return {"observations": [_make_obs(15.0, 25.0)]}
        return {"fine_result": FineResult("ok", target_xyz=(15.0, 25.0, 0.0))}

    h = _Harness(
        tmp_path, monkeypatch,
        vision_handler=vision_tc,
        vision_overrides={"cap_ratio": 1.0, "tool_check_enabled": True,
                          "tool_check_min_attempts": 1, "tool_check_ratio": 0.5},
    )
    try:
        r = h.run_tray()
        assert r[-1]["func"] == 10
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("work_cycle") is None
        assert h.events.active_cycle.state == State.TOOL_CHANGE

        r_cal = h.send(func, tool_id=2, pose=(0.0, 0.0, 0.0))
        assert r_cal["func"] == expected_reply
        assert h.bb.read("mode") == expected_mode
        assert h.send(130, tool_id=2, pose=(0.0, 0.0, 0.0))["func"] == 130
        assert h.bb.read("mode") == Mode.IDLE

        assert h.send(1)["func"] == 1
        assert h.bb.read("mode") == Mode.PICKING
    finally:
        h.close()


# ===========================================================================
# 4. 业务失败码（82/99失败/131/152）一律锁存；99 忙碌、131 手动基准忙碌、界面中止不锁存
# ===========================================================================

def test_business_failure_codes_82_99_131_152_all_latch_and_recover_after_plc_init(tmp_path, monkeypatch):
    # (a) 相机标定失败 82 -> 锁存（原因含原始失败码 82）-> 模拟初始化恢复
    h = _Harness(tmp_path / "camcal_82", monkeypatch, camcal_outcome="fail")
    try:
        assert h.send(80, pose=(0.0, 0.0, 0.0))["func"] == 82
        assert h.bb.read("mode") == Mode.IDLE
        _assert_latched_blocks_all(h, expected_code=82)
        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()

    # (b) 工具偏移标定失败 99 -> 锁存（原因含原始失败码 99）-> 模拟初始化恢复
    h = _Harness(tmp_path / "tooloffset_99_fail", monkeypatch)
    try:
        h.camera.fail = True
        assert h.send(90, tool_id=1, pose=(0.0, 0.0, 0.0))["func"] == 99
        assert h.bb.read("mode") == Mode.IDLE
        h.camera.fail = False
        _assert_latched_blocks_all(h, expected_code=99)
        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()

    # (c) 换针对刀失败 131 -> 锁存（原因含原始失败码 131）-> 模拟初始化恢复
    h = _Harness(tmp_path / "tooltip_131", monkeypatch, tip_missing=True)
    try:
        assert h.send(100, tool_id=2, pose=(0.0, 0.0, 0.0))["func"] == 131
        assert h.bb.read("mode") == Mode.IDLE
        _assert_latched_blocks_all(h, expected_code=131)
        h.tip_missing = False
        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()

    # (d) 挑取精度标定失败 152 -> 锁存（原因含原始失败码 152）-> 模拟初始化恢复
    h = _Harness(tmp_path / "pickacc_152", monkeypatch)
    try:
        assert h.send(150, pickacc_tool_id=1)["func"] == 150
        h.camera.fail = True
        assert h.send(155, pickacc_tool_id=1, pose=(0.0, 0.0, 0.0))["func"] == 152
        assert h.bb.read("mode") == Mode.IDLE
        h.camera.fail = False
        _assert_latched_blocks_all(h, expected_code=152)
        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()


def test_busy_99_and_busy_131_and_ui_abort_do_not_latch(tmp_path, monkeypatch):
    # 手动 BASELINE 中发 90 回 99（忙碌）、发 100(40905=3) 回 131（手动基准忙碌）均不锁存；界面结束后可直接发 1
    h = _Harness(tmp_path / "busy_no_latch", monkeypatch)
    try:
        h.bb.write("mode", Mode.BASELINE, "test")
        fake_baseline = SimpleNamespace(closed=False)
        h.events.baseline_session = fake_baseline
        assert h.send(90, tool_id=1)["func"] == 99
        assert h.bb.read("mode") == Mode.BASELINE
        assert h.bb.read("fault_latched") is False
        assert h.send(100, tool_id=3)["func"] == 131
        assert h.bb.read("mode") == Mode.BASELINE
        assert h.bb.read("fault_latched") is False
        # 界面主动结束 BASELINE（非 PLC 请求）-> 不触发锁存，可直接开新盘
        fake_baseline.closed = True
        assert h.send(1)["func"] == 1
        assert h.bb.read("mode") == Mode.PICKING
    finally:
        h.close()

    # 挑取精度界面主动 abort（非 PLC 请求）-> 不触发锁存，可直接发 100
    h = _Harness(tmp_path / "pickacc_ui_abort", monkeypatch)
    try:
        assert h.send(150, pickacc_tool_id=1)["func"] == 150
        assert h.bb.read("mode") == Mode.PICK_ACCURACY
        send_ui_command(tmp_path / "pickacc_ui_abort", "abort")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and h.bb.read("mode") != Mode.IDLE:
            h.clock.tick_once()
            time.sleep(0.002)
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("fault_latched") is False
        assert h.send(100, tool_id=2, pose=(0.0, 0.0, 0.0))["func"] == 111
    finally:
        h.close()


# ===========================================================================
# 5. 回归：流程进行中拒绝其他流程 + 故障锁存（999）+ 模拟 PLC 初始化解除
# ===========================================================================

def test_picking_mid_flow_rejects_100_latches_and_recovers_after_plc_init(tmp_path, monkeypatch):
    def vision_with_target(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["work_action"] == "coarse":
            return {"observations": [_make_obs(15.0, 25.0)]}
        return {"fine_result": FineResult("ok", target_xyz=(15.0, 25.0, 0.0))}

    h = _Harness(tmp_path, monkeypatch, vision_handler=vision_with_target)
    try:
        r1 = h.send(1)
        assert r1["func"] == 1
        r2 = h.send(20, pose=r1["coordinates"]["scan_xyz"])
        assert r2["func"] == 1
        assert h.bb.read("work_cycle").state == State.WAIT_FINE

        # WAIT_FINE 中收 100 被拒回 999 并进入故障锁存
        r_rej = h.send(100, tool_id=2)
        assert r_rej["func"] == 999
        _assert_latched_blocks_all(h)

        # 模拟 PLC 初始化（重启主程序）后恢复正常
        h.simulate_plc_init()
        assert h.bb.read("fault_latched") is False
        assert h.send(100, tool_id=2, pose=(0.0, 0.0, 0.0))["func"] == 111
    finally:
        h.close()


def test_tooloffset_mid_flow_100_tool2_rejects_latches_and_recovers(tmp_path, monkeypatch):
    h = _Harness(tmp_path, monkeypatch)
    try:
        assert h.send(90, tool_id=1, pose=(0.0, 0.0, 0.0))["func"] == 90
        assert h.bb.read("mode") == Mode.TOOL_OFFSET

        # 工具偏移中收 100(40905=2) 仍按 CheckToolID 原逻辑拒回 999，并触发锁存
        r_bad = h.send(100, tool_id=2)
        assert r_bad["func"] == 999
        assert "40905" in (r_bad["diagnostic"] or {}).get("what", "")
        _assert_latched_blocks_all(h)

        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()


def test_each_flow_999_latches_and_recovers_after_plc_init(tmp_path, monkeypatch):
    # (1) 挑毛中途采图异常回 999
    h = _Harness(tmp_path / "f_picking", monkeypatch)
    try:
        r1 = h.send(1)
        h.camera.fail = True
        assert h.send(20, pose=r1["coordinates"]["scan_xyz"])["func"] == 999
        _assert_latched_blocks_all(h)
        h.camera.fail = False
        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()

    # (2) 相机标定中途读坐标失败回 999（内部清会话回 IDLE，但 PLC 被锁存拦截）
    h = _Harness(tmp_path / "f_camcal", monkeypatch)
    try:
        assert h.send(80, pose=(0.0, 0.0, 0.0))["func"] == 80
        assert h.bb.read("mode") == Mode.CAMERA_CALIBRATING
        h.plc.fail_actual = True
        assert h.send(80)["func"] == 999
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("camcal_session") is None
        h.plc.fail_actual = False
        _assert_latched_blocks_all(h)
        h.simulate_plc_init()
        assert h.send(80, pose=(0.0, 0.0, 0.0))["func"] == 80
    finally:
        h.close()

    # (3) 挑取精度错序功能码回 999
    h = _Harness(tmp_path / "f_pickacc", monkeypatch)
    try:
        assert h.send(150, pickacc_tool_id=1)["func"] == 150
        assert h.send(156, pickacc_tool_id=1)["func"] == 999
        assert h.bb.read("mode") == Mode.IDLE
        _assert_latched_blocks_all(h)
        h.simulate_plc_init()
        assert h.send(150, pickacc_tool_id=1)["func"] == 150
    finally:
        h.close()

    # (4) 换针对刀非法 40905 回 999
    h = _Harness(tmp_path / "f_tooltip", monkeypatch)
    try:
        assert h.send(100, tool_id=9)["func"] == 999
        _assert_latched_blocks_all(h)
        h.simulate_plc_init()
        assert h.send(100, tool_id=2, pose=(0.0, 0.0, 0.0))["func"] == 111
    finally:
        h.close()

    # (5) 未知功能码回 999
    h = _Harness(tmp_path / "f_unknown", monkeypatch)
    try:
        assert h.send(777)["func"] == 999
        _assert_latched_blocks_all(h)
        h.simulate_plc_init()
        assert h.send(1)["func"] == 1
    finally:
        h.close()
