"""T141：主流程一盘结束回 9 后，PLC 直接发 1 开下一盘（无需 PLC 初始化）测试。

覆盖：
a) 完整一盘 → 回 9 → 发 1 → 回 1 且为第一个扫描位，新盘号=旧盘号+1，WorkCycle 为新对象、所有盘级状态复位；
   接着第二盘完整跑完 → 回 9；
b) 回 10（TOOL_CHANGE）后发 1 → 999；DONE 下发 20 / 60 → 999；
c) 菲林模式下 a) 同样成立，且菲林开关在第二盘开始时被重新读取（中途改文件能生效）；
d) summary / tray_end 每盘只写一次；
e) 界面：盘号变化 / tray_start_at 变大触发 clear_all_images，旧图被过滤、新图正常显示，
   且不影响 PLC 初始化触发的现有逻辑。
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from types import SimpleNamespace
from typing import Any

from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock
import numpy as np
from PIL import Image
import pytest

from nest_clear.config import load_config
from nest_clear.film_mode import read_mode, tray_active, write_mode
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.flow.work_cycle import State
from nest_clear.paths import live_image_file, main_status_file
from nest_clear.record.events import EventRecorder
from nest_clear.record.summary import TraySummary
from nest_clear.ui import app as ui_app
from nest_clear.ui.model import WAITING_IMAGE_TEXT, detect_tray_change
from nest_clear.vision.detector import ModuleTarget, PixelTarget
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import load_calibration
from nest_clear.vision.hair import HairCandidate
from nest_clear.vision.hair_integration import Observation

ROOT = Path(__file__).resolve().parents[1]


def _make_obs(x: float, y: float = 0.0, area: float = 50.0, status: str = "eligible") -> Observation:
    u, v = int(300 + x * 10), int(300 + y * 10)
    candidate = HairCandidate(
        (u, v),
        None,
        ((u - 10, v - 5), (u + 10, v - 5), (u + 10, v + 5), (u - 10, v + 5)),
        (u - 10, v - 5, u + 10, v + 5),
        (u, v),
        20,
        400,
        0.4,
        0.6,
        None,
        "test",
    )
    return Observation(
        ModuleTarget(PixelTarget(u, v, 0.9), (x, y, 0.0)),
        (x, y, 0.0),
        candidate,
        3.0,
        area,
        None,
        status=status,
    )


class _FakePlcWorker(AsyncRequestWorker):
    """内存 PLC worker：按队列返回请求并收集应答。"""

    name = "plc"

    def __init__(self) -> None:
        super().__init__()
        self.pending_request: tuple[int, int, int | None] = (0, 0, None)
        self.actual_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.replies: list[dict[str, Any]] = []

    def execute(self, payload: dict[str, Any]) -> Any:
        op = payload["operation"]
        if op == "request":
            return (*self.pending_request, None)
        if op == "actual":
            return self.actual_pose
        if op == "reply":
            self.replies.append(dict(payload))
            return payload["func"]
        raise AssertionError(f"未知 PLC 操作：{op}")


class _FakeCameraWorker(AsyncRequestWorker):
    name = "camera"

    def execute(self, payload: dict[str, Any]) -> Any:
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        meta = {"pc_time_after": time.time()}
        return image, meta


class _FakeVisionWorker(AsyncRequestWorker):
    name = "vision"

    def __init__(self, handler: Any) -> None:
        super().__init__()
        self.handler = handler

    def execute(self, payload: dict[str, Any]) -> Any:
        return self.handler(payload)


class _Harness:
    """进程内行为树测试夹具，完整运行 WaitRequest → WorkRequest → Vision → CommitReply。"""

    def __init__(self, tmp_path: Path, vision_handler: Any, *, vision_overrides: dict[str, Any] | None = None) -> None:
        self.tmp_path = tmp_path
        cal_dir = tmp_path / "calibration"
        shutil.copytree(ROOT / "config/calibration/examples", cal_dir)
        cfg = load_config(ROOT / "config/nest_clear.yaml")
        vision_cfg = replace(
            cfg.vision,
            calibration=str(cal_dir / "camera.yaml"),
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
            tools=((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
            vision=vision_cfg,
            tool_calibration=replace(cfg.tool_calibration, enabled=False, directory=str(cal_dir)),
        )
        from calibration_fixtures import seed_chain, write_camera
        camera_path = write_camera(cal_dir / 'camera.yaml')
        seed_chain(cal_dir, camera_path, self.config.tools)
        self.path = [(10.0, 20.0, 0.0), (30.0, 40.0, 0.0)]
        self.calibration = load_calibration(cal_dir / "camera.yaml")
        self.events = EventRecorder(tmp_path, machine_id=self.config.machine_id, run=True)
        self.summary = TraySummary(self.events)
        self.tracker = RequestTracker(0)
        self.plc = _FakePlcWorker()
        self.camera = _FakeCameraWorker()
        self.vision = _FakeVisionWorker(vision_handler)
        self.board = WorldBoard()
        self.clock = BTClock(self.board)
        for worker in (self.plc, self.camera, self.vision):
            self.clock.attach_worker(worker)
        self.handle = self.clock.submit(
            build_batch(
                self.board,
                self.config,
                self.path,
                self.tracker,
                self.events,
                calibration=self.calibration,
            )
        )
        self._task_id = 0

    @property
    def bb(self) -> Any:
        return self.handle.batch.blackboard

    def send(self, func: int, pose: tuple[float, float, float] | None = None) -> dict[str, Any]:
        self._task_id += 1
        if pose is not None:
            self.plc.actual_pose = pose
        before = len(self.plc.replies)
        self.plc.pending_request = (self._task_id, func, None)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self.clock.tick_once()
            if len(self.plc.replies) > before and not self.events.request_pending:
                # 多 tick 一次让 CommitReply 后回到 WaitRequest
                self.clock.tick_once()
                return self.plc.replies[-1]
            time.sleep(0.001)
        raise TimeoutError(f"等待功能码 {func} 应答超时")

    def run_tray(self) -> list[dict[str, Any]]:
        """驱动完整一盘（从发 1 开始直到回 9 或 10 或 999）。"""
        replies: list[dict[str, Any]] = []
        reply = self.send(1)
        replies.append(reply)
        for _ in range(40):
            code = reply["func"]
            if code in (9, 10, 999):
                return replies
            if code == 1:
                pose = reply["coordinates"]["scan_xyz"]
                reply = self.send(20, pose=pose)
            elif code == 3:
                reply = self.send(60)
            elif code == 60:
                reply = self.send(1)
            else:
                raise AssertionError(f"未预期应答码：{code}")
            replies.append(reply)
        raise AssertionError("盘内步数超限")

    def read_events(self) -> list[dict[str, Any]]:
        path = self.events.run_directory / "events.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def read_summaries(self) -> list[dict[str, Any]]:
        path = self.events.run_directory / "summary.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def close(self) -> None:
        self.clock.shutdown()


def _tray_seq(tray_id: str) -> int:
    return int(tray_id.rsplit("_", 1)[1])


# ---------------------------------------------------------------------------
# a) & d) 完整一盘 -> 回 9 -> 发 1 -> 开新盘（状态复位、盘号+1）-> 第二盘跑完回 9
# ---------------------------------------------------------------------------

def test_next_tray_without_init_full_two_trays_and_single_summary(tmp_path):
    """回 9 后直接发 1 开新盘：盘号递增、WorkCycle 焕新、盘级状态复位、summary/tray_end 每盘只写一次。"""
    picked_per_tray: dict[str, bool] = {}

    def vision(payload: dict[str, Any]) -> dict[str, Any]:
        cycle = payload["cycle"]
        if payload["work_action"] == "coarse":
            # 每盘第 0 视野首拍返回 1 个目标，挑完复拍为空；第 1 视野直接为空。
            if cycle.view_index == 0 and not picked_per_tray.get(cycle.tray, False):
                return {"observations": [_make_obs(15.0, 25.0)]}
            return {"observations": []}
        picked_per_tray[cycle.tray] = True
        return {"fine_result": FineResult("ok", target_xyz=(15.0, 25.0, 0.0))}

    h = _Harness(tmp_path, vision)
    try:
        # 第一盘完整跑完 -> 回 9
        r1 = h.run_tray()
        assert r1[0]["func"] == 1
        assert r1[0]["coordinates"]["scan_xyz"] == h.path[0]
        assert any(r["func"] == 3 for r in r1)
        assert r1[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("work_cycle") is None

        cycle1 = h.events.active_cycle
        assert cycle1 is not None
        assert cycle1.state == State.DONE
        assert len(cycle1.attempted) == 1
        assert len(cycle1.attempts_ledger) == 1
        tray1_id = cycle1.tray
        assert tray1_id.endswith("_0001")
        assert not tray_active(tmp_path, os.getpid())

        # 人为写入残留盘级字段，验证开新盘时会全部复位
        h.bb.write("fine_render_data", {"stale": True}, "test")
        h.bb.write("targets", ["stale"], "test")
        h.bb.write("attempted", ["stale"], "test")
        h.bb.write("view_picks", 7, "test")

        # 回 9 后直接发 1（不经 PLC 初始化）
        first_of_tray2 = h.send(1)
        assert first_of_tray2["func"] == 1
        assert first_of_tray2["coordinates"]["scan_xyz"] == h.path[0]
        assert h.bb.read("mode") == Mode.PICKING

        cycle2 = h.bb.read("work_cycle")
        assert cycle2 is not cycle1
        assert cycle2.state == State.WAIT_COARSE
        assert cycle2.view_index == 0
        assert cycle2.n0 is None
        assert cycle2.red_count == 0
        assert cycle2.attempt_count == 0
        assert cycle2.coarse_shots == 0
        assert cycle2.attempted == ()
        assert cycle2.attempts_ledger == []
        assert cycle2.identities == {}
        assert h.bb.read("fine_render_data") is None
        assert h.bb.read("targets") == []
        assert h.bb.read("attempted") == []
        assert h.bb.read("view_picks") == 0
        assert h.bb.read("next_index") == 1
        assert h.bb.read("reply_coordinates") == {"scan_xyz": h.path[0]}

        tray2_id = cycle2.tray
        assert _tray_seq(tray2_id) == _tray_seq(tray1_id) + 1
        assert tray_active(tmp_path, os.getpid())

        # 第二盘继续跑完 -> 回 9
        reply = first_of_tray2
        r2 = [reply]
        while reply["func"] not in (9, 10, 999):
            if reply["func"] == 1:
                reply = h.send(20, pose=reply["coordinates"]["scan_xyz"])
            elif reply["func"] == 3:
                reply = h.send(60)
            elif reply["func"] == 60:
                reply = h.send(1)
            r2.append(reply)
        assert r2[-1]["func"] == 9
        assert any(r["func"] == 3 for r in r2)
        assert cycle2.state == State.DONE
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("work_cycle") is None

        # d) summary 与 tray_end 每盘只写一次，且事件中记录了 tray_start 与回 9 后直接开新盘
        summaries = h.read_summaries()
        assert [s["tray_id"] for s in summaries] == [tray1_id, tray2_id]
        assert all(s["status"] == "normal" for s in summaries)

        events = h.read_events()
        tray_ends = [e for e in events if e["event"] == "tray_end"]
        assert [e["tray_id"] for e in tray_ends] == [tray1_id, tray2_id]

        tray_starts = [e for e in events if e["event"] == "tray_start"]
        assert [e["tray_id"] for e in tray_starts] == [tray1_id, tray2_id]
        assert tray_starts[0]["reason"] == "start"
        assert tray_starts[1]["reason"] == "restart_without_init"
        assert tray_starts[1]["previous_tray_id"] == tray1_id

        restarts = [e for e in events if e["event"] == "tray_restart_without_init"]
        assert len(restarts) == 1
        assert restarts[0]["previous_tray_id"] == tray1_id
        assert restarts[0]["tray_id"] == tray2_id

        # main_status.json 写出第二盘的 tray_id 与 tray_start_at
        status = json.loads(main_status_file(tmp_path).read_text(encoding="utf-8"))
        assert status["tray_id"] == tray2_id
        assert isinstance(status["tray_start_at"], float) and status["tray_start_at"] > 0
    finally:
        h.close()


# ---------------------------------------------------------------------------
# b) 回 10 后发 1 -> 999；DONE 下发 20 / 60 -> 999
# ---------------------------------------------------------------------------

def test_tool_change_rejects_func_1_and_done_rejects_non_1(tmp_path):
    """T179 更新：回 9 / 回 10 后回到 IDLE，20 / 60 仍回 999，1 可正常开新盘。"""
    # 先测试回 9 后发 20 / 60 -> 999，再发 1 开新盘
    h_done = _Harness(tmp_path / "done_case", lambda payload: {"observations": []})
    try:
        r = h_done.run_tray()
        assert r[-1]["func"] == 9
        assert h_done.bb.read("mode") == Mode.IDLE
        assert h_done.bb.read("work_cycle") is None
        assert h_done.events.active_cycle.state == State.DONE
        assert h_done.send(20, pose=h_done.path[0])["func"] == 999
        assert h_done.send(60)["func"] == 999
        assert h_done.bb.read("work_cycle") is None
        # T179 故障锁存：回 999 后发 1 仍回 999，须 PLC 重新初始化
        assert h_done.bb.read("fault_latched") is True
        r_new = h_done.send(1)
        assert r_new["func"] == 999
    finally:
        h_done.close()

    # 再测试回 10（TOOL_CHANGE）后回到 IDLE：20 / 60 仍回 999，且不创建新 WorkCycle
    def vision_tool_change(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["work_action"] == "coarse":
            # 同一目标持续存在，触发换工具判定
            return {"observations": [_make_obs(15.0, 25.0)]}
        return {"fine_result": FineResult("ok", target_xyz=(15.0, 25.0, 0.0))}

    h_tc = _Harness(
        tmp_path / "tool_change_case",
        vision_tool_change,
        vision_overrides={"cap_ratio": 1.0, "tool_check_enabled": True,
                          "tool_check_min_attempts": 1, "tool_check_ratio": 0.5},
    )
    try:
        r_tc = h_tc.run_tray()
        assert r_tc[-1]["func"] == 10
        assert h_tc.bb.read("mode") == Mode.IDLE
        assert h_tc.bb.read("work_cycle") is None
        tc_cycle = h_tc.events.active_cycle
        assert tc_cycle.state == State.TOOL_CHANGE
        film_event = next(e for e in h_tc.read_events() if e["event"] == "film_mode_tray")
        assert film_event["tool_check_disabled"] is False

        for code in (20, 60):
            resp = h_tc.send(code, pose=h_tc.path[0])
            assert resp["func"] == 999
            assert h_tc.bb.read("work_cycle") is None
            assert h_tc.bb.read("mode") == Mode.IDLE
    finally:
        h_tc.close()


# ---------------------------------------------------------------------------
# c) 菲林模式下回 9 后直接发 1 开新盘，且第二盘重新读取菲林开关
# ---------------------------------------------------------------------------

def test_film_mode_next_tray_and_rereads_switch(tmp_path):
    """菲林模式下回 9 后发 1 照常开新盘，中途修改 film_mode.json 在下一盘立即生效。"""
    from nest_clear import exposure_gate_mode

    write_mode(tmp_path, True)
    exposure_gate_mode.write_mode(tmp_path, True)

    def vision(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["work_action"] == "coarse":
            return {"observations": []}
        return {"fine_result": FineResult("fine_empty")}

    h = _Harness(tmp_path, vision)
    try:
        # 第一盘：菲林模式开启
        r1 = h.run_tray()
        assert r1[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        assert h.bb.read("work_cycle") is None
        cycle1 = h.events.active_cycle
        assert cycle1.film_mode is True
        assert cycle1.exposure_gate is False
        assert getattr(cycle1, "film_calibration", None) is not None
        assert not tray_active(tmp_path, os.getpid())

        # 第二盘仍在菲林模式下直接开新盘
        r2 = h.run_tray()
        assert r2[0]["func"] == 1
        assert r2[0]["coordinates"]["scan_xyz"] == h.path[0]
        assert r2[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        cycle2 = h.events.active_cycle
        assert cycle2 is not cycle1
        assert cycle2.film_mode is True
        assert cycle2.exposure_gate is False
        assert _tray_seq(cycle2.tray) == _tray_seq(cycle1.tray) + 1

        # 两盘间隙修改菲林开关为关闭，第三盘直接发 1 时应重新读取并关闭菲林模式
        write_mode(tmp_path, False)
        assert read_mode(tmp_path) is False
        r3 = h.run_tray()
        assert r3[0]["func"] == 1
        assert r3[-1]["func"] == 9
        assert h.bb.read("mode") == Mode.IDLE
        cycle3 = h.events.active_cycle
        assert cycle3 is not cycle2
        assert cycle3.film_mode is False
        assert cycle3.exposure_gate is True
        assert getattr(cycle3, "film_calibration", None) is None
        assert _tray_seq(cycle3.tray) == _tray_seq(cycle2.tray) + 1

        summaries = h.read_summaries()
        assert [s["tray_id"] for s in summaries] == [cycle1.tray, cycle2.tray, cycle3.tray]
        events = h.read_events()
        film_events = [e for e in events if e["event"] == "film_mode_tray"]
        assert [(e["tray"], e["enabled"]) for e in film_events] == [
            (cycle1.tray, True),
            (cycle2.tray, True),
            (cycle3.tray, False),
        ]
        assert all(e["tool_check_disabled"] is True for e in film_events)
        gate_events = [e for e in events if e["event"] == "exposure_gate_tray"]
        assert [(e["tray"], e["enabled"]) for e in gate_events] == [
            (cycle1.tray, False), (cycle2.tray, False), (cycle3.tray, True),
        ]
        assert [e["exposure_gate"] for e in events if e["event"] == "tray_start"] == [False, False, True]
    finally:
        h.close()


# ---------------------------------------------------------------------------
# e) 界面：盘号变化 / tray_start_at 变大触发 clear_all_images（沿用 T137 方式）
# ---------------------------------------------------------------------------

class _FakeCanvas:
    def __init__(self) -> None:
        self.items: list[Any] = []
        self.image: Any = "old_photo"

    def delete(self, _tag: Any) -> None:
        self.items.clear()

    def winfo_width(self) -> int:
        return 600

    def winfo_height(self) -> int:
        return 400

    def create_text(self, x: float, y: float, **kwargs: Any) -> None:
        self.items.append(("text", x, y, kwargs))

    def create_image(self, x: float, y: float, **kwargs: Any) -> None:
        self.items.append(("image", x, y, kwargs))


class _FakePicture:
    def __init__(self, path: Path, *, keep_on_missing: bool = False) -> None:
        self.path = path
        self.min_mtime_ns = 0
        self.plc_init_at = None
        self.empty_text = "暂无图像"
        self.mtime = None
        self.image = None
        self.photo = None
        self.shown_path = None
        self.results: queue.Queue[Any] = queue.Queue()
        self.busy = False
        self.size = None
        self.aspect_changed = None
        self.keep_on_missing = keep_on_missing
        self.config_state: dict[str, Any] = {"image": "", "text": "暂无图像"}
        self._zoom_top = None
        self._zoom_canvas = None

    def winfo_width(self) -> int:
        return 120

    def winfo_height(self) -> int:
        return 90

    def configure(self, **kwargs: Any) -> None:
        self.config_state.update(kwargs)

    config = configure

    def clear_for_plc_init(self, plc_init_at: float | None) -> None:
        return ui_app.Picture.clear_for_plc_init(self, plc_init_at)

    def poll(self) -> None:
        return ui_app.Picture.poll(self)


def _write_png(path: Path, color: tuple[int, int, int], mtime_s: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color=color).save(path, format="PNG")
    os.utime(path, (mtime_s, mtime_s))


def test_detect_tray_change_pure():
    assert detect_tray_change({}, None, None) == (False, None, None)
    assert detect_tray_change(None, None, None) == (False, None, None)

    # 首次看到第一盘（带 tray_start_at）-> 触发并记录
    trig, tid, tat = detect_tray_change({"tray_id": "2026-12-01_0001", "tray_start_at": 1000.0}, None, None)
    assert (trig, tid, tat) == (True, "2026-12-01_0001", 1000.0)

    # 稳态轮询不重复触发
    trig, tid, tat = detect_tray_change({"tray_id": "2026-12-01_0001", "tray_start_at": 1000.0}, tid, tat)
    assert (trig, tid, tat) == (False, "2026-12-01_0001", 1000.0)

    # 临时读不到 main_status.json -> 不误清、不丢状态
    assert detect_tray_change({}, tid, tat) == (False, "2026-12-01_0001", 1000.0)

    # 不经 PLC 初始化开启第二盘（盘号变化且 tray_start_at 变大）-> 触发
    trig, tid, tat = detect_tray_change({"tray_id": "2026-12-01_0002", "tray_start_at": 1050.0}, tid, tat)
    assert (trig, tid, tat) == (True, "2026-12-01_0002", 1050.0)


def test_ui_tray_change_clears_all_images_and_filters_old_files(tmp_path, monkeypatch):
    class ImmediateThread:
        def __init__(self, target: Any, daemon: bool = True) -> None:
            self.target = target

        def start(self) -> None:
            self.target()

    monkeypatch.setattr(threading, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_app.ImageTk, "PhotoImage", lambda img, **_kw: ("photo", img.size))

    latest_path = live_image_file(tmp_path, "latest")
    roi_path = live_image_file(tmp_path, "depthcal_roi")
    _write_png(latest_path, (200, 10, 10), mtime_s=2005.0)
    _write_png(roi_path, (10, 10, 200), mtime_s=2005.0)

    pic_home = _FakePicture(latest_path)
    pic_cone = _FakePicture(live_image_file(tmp_path, "tooloffset_cone_curve"))
    pic_depth = _FakePicture(roi_path)

    ui = object.__new__(ui_app.App)
    ui.directory = tmp_path
    ui.started_at_ns = 0
    ui._plc_init_seq = None
    ui._plc_init_at = None
    ui._tray_id = None
    ui._tray_start_at = None
    ui._last_main = {"depthcal": {"label": "P1", "z": 10.0}}
    ui._depth_fonts = {"body": ("Sans", 10)}
    ui.pictures = [pic_home, pic_depth]
    ui.all_pictures = [pic_home, pic_cone, pic_depth]
    ui.offset_cone_curve = pic_cone
    ui.depth_roi_pic = pic_depth

    zoom_canvas = _FakeCanvas()
    info_label = SimpleNamespace(props={}, config=lambda **kw: info_label.props.update(kw))
    ui._depth_zoom = {
        "top": SimpleNamespace(winfo_exists=lambda: True),
        "canvas": zoom_canvas,
        "info": info_label,
        "mode": "roi",
        "img_sig": 123,
        "pil_image": object(),
        "draw_sig": (123, 600, 400, "roi"),
    }

    # 1) PLC 初始化在 2000.0，第一盘在 2002.0 开始，2005.0 拍了图
    assert ui.check_plc_init({"plc_init_seq": 1, "plc_init_at": 2000.0}) is True
    assert ui.check_tray_change({"tray_id": "2026-12-01_0001", "tray_start_at": 2002.0}) is True
    pic_home.poll()
    assert pic_home.image is not None
    assert pic_home.config_state["text"] == ""

    # 2) 不经 PLC 初始化（supervisor 无变化），第二盘在 2010.0 开始 -> 触发 clear_all_images
    assert ui.check_plc_init({"plc_init_seq": 1, "plc_init_at": 2000.0}) is False
    assert ui.check_tray_change({"tray_id": "2026-12-01_0002", "tray_start_at": 2010.0}) is True
    for p in (pic_home, pic_cone, pic_depth):
        assert p.image is None and p.photo is None
        assert p.config_state["text"] == WAITING_IMAGE_TEXT
        assert p.plc_init_at == 2010.0
    assert zoom_canvas.image is None
    assert any(item[0] == "text" and item[3].get("text") == WAITING_IMAGE_TEXT for item in zoom_canvas.items)

    # 旧图（mtime=2005.0 <= 2010.0）保留在磁盘但不会被重新显示
    pic_home.poll()
    assert pic_home.image is None
    assert latest_path.is_file()
    assert ui._depth_zoom_source("roi") == (None, None, None)

    # 第二盘新图（mtime=2020.0 > 2010.0）到来后正常显示
    _write_png(latest_path, (10, 200, 10), mtime_s=2020.0)
    pic_home.poll()
    assert pic_home.image is not None
    assert pic_home.config_state["text"] == ""

    # 3) 之后若再次 PLC 初始化（2030.0），现有逻辑仍然生效且 cutoff 推进到 2030.0
    assert ui.check_plc_init({"plc_init_seq": 2, "plc_init_at": 2030.0}) is True
    assert pic_home.image is None
    assert pic_home.plc_init_at == 2030.0
