"""T113：PLC 实时坐标稳定读取（comm/position.py 与各流程）测试。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import threading

import numpy as np
import pytest
from autoweaver.motion_policy.nodes.node import Status
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock

from nest_clear.comm import (
    DEFAULT_SETTLE_CONFIG,
    PositionSettler,
    load_contract,
    read_stable_position,
)
from nest_clear.config import load_config
from nest_clear.flow.calibration import calibration_branch, finish_branch
from nest_clear.flow.camera_calibration import camera_branch
from nest_clear.flow.leaves import CheckArrival, SettlePosition
from nest_clear.record.events import EventRecorder


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.now += max(0.0, float(dt))


class _JitterIO:
    """模拟 PLC 到位后前 settle_after_s 秒在 ±amp 内抖动，之后稳定在 stable_xyz。"""

    def __init__(
        self,
        clock: _FakeClock,
        stable_xyz: tuple[float, float, float],
        *,
        settle_after_s: float = 0.3,
        amp_mm: float = 0.05,
        always_unstable: bool = False,
    ) -> None:
        self.clock = clock
        self.t0 = clock.now
        self.stable_xyz = tuple(float(v) for v in stable_xyz)
        self.settle_after_s = settle_after_s
        self.amp_mm = amp_mm
        self.always_unstable = always_unstable
        self.calls = 0

    def read_real32_block(self, address: int, count: int) -> list[float]:
        assert count == 3
        self.calls += 1
        elapsed = self.clock.now - self.t0
        if self.always_unstable or elapsed < self.settle_after_s:
            sign = 1.0 if self.calls % 2 else -1.0
            return [v + sign * self.amp_mm for v in self.stable_xyz]
        return list(self.stable_xyz)

    def execute(self, payload: dict) -> list[float]:
        assert payload == {"operation": "actual"}
        return self.read_real32_block(40911, 3)


class _PlcWorker(AsyncRequestWorker):
    name = "plc"

    def __init__(self, handler) -> None:
        super().__init__()
        self.handler = handler

    def execute(self, payload: dict):
        return self.handler(payload)


class _Blackboard:
    def __init__(self, data: dict) -> None:
        self.data = dict(data)

    def read(self, key: str, default=None):
        return self.data.get(key, default)

    def write(self, key: str, value, source: str = "") -> None:
        self.data[key] = value


class _Events:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict]] = []

    def emit(self, name: str, **fields) -> None:
        self.records.append((name, fields))


def _tick_node(node, plc_handler, clock: _FakeClock, step_s: float = 0.01, max_ticks: int = 500) -> Status:
    import time

    board = WorldBoard()
    bt_clock = BTClock(board)
    bt_clock.attach_worker(_PlcWorker(plc_handler))
    node._board = board
    try:
        for _ in range(max_ticks):
            bt_clock.tick_once()
            status = node.tick(board.snapshot(), None)
            if status != Status.RUNNING:
                return status
            clock.sleep(step_s)
            time.sleep(0.001)
    finally:
        bt_clock.shutdown()
    raise AssertionError("行为树节点未在限定 tick 内完成")


# ---------------------------------------------------------------------------
# 1. 公共函数 read_stable_position 与 PositionSettler 单元测试
# ---------------------------------------------------------------------------


def test_read_stable_position_waits_past_jitter_then_returns_stable_mean():
    contract = load_contract("config/plc_contract.yaml")
    clock = _FakeClock()
    stable = (120.5, 65.25, -8.1)
    io = _JitterIO(clock, stable, settle_after_s=0.3, amp_mm=0.05)

    xyz, diag = read_stable_position(io, contract, clock=clock, sleep=clock.sleep)

    assert xyz == pytest.approx(stable, abs=1e-6)
    assert diag.timed_out is False
    assert diag.stable is True
    assert diag.in_tolerance is True
    assert diag.wait_s >= 0.3
    assert diag.sample_count >= DEFAULT_SETTLE_CONFIG["settle_samples"]
    assert all(r <= DEFAULT_SETTLE_CONFIG["jitter_tol_mm"] for r in diag.range_mm)


def test_read_stable_position_always_unstable_times_out_with_diagnostics():
    contract = load_contract("config/plc_contract.yaml")
    clock = _FakeClock()
    stable = (100.0, 50.0, -5.0)
    io = _JitterIO(clock, stable, amp_mm=0.05, always_unstable=True)

    xyz, diag = read_stable_position(io, contract, clock=clock, sleep=clock.sleep)

    assert diag.timed_out is True
    assert diag.stable is False
    assert diag.wait_s >= 1.0 - 1e-6
    assert diag.sample_count >= 4
    assert diag.max_range_mm == pytest.approx(0.10, abs=1e-6)
    assert xyz == pytest.approx(stable, abs=1e-6)


def test_read_stable_position_target_and_tolerance_gate():
    contract = load_contract("config/plc_contract.yaml")
    clock = _FakeClock()
    target = (130.0, 70.0, -5.0)
    t0 = clock.now

    def reader():
        # 前 0.25s 稳定在偏移 0.2mm 处，之后到位到 target
        if clock.now - t0 < 0.25:
            return [130.2, 70.0, -5.0]
        return list(target)

    xyz, diag = read_stable_position(
        reader,
        contract,
        target=target,
        tol_mm=0.05,
        clock=clock,
        sleep=clock.sleep,
    )

    assert xyz == pytest.approx(target, abs=1e-6)
    assert diag.timed_out is False
    assert diag.stable is True
    assert diag.in_tolerance is True
    assert diag.wait_s >= 0.25


def test_read_stable_position_out_of_target_tolerance_times_out():
    clock = _FakeClock()
    xyz, diag = read_stable_position(
        lambda: [130.5, 70.0, -5.0],
        target=(130.0, 70.0, -5.0),
        tol_mm=0.05,
        timeout_s=0.3,
        clock=clock,
        sleep=clock.sleep,
    )
    assert xyz == pytest.approx((130.5, 70.0, -5.0), abs=1e-6)
    assert diag.stable is True
    assert diag.in_tolerance is False
    assert diag.timed_out is True


def test_read_stable_position_rejects_invalid_coordinates():
    clock = _FakeClock()
    with pytest.raises(ValueError, match="实时坐标无效"):
        read_stable_position(lambda: [1.0, float("nan"), 3.0], clock=clock, sleep=clock.sleep)


# ---------------------------------------------------------------------------
# 2. 生产挑毛 CheckArrival（抖动后稳定 + 一直不稳超时）
# ---------------------------------------------------------------------------


def test_check_arrival_jitter_then_settle_and_unstable_timeout():
    cfg = load_config("config/nest_clear.yaml")
    target = (120.0, 60.0, -5.0)

    # 2a. 前 0.3s ±0.05mm 抖动，之后稳定
    clock = _FakeClock()
    io = _JitterIO(clock, target, settle_after_s=0.3, amp_mm=0.05)
    events = _Events()
    bb = _Blackboard({"task_id": 11, "work_action": "coarse", "scan": target})
    node = CheckArrival(WorldBoard(), cfg, events, clock=clock)
    node.set_blackboard(bb)

    assert _tick_node(node, io.execute, clock) == Status.SUCCESS
    assert bb.read("actual") == pytest.approx(target, abs=1e-6)
    assert bb.read("arrival_ok") is True
    ev_name, ev = events.records[-1]
    assert ev_name == "arrival"
    assert ev["timed_out"] is False
    assert ev["wait_s"] >= 0.3
    assert ev["sample_count"] >= 4
    assert ev["max_range_mm"] <= 0.02

    # 2b. 一直不稳 -> 超时记录 arrival_warning，禁止向下游发布坐标
    clock2 = _FakeClock()
    io2 = _JitterIO(clock2, target, amp_mm=0.05, always_unstable=True)
    events2 = _Events()
    bb2 = _Blackboard({"task_id": 12, "work_action": "fine", "scan": target})
    node2 = CheckArrival(WorldBoard(), cfg, events2, clock=clock2)
    node2.set_blackboard(bb2)

    assert _tick_node(node2, io2.execute, clock2) == Status.FAILURE
    assert bb2.read("actual") is None
    assert bb2.read("arrival_ok") is False
    ev_name2, ev2 = events2.records[-1]
    assert ev_name2 == "arrival_warning"
    assert ev2["timed_out"] is True
    assert ev2["stable"] is False
    assert ev2["max_range_mm"] > 0.02
    assert ev2["sample_count"] >= 4


# ---------------------------------------------------------------------------
# 3. 通用 SettlePosition（80 相机标定、40905=2 换针对刀 100/110/130 共用）
# ---------------------------------------------------------------------------


def test_settle_position_node_handles_jitter_and_timeout_for_camcal_and_tooltip():
    cfg = load_config("config/nest_clear.yaml")
    target = (135.0, 72.0, -6.0)

    # 3a. 抖动后稳定，带 target 容差
    clock = _FakeClock()
    io = _JitterIO(clock, target, settle_after_s=0.3, amp_mm=0.05)
    events = _Events()
    arrivals = []
    bb = _Blackboard({"task_id": 21, "request_func": 80})
    node = SettlePosition(
        WorldBoard(),
        cfg,
        events,
        event_name="camcal_arrival",
        where="相机标定到位监督",
        target_fn=lambda _bb: target,
        tol_fn=lambda _bb: 0.05,
        on_settled=lambda _bb, res: arrivals.append(res.to_record()),
        clock=clock,
    )
    node.set_blackboard(bb)

    assert _tick_node(node, io.execute, clock) == Status.SUCCESS
    assert bb.read("actual") == pytest.approx(target, abs=1e-6)
    assert len(arrivals) == 1 and arrivals[0]["timed_out"] is False
    assert events.records[-1][0] == "camcal_arrival"
    assert events.records[-1][1]["wait_s"] >= 0.3
    assert events.records[-1][1]["sample_count"] >= 4
    assert events.records[-1][1]["max_range_mm"] <= 0.02

    # 3b. 一直不稳 -> 超时记录，禁止向下游发布坐标
    clock2 = _FakeClock()
    io2 = _JitterIO(clock2, target, amp_mm=0.05, always_unstable=True)
    events2 = _Events()
    bb2 = _Blackboard({"task_id": 22, "request_func": 130})
    node2 = SettlePosition(
        WorldBoard(),
        cfg,
        events2,
        event_name="tooltip_arrival",
        where="换针对刀130核对",
        target_fn=lambda _bb: target,
        tol_fn=lambda _bb: 0.05,
        clock=clock2,
    )
    node2.set_blackboard(bb2)

    assert _tick_node(node2, io2.execute, clock2) == Status.FAILURE
    assert bb2.read("actual") is None
    assert events2.records[-1][0] == "tooltip_arrival"
    assert events2.records[-1][1]["timed_out"] is True
    assert events2.records[-1][1]["stable"] is False
    assert events2.records[-1][1]["max_range_mm"] > 0.02


# ---------------------------------------------------------------------------
# 4. 手动对刀基准 BaselineSession._stable_position（抖动稳定 + 一直不稳报错）
# ---------------------------------------------------------------------------


def test_baseline_session_stable_position_waits_and_records():
    from nest_clear.baseline.session import BaselineSession

    cfg = load_config("config/nest_clear.yaml")
    fast_tool_offset = {**cfg.tool_offset, "settle_samples": 4, "settle_window_s": 0.06, "jitter_tol_mm": 0.02}
    cfg = replace(cfg, tool_offset=fast_tool_offset)

    # 4a. 前 3 次读取抖动 ±0.05mm，随后稳定
    target = (11.0, 22.0, -7.5)
    calls = {"n": 0}

    class _Plc:
        def execute(self, payload):
            assert payload == {"operation": "actual"}
            calls["n"] += 1
            if calls["n"] <= 3:
                sign = 1.0 if calls["n"] % 2 else -1.0
                return [v + sign * 0.05 for v in target]
            return list(target)

    events = _Events()
    sess = object.__new__(BaselineSession)
    sess.config = cfg
    sess.plc = _Plc()
    sess.stop = threading.Event()
    sess.events = events
    sess.tool = 1

    xyz = sess._stable_position()
    assert xyz == pytest.approx(list(target), abs=1e-6)
    ev_name, ev = events.records[-1]
    assert ev_name == "baseline_arrival"
    assert ev["timed_out"] is False
    assert ev["sample_count"] >= 7
    assert ev["max_range_mm"] <= 0.02

    # 4b. 一直抖动 -> 记录 baseline_arrival(timed_out=True) 并抛 ValueError
    class _UnstablePlc:
        def __init__(self):
            self.n = 0

        def execute(self, payload):
            self.n += 1
            sign = 1.0 if self.n % 2 else -1.0
            return [v + sign * 0.05 for v in target]

    events2 = _Events()
    sess.plc = _UnstablePlc()
    sess.events = events2
    with pytest.raises(ValueError, match="不稳定"):
        sess._stable_position()
    ev_name2, ev2 = events2.records[-1]
    assert ev_name2 == "baseline_arrival"
    assert ev2["timed_out"] is True
    assert ev2["max_range_mm"] > 0.02


# ---------------------------------------------------------------------------
# 5. 工具偏移 90/100/110、160 下针深度、40905=3 自动基准 的 DeviceSampling 稳定读取
# ---------------------------------------------------------------------------


def test_depth_calibration_settle_waits_past_jitter():
    import time
    from nest_clear.flow.depth_calibration import DepthCalibration

    cfg = load_config("config/nest_clear.yaml")
    dcfg = {**cfg.depth_calibration, "settle_samples": 4, "settle_window_s": 0.06, "jitter_tol_mm": 0.02, "arrival_timeout_s": 0.5}
    cfg = replace(cfg, depth_calibration=dcfg)
    target = (130.0, 70.0, -5.0)
    calls = {"n": 0}

    def plc_handler(payload):
        assert payload == {"operation": "actual"}
        calls["n"] += 1
        if calls["n"] <= 3:
            sign = 1.0 if calls["n"] % 2 else -1.0
            return [v + sign * 0.05 for v in target]
        return list(target)

    board = WorldBoard()
    bt_clock = BTClock(board)
    bt_clock.attach_worker(_PlcWorker(plc_handler))
    ctx = SimpleNamespace(board=board, config=cfg, events=_Events())
    node = DepthCalibration(ctx)
    node.set_blackboard(_Blackboard({"task_id": 1}))
    node.call = None
    node._settler = None
    settled = None
    try:
        for i in range(300):
            bt_clock.tick_once()
            node._snapshot = board.snapshot()
            node._tick_ctx = SimpleNamespace(tick_id=i, timestamp=time.monotonic(), dt=0.005)
            settled = node.settle(target)
            if settled is not None:
                break
            time.sleep(0.005)
    finally:
        bt_clock.shutdown()
    assert settled is not None
    actual, info = settled
    assert actual == pytest.approx(target, abs=1e-6)
    assert info["timed_out"] is False
    assert info["stable"] is True
    assert info["samples"] >= 7
    assert max(info["ptp"]) <= 0.02
    assert info["wait_s"] >= 0.0


def test_camera_calibration_and_tooltip_branches_use_settle_position():
    """结构验证：80 相机标定与 40905=2 换针对刀（100/110/130）均使用 SettlePosition 而非单次立即读取。"""
    cfg = load_config("config/nest_clear.yaml")
    ctx = SimpleNamespace(board=WorldBoard(), config=cfg, events=_Events())

    def collect_nodes(root):
        out = [root]
        for child in getattr(root, "children", ()):
            out.extend(collect_nodes(child))
        return out

    assert any(isinstance(n, SettlePosition) for n in collect_nodes(camera_branch(ctx)))
    assert any(isinstance(n, SettlePosition) for n in collect_nodes(calibration_branch(ctx, True)))
    assert any(isinstance(n, SettlePosition) for n in collect_nodes(calibration_branch(ctx, False)))
    assert any(isinstance(n, SettlePosition) for n in collect_nodes(finish_branch(ctx)))


def test_t116_final_check_uses_realtime_with_tolerance():
    """T116：130 核对用实时坐标，逐轴允差 0.10mm（现场 074358 会话 P_final）。"""
    from nest_clear.comm.position import check_final_position, DEFAULT_FINAL_CHECK_TOL_MM
    p_final = (-10.925366083780924, 223.04806264241537, -35.89083480834961)
    assert DEFAULT_FINAL_CHECK_TOL_MM == 0.10
    ok, diffs = check_final_position((p_final[0] + 0.03, p_final[1] - 0.02, p_final[2] + 0.01), p_final)
    assert ok and max(diffs) <= 0.031
    ok, diffs = check_final_position((p_final[0] + 0.3, p_final[1], p_final[2]), p_final)
    assert not ok and abs(diffs[0] - 0.3) < 1e-9
    ok, _ = check_final_position((0.0, 0.0, 0.0), p_final)  # 旧 40917 读到 0 的情况必然不通过
    assert not ok


def test_t116_settler_median_on_timeout():
    """一直抖动超时时，诊断保留最后窗口中位数并标记 timed_out。"""
    from nest_clear.comm.position import PositionSettler
    t = [0.0]
    s = PositionSettler(interval_s=0.05, samples=4, jitter_mm=0.02, timeout_s=0.5,
                        timeout_statistic="median", clock=lambda: t[0])
    s.start()
    vals = [0.0, 0.05, -0.05, 0.04, -0.04, 0.05, -0.05, 0.0, 0.05, -0.05, 0.04, -0.04]
    res = None
    for v in vals:
        res = s.add_sample((10.0 + v, 20.0, 30.0))
        t[0] += 0.05
        if res is not None:
            break
    assert res is not None and res.timed_out
    assert abs(res.xyz[0] - 10.0) <= 0.05
