"""T179b 故障锁存测试公共辅助：断言已锁存并模拟 PLC 初始化解除。"""
from __future__ import annotations

import time
from typing import Any


def assert_latched_and_clear_bb(
    bb: Any,
    expected_code: int,
    *,
    events: Any = None,
    timeout_s: float = 2.0,
) -> None:
    """等待并断言黑板已进入指定应答码的故障锁存，然后模拟 PLC 初始化清除锁存。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and (
        not bb.read("fault_latched") or bool(getattr(events, "request_pending", False))
    ):
        time.sleep(0.002)
    assert bb.read("fault_latched") is True
    assert bb.read("fault_code") == expected_code
    bb.write("fault_latched", False, "test")
    bb.write("fault_code", None, "test")
    bb.write("fault_reason", None, "test")


def assert_latched_and_clear_app(
    app: Any,
    expected_code: int,
    *,
    plc: Any = None,
    probe_func: int | None = None,
    probe_tool_id: int | None = None,
    timeout_s: float = 5.0,
) -> None:
    """对完整 Application 断言已锁存（可选验证锁存期回 999），再模拟 PLC 初始化清除锁存。"""
    bb = app.handle.batch.blackboard
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (
        not bb.read("fault_latched") or app.events.request_pending
    ):
        time.sleep(0.002)
    assert bb.read("fault_latched") is True
    assert bb.read("fault_code") == expected_code
    if plc is not None and probe_func is not None:
        kwargs = {"tool_id": probe_tool_id} if probe_tool_id is not None else {}
        reply = plc.wait_reply(plc.request(probe_func, **kwargs), timeout_s)
        assert reply["func_code"] == 999
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and app.events.request_pending:
            time.sleep(0.002)
        time.sleep(0.01)
    bb.write("fault_latched", False, "test")
    bb.write("fault_code", None, "test")
    bb.write("fault_reason", None, "test")
