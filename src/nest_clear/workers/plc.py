"""以握手原语执行 PLC 请求、实时坐标读取和应答。"""
from collections import deque
from collections.abc import Mapping
import logging
from typing import Any

from nest_clear.comm import Handshake
from nest_clear.comm.handshake import ECHO_NAMES
from nest_clear.comm.position import (
    InvalidPositionError, format_settle_diagnostic, read_stable_position, settle_params_from_config,
)
from nest_clear.guard import GuardError, diagnostic
from autoweaver.worker import AsyncRequestWorker

logger = logging.getLogger("nest_clear.workers.plc")


class PlcWorker(AsyncRequestWorker):
    """串行完成一条 PLC 操作；事务同步执行在框架线程池。"""
    name = "plc"

    def __init__(self, handshake: Handshake) -> None:
        """绑定已预检的握手和连接。"""
        super().__init__()
        self.handshake = handshake

    def on_attach(self) -> None:
        super().on_attach()
        self.declare_state("plc.capture_settle", bool)
        self.write_state("plc.capture_settle", True)

    def initialize(self) -> int:
        """按启动基线清理应答区或处理遗留请求。"""
        io = self.handshake.io
        contract = self.handshake.contract
        baseline = io.read_u16(contract["task_id"].address)
        if baseline == 0:
            io.write_u16(contract["result_id"].address, 0)
            io.write_u16(contract["reply_func"].address, 0)
            return baseline
        result = io.read_u16(contract["result_id"].address)
        if baseline == result:
            return baseline
        status = io.read_u16(contract["status"].address)
        if status & ((1 << 6) | (1 << 7)):
            func = io.read_u16(contract["request_func"].address)
            logger.info("PLC 急停或初始化，放弃遗留请求 Task_ID=%s 功能码=%s", baseline, func)
            if self.handshake.events:
                self.handshake.events.emit("request_abandoned", task_id=baseline, request_func=func, reason="PLC 急停或初始化")
        else:
            logger.error("启动时发现未应答 Task_ID=%s，提交 999", baseline)
            baseline, _, tool_id, pickacc_tool_id = self.handshake.read_request()
            if not baseline or baseline == io.read_u16(contract["result_id"].address):
                return baseline
            echo = {"pc_tool_id": tool_id} if tool_id is not None else {}
            if pickacc_tool_id is not None:
                echo["pc_pickacc_tool_id"] = pickacc_tool_id
            self.handshake.write_reply(baseline, 999, echo, failure=diagnostic("启动时发现尚未应答的请求", code="PLC-ORPHAN-REQUEST", where="主程序启动", hint="检查 PLC 请求状态后重新初始化。"))
        return baseline

    def execute(self, payload: dict[str, Any]) -> Any:
        """按 note 类型调用握手或读取三个连续实时坐标。"""
        operation = payload["operation"]
        if operation == "request":
            return self.handshake.read_request()
        if operation == "actual":
            return self.handshake.io.read_real32_block(self.handshake.contract["actual_x"].address, 3)
        if operation == "capture_settle":
            try:
                _, result = read_stable_position(
                    self.handshake.io, self.handshake.contract, **payload["params"],
                    started=payload["started"], stop_event=payload["stop_event"],
                )
                return result
            except InvalidPositionError:
                # 保留到位叶节点原有的无效坐标诊断和失败路径。
                return None
        if operation == "actual_probe":
            params = settle_params_from_config(payload.get("settle"))
            samples = deque(maxlen=min(payload.get("count", 1), params["samples"]))
            address = self.handshake.contract["actual_x"].address

            def read():
                xyz, words = self.handshake.io.read_real32_block_with_words(address, 3)
                samples.append({"xyz": xyz, "words": words})
                return xyz

            # execute runs in the Worker thread, so sample intervals never block a tree tick.
            _, settle = read_stable_position(read, **params)
            if not settle.stable:
                raise GuardError("MOTION-ARRIVAL", f"拍照诊断坐标未稳定（{format_settle_diagnostic(settle)}）",
                                 "相机标定", "检查模组振动与 PLC 到位时序。")
            return list(samples)
        if operation == "calibration_final":
            name = f"calibration{payload['tool']}_feedback_x"
            return self.handshake.io.read_real32_block(self.handshake.contract[name].address, 3)
        if operation == "reply":
            try:
                if payload.get("diagnostic") is None:
                    self.handshake.write_reply(payload["task_id"], payload["func"], payload.get("coordinates"))
                else:
                    self.handshake.write_reply(payload["task_id"], payload["func"], payload.get("coordinates"), failure=payload["diagnostic"])
            except GuardError as exc:
                if exc.code != "HANDSHAKE-INVALID":
                    raise
                logger.error("应答数据无效，改回 999：%s", exc)
                if self.handshake.events:
                    self.handshake.events.emit("error", task_id=payload["task_id"], operation="reply_validation", reason=str(exc))
                coordinates = payload.get("coordinates") or {}
                echo = {}
                if isinstance(coordinates, Mapping):
                    echo = {name: coordinates[name] for name in ECHO_NAMES if name in coordinates}
                self.handshake.write_reply(payload["task_id"], 999, echo, failure=diagnostic(exc))
            return self.handshake.last_reply_func
        raise GuardError("PLC-OPERATION", f"未知操作 {operation!r}", "PLC Worker", "检查行为树命令。")
