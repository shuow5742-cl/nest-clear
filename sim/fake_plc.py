"""可编程 Modbus TCP 模拟 PLC，为握手及后续整盘测试提供设备行为。"""
import asyncio
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from pymodbus.datastore import ModbusDeviceContext, ModbusSequentialDataBlock, ModbusServerContext
from pymodbus.server import ModbusTcpServer

from nest_clear.comm import PLCClient, load_contract
from nest_clear.comm.codec import encode_real32, encode_u16
from nest_clear.comm.function_codes import uses_pickacc_tool_id, uses_tool_id


class FakePLC:
    """运行真实 TCP 服务器，PLC 内部状态直接写入服务端数据区。"""

    def __init__(
        self, port: int = 0, host: str = "127.0.0.1", wrap: int = 65535,
        contract_path: str | Path | None = None,
    ) -> None:
        """保存服务器及任务回绕参数；端口零由系统分配空闲端口。"""
        if type(wrap) is not int or not 1 <= wrap <= 65535:
            raise ValueError("回绕上限必须在 1 至 65535 之间")
        self.host = host
        self.port = port
        self.wrap = wrap
        self.task_id = 0
        path = contract_path or Path(__file__).resolve().parents[1] / "config/plc_contract.yaml"
        self.contract = load_contract(path)
        self.writes: list[tuple[int, list[int]]] = []
        self._ready = threading.Event()
        self._error: Exception | None = None

    def _trace(self, sending: bool, pdu: Any) -> Any:
        """记录服务器收到的写请求，供测试检查真实 TCP 写入顺序。"""
        if not sending:
            if pdu.function_code in (6, 16):
                self.writes.append((pdu.address + 40001, list(pdu.registers)))
            elif pdu.function_code == 22:
                self.writes.append((pdu.address + 40001, [pdu.and_mask, pdu.or_mask]))
            elif pdu.function_code == 23:
                self.writes.append((pdu.write_address + 40001, list(pdu.write_registers)))
            elif pdu.function_code in (5, 15):
                self.writes.append((pdu.address + 1, list(pdu.bits)))
        return pdu

    def start(self) -> "FakePLC":
        """在后台线程启动服务器，等待监听成功后连接模拟侧客户端。"""
        def run() -> None:
            """为服务器线程创建独立事件循环，供异步服务运行。"""
            async def serve() -> None:
                """建立寄存器数据区并监听，启动失败通知主线程。"""
                try:
                    block = ModbusSequentialDataBlock(1, [0] * 1000)
                    device = ModbusDeviceContext(hr=block)
                    context = ModbusServerContext(devices=device, single=True)
                    self._server = ModbusTcpServer(context, address=(self.host, self.port), trace_pdu=self._trace)
                    await self._server.serve_forever(background=True)
                    self.port = self._server.transport.sockets[0].getsockname()[1]
                    self._ready.set()
                    await self._server.serving
                except Exception as exc:
                    self._error = exc
                    self._ready.set()

            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(serve())
            self._loop.close()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        if not self._ready.wait(5):
            raise TimeoutError("模拟 PLC 启动超时")
        if self._error:
            # pymodbus 会将监听权限错误折叠成通用 RuntimeError；恢复系统诊断，
            # 让调用方能够区分沙箱禁网和其他服务启动故障。
            import socket
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.bind((self.host, self.port))
            except PermissionError as exc:
                raise exc from self._error
            except OSError:
                pass
            raise RuntimeError("模拟 PLC 启动失败") from self._error
        self.io = PLCClient(self.host, self.port, 1, self.contract)
        return self

    def close(self) -> None:
        """关闭客户端和服务器，避免测试之间残留监听端口。"""
        self.io.close()
        asyncio.run_coroutine_threadsafe(self._server.shutdown(), self._loop).result(5)
        self._thread.join(5)

    def __enter__(self) -> "FakePLC":
        """支持上下文管理，进入时启动模拟服务器。"""
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """退出上下文时关闭服务器，即使测试中途失败也释放端口。"""
        self.close()

    def set_status(self, value: int) -> None:
        """设置设备状态字，供后续状态机测试模拟 PLC 状态。"""
        self._set_registers(self.contract["status"].address, [encode_u16(value)])

    def _set_registers(self, address: int, values: list[int]) -> None:
        """在服务器事件循环中更新内部寄存器，不伪装成外部客户端写入。"""
        runtime = self._server.context.devices[0]
        result = asyncio.run_coroutine_threadsafe(
            runtime.async_setValues(16, address - 40001, values), self._loop
        ).result(5)
        if result is not None:
            raise ValueError(f"模拟 PLC 内部写入失败：{result}")

    def set_actual_xyz(self, xyz: Sequence[float]) -> None:
        """设置三个实时反馈坐标，模拟设备到达扫描位置。"""
        if len(xyz) != 3:
            raise ValueError("实时坐标必须有三个轴")
        words = [word for value in xyz for word in encode_real32(value)]
        self._set_registers(self.contract["actual_x"].address, words)

    def set_calibration_final(self, tool: int, xyz: Sequence[float]) -> None:
        """写入工具的最终标定反馈坐标。"""
        if tool not in (1, 2) or len(xyz) != 3:
            raise ValueError("工具号或最终坐标无效")
        words = [word for value in xyz for word in encode_real32(value)]
        self._set_registers(self.contract[f"calibration{tool}_feedback_x"].address, words)

    def request(self, func: int, tool_id: int | None = None, *, pickacc_tool_id: int | None = None) -> int:
        """先写工具 ID 和功能码再递增任务编号，让编号变化成为请求信号。"""
        if tool_id is not None:
            self._set_registers(self.contract["plc_tool_id"].address, [encode_u16(tool_id)])
        if pickacc_tool_id is not None:
            self._set_registers(self.contract["plc_pickacc_tool_id"].address, [encode_u16(pickacc_tool_id)])
        self.task_id = self.task_id % self.wrap + 1
        self._set_registers(self.contract["request_func"].address, [encode_u16(func)])
        self._set_registers(self.contract["task_id"].address, [encode_u16(self.task_id)])
        return self.task_id

    def wait_reply(self, task_id: int, timeout_s: float = 3) -> dict[str, Any]:
        """等待匹配的提交编号，再读取功能码及所有坐标区域。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.io.read("result_id") == task_id:
                result: dict[str, Any] = {"task_id": task_id, "func_code": self.io.read("reply_func")}
                request_func = self.io.read("request_func")
                if uses_tool_id(request_func):
                    result["pc_tool_id"] = self.io.read("pc_tool_id")
                if uses_pickacc_tool_id(request_func):
                    result["pc_pickacc_tool_id"] = self.io.read("pc_pickacc_tool_id")
                for name in ("scan", "pick1", "pick2", "calibration1", "calibration2"):
                    result[name + "_xyz"] = self.io.read_real32_block(self.contract[name + "_x"].address, 3)
                return result
            time.sleep(0.01)
        raise TimeoutError(f"等待任务 {task_id} 应答超时")

    def move_to_pick_accuracy_target(self, reply: dict[str, Any]) -> None:
        """根据 155 应答模拟所选工具到位，随后可请求 156。"""
        tool = reply.get("pc_pickacc_tool_id")
        if reply["func_code"] != 155 or tool not in (1, 2):
            raise ValueError("挑取精度标定应答功能码或工具号无效")
        self.set_actual_xyz(reply[f"pick{tool}_xyz"])

    def start_tool_calibration(
        self, tool: int, actual_xyz: Sequence[float], timeout_s: float = 3,
        position_error: Sequence[float] = (0, 0, 0), *, finish: bool = False,
        final_error: Sequence[float] = (0, 0, 0),
    ) -> list[dict[str, Any]]:
        """驱动对刀至结束；每次偏移可注入固定的定位误差。"""
        if tool not in (1, 2) or len(position_error) != 3:
            raise ValueError("工具号或定位误差无效")
        self.set_actual_xyz(actual_xyz)
        request_func = 100 if tool == 1 else 110
        records = []
        final_xyz = actual_xyz
        while True:
            task_id = self.request(request_func, tool_id=2)
            reply = self.wait_reply(task_id, timeout_s)
            records.append({"request_func": request_func, **reply})
            if reply["func_code"] in (111, 121) and finish:
                final_pos = [a + b for a, b in zip(final_xyz, final_error)]
                self.set_actual_xyz(final_pos)
                self.set_calibration_final(tool, final_pos)
                task_id = self.request(130, tool_id=2)
                records.append({"request_func": 130, **self.wait_reply(task_id, timeout_s)})
                return records
            if reply["func_code"] in (111, 121, 131, 999):
                return records
            if reply["func_code"] != request_func:
                raise ValueError(f"对刀收到未处理的功能码 {reply['func_code']}")
            xyz = reply[f"calibration{tool}_xyz"]
            final_xyz = xyz
            self.set_actual_xyz([a + b for a, b in zip(xyz, position_error)])

    def start_camera_calibration(self, actual_xyz: Sequence[float], timeout_s: float = 3,
                                 position_error: Sequence[float] = (0, 0, 0), *,
                                 x_scale_error: float = 0., feedback_actual: bool = False,
                                 error_step: int | None = None) -> list[dict[str, Any]]:
        """循环驱动相机标定，支持物理轴比例及指定步的到位误差。"""
        if len(actual_xyz) != 3 or len(position_error) != 3:
            raise ValueError("坐标和误差必须包含三个轴")
        self.set_actual_xyz(actual_xyz)
        self.physical_xyz = list(actual_xyz)
        records = []
        while True:
            task = self.request(80)
            reply = self.wait_reply(task, timeout_s)
            records.append({"request_func": 80, **reply})
            if reply["func_code"] in (81, 82, 999):
                return records
            if reply["func_code"] != 80:
                raise ValueError(f"相机标定收到未处理的功能码 {reply['func_code']}")
            target = reply["scan_xyz"]
            error = position_error if error_step is None or len(records) == error_step else (0, 0, 0)
            physical = [a + b for a, b in zip(target, error)]
            physical[0] = actual_xyz[0] + (target[0] - actual_xyz[0]) * (1 + x_scale_error) + error[0]
            self.physical_xyz = physical
            self.set_actual_xyz(physical if feedback_actual else [a + b for a, b in zip(target, error)])

    def drive_tray(self, timeout_s: float = 3, *, injected_func: int | None = None) -> list[dict[str, Any]]:
        """驱动一盘请求；按应答模拟到位或挑取完成，返回交互记录。"""
        records: list[dict[str, Any]] = []
        request_func = 1
        while True:
            if injected_func is not None:
                request_func = injected_func
                injected_func = None
            task_id = self.request(request_func)
            reply = self.wait_reply(task_id, timeout_s)
            records.append({"request_func": request_func, **reply})
            if reply["func_code"] == 1:
                self.set_actual_xyz(reply["scan_xyz"])
                request_func = 20
            elif reply["func_code"] == 3:
                request_func = 60
            elif reply["func_code"] == 60:
                request_func = 1
            elif reply["func_code"] in (9, 10, 999):
                return records
            else:
                raise ValueError(f"模拟流程收到未处理的功能码 {reply['func_code']}")
