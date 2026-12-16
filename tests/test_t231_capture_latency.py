"""在内存 PLC 和无设备相机上比较功能码 20 的各段耗时。"""
from dataclasses import replace
from itertools import cycle
import json
from statistics import mean, median
import time
from types import SimpleNamespace

from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.sensor.camera.base import FrameMeta
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock
import numpy as np
import pytest

from flow_fixtures import legacy_picking_config
from nest_clear.comm import Handshake, load_contract
from nest_clear.comm.codec import encode_real32
from nest_clear.config import load_config
from nest_clear.flow.context import RequestTracker
from nest_clear.main import Application
from nest_clear.record.events import EventRecorder
from nest_clear.record.images import ImageArchive
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair_integration import measure
from nest_clear.workers.camera import CameraWorker
from nest_clear.workers.plc import PlcWorker
from test_hair_integration import candidate


# plc.jsonl 无单次读位置记录。用现场回复事务的单条消息量级作为桩延迟。
MODBUS_DELAY_S = 0.0008


class MemoryRegisters:
    def __init__(self):
        self.contract = load_contract("config/plc_contract.yaml")
        self.values = {}
        self.poses = iter(())
        self.position_reads = []
        self.writes = []
        self.commits = {}

    def request(self, task, function):
        self.values[self.contract["request_func"].address] = function
        self.values[self.contract["task_id"].address] = task

    def read_u16(self, address):
        time.sleep(MODBUS_DELAY_S)
        return self.values.get(address, 0)

    def read_real32_block(self, address, count):
        assert (address, count) == (self.contract["actual_x"].address, 3)
        started = time.monotonic()
        time.sleep(MODBUS_DELAY_S)
        pose = next(self.poses)
        self.position_reads.append((started, time.monotonic()))
        return pose

    def write_u16(self, address, value):
        time.sleep(MODBUS_DELAY_S)
        self.values[address] = value
        self.writes.append(address)
        if address == self.contract["result_id"].address:
            self.commits[value] = (self.values[self.contract["reply_func"].address],
                                   tuple(self.writes), self.values.copy())
            self.writes.clear()

    def write_real32_block(self, address, values):
        time.sleep(MODBUS_DELAY_S)
        self.writes.append(address)
        words = [word for value in values for word in encode_real32(value)]
        self.values.update({address + i: word for i, word in enumerate(words)})


class TimedCamera:
    def __init__(self):
        self.image = np.full((3036, 4024, 3), (5, 80, 185), np.uint8)

    def close(self):
        pass

    def snapshot_with_meta(self):
        before = time.monotonic()
        time.sleep(0.040)  # 现场从清缓冲到 SDK 收帧约 40 ms
        after = time.monotonic()
        time.sleep(0.023)  # 转换、回读等用估值，现场无独立时间戳
        return self.image, FrameMeta(pc_mono_before=before, pc_mono_after=after,
                                     exposure_us=3085., gain_db=0.)


class TimedVision(AsyncRequestWorker):
    name = "vision"

    def __init__(self, camera, calibration, config):
        super().__init__()
        self.camera = camera
        self.calibration = calibration
        self.config = config
        self.timings = {}
        self.same_image = {}

    def execute(self, payload):
        start = time.monotonic()
        task = payload["task_id"]
        self.same_image[task] = payload["image"] is self.camera.image
        observation = measure(candidate(x=1), payload["pose"], self.calibration,
                              self.config.vision.hair_detector)
        result = {"observations": [observation]}
        if payload["work_action"] == "fine":
            result["fine_result"] = FineResult("ok", target_xyz=observation.target.xyz)
        time.sleep(0.060)
        self.timings[task] = start, time.monotonic()
        return result


class ArchiveStub(ImageArchive):
    """保留正式原图队列、拷贝和事件，隔离后台编码、渲染与磁盘吞吐。"""

    def _write(self, path, image, targets):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")

    def rendered_deferred(self, *args, **kwargs):
        pass


class CaptureRig:
    def __init__(self, directory, config, calibration):
        self.events = EventRecorder(directory, run=True)
        self.events.archive = ArchiveStub(self.events, True, "jpg", 95, 30)
        self.plc = MemoryRegisters()
        self.camera = TimedCamera()
        self.vision = TimedVision(self.camera, calibration, config)
        self.app = Application.__new__(Application)
        self.app.config = replace(config, record_directory=str(directory))
        self.app.path = [(0., 0., 0.)]
        self.app.tracker = RequestTracker(0)
        self.app.events = self.events
        self.app.branches = None
        self.app.calibration = calibration
        self.app.calibration_path = None
        self.app.handle = None
        self.app.board = WorldBoard()
        self.app.clock = BTClock(self.app.board)
        plc_worker = PlcWorker(Handshake(self.plc, self.plc.contract, True, self.events))
        for worker in (plc_worker, CameraWorker("mock", "stub", camera=self.camera), self.vision):
            self.app.clock.attach_worker(worker)

    def request(self, task, function, poses=()):
        self.plc.poses = iter(poses)
        self.plc.request(task, function)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.app.step()
            wait = getattr(self.app, "wait_for_next_step", None)
            if wait is None:
                time.sleep(0.02)  # 基线版本使用原主循环节拍
            else:
                wait()
            if task in self.plc.commits and not self.events.request_pending:
                return self.plc.commits[task]
        pytest.fail(f"任务 {task} 未完成")

    def close(self):
        self.app.clock.shutdown()
        self.events.archive.close()

    def rows(self, name="events"):
        with (self.events.run_directory / f"{name}.jsonl").open() as file:
            return list(map(json.loads, file))


@pytest.fixture
def capture_config(calibrated_default_chain):
    config = replace(legacy_picking_config(load_config("config/nest_clear.yaml")),
                     travel=((-500., 500.),) * 3)
    calibration = Calibration(np.eye(3), np.zeros(5), np.eye(3), np.zeros(3), 1)
    return config, calibration


def test_capture_latency(tmp_path, capture_config):
    phases = {"coarse": [], "fine": []}
    for trial in range(9):
        rig = CaptureRig(tmp_path / str(trial), *capture_config)
        try:
            assert rig.request(1, 1)[0] == 1
            expected = (0., 0., 0.)
            for task, stage, function, unstable in ((2, "coarse", 1, trial < 4), (3, "fine", 3, trial < 3)):
                # 首组超极差时必须滑到下一组，稳定坐标与首组即稳定的情况相同。
                poses = [(expected[0] + .08, *expected[1:])] if unstable else []
                code, writes, registers = rig.request(task, 20, poses + [expected] * 3)
                assert code == function
                payload_registers = ("scan_x", "removable_count") if stage == "coarse" else ("pick1_x", "pick2_x")
                assert writes == tuple(rig.plc.contract[key].address for key in
                                       (*payload_registers, "reply_func", "result_id"))
                assert registers[rig.plc.contract["result_id"].address] == task
                assert rig.vision.same_image[task]
                rows = [row for row in rig.rows() if row.get("task_id") == task]
                event = {row["event"]: row for row in rows if row["event"] != "image_submitted"}
                request, arrival, capture = (event[k] for k in ("request", "arrival", "capture"))
                raw = next(row for row in rows if row["event"] == "image_submitted" and row["kind"] == "raw")
                reply = next(row for row in rig.rows("plc") if row["event"] == "reply" and row["task_id"] == task)
                start, end = rig.vision.timings[task]
                assert request["mono"] <= arrival["mono"] <= capture["pc_mono_before"] <= capture["mono"]
                assert capture["mono"] <= raw["mono"] <= start <= end <= reply["mono"]
                assert arrival["sample_count"] == len(poses) + 3
                assert arrival["actual"] == list(expected)
                assert all(b[0] - a[0] >= 49.9 for a, b in zip(arrival["samples"], arrival["samples"][1:]))
                phases[stage].append([arrival["mono"] - request["mono"],
                                      capture["mono"] - arrival["mono"],
                                      start - capture["mono"], end - start,
                                      reply["mono"] - end, event["reply"]["mono"] - reply["mono"],
                                      reply["mono"] - request["mono"] - (end - start),
                                      reply["mono"] - request["mono"]])
                expected = tuple(reply["coordinates"].get("scan_xyz", expected))
        finally:
            rig.close()
    print("ms: arrival/camera/vision handoff/vision/PLC handoff + reply/post-commit/nonvision/total")
    for stage, data in phases.items():
        print(stage, "median", [round(median(col) * 1000, 2) for col in zip(*data)],
              "mean", [round(mean(col) * 1000, 2) for col in zip(*data)])


@pytest.mark.parametrize("invalid", [True, False])
def test_bad_position_blocks_capture(tmp_path, capture_config, invalid):
    rig = CaptureRig(tmp_path, *capture_config)
    try:
        assert rig.request(1, 1)[0] == 1
        poses = [(float("nan"), 0., 0.)] if invalid else cycle([(0., 0., 0.), (.08, 0., 0.)])
        assert rig.request(2, 20, poses)[0] == 999
        rows = [row for row in rig.rows() if row.get("task_id") == 2]
        assert not any(row["event"] == "capture" for row in rows)
        warning = next((row for row in rows if row["event"] == "arrival_warning"), None)
        if invalid:
            assert warning is None
            assert len(rig.plc.position_reads) == 1
        else:
            assert warning is not None and warning["timed_out"] and not warning["stable"]
            assert warning["settle_elapsed_s"] >= 1.
        reply = next(row for row in rows if row["event"] == "reply")
        assert reply["reason_code"] == "MOTION-ARRIVAL"
    finally:
        rig.close()


def test_terminal_overlay_queued_before_plc_commit(tmp_path, capture_config, monkeypatch):
    rig = CaptureRig(tmp_path, *capture_config)
    queue_order = []
    rig.app.publisher = SimpleNamespace(
        publish=lambda camera, image, **kw: queue_order.append(("publish", time.monotonic(), kw["final"]))
    )
    flush = rig.events.archive.flush_render

    def flush_render():
        flush()
        queue_order.append(("flush", time.monotonic(), False))

    monkeypatch.setattr(rig.events.archive, "flush_render", flush_render)
    monkeypatch.setattr(rig.vision, "execute", lambda payload: {"observations": []})
    monkeypatch.setattr("nest_clear.flow.picking.render", lambda *args, **kwargs: np.zeros((8, 8, 3), np.uint8))
    try:
        assert rig.request(1, 1)[0] == 1
        assert rig.request(2, 20, [(0., 0., 0.)] * 3)[0] == 9
        reply = next(row for row in rig.rows("plc") if row["event"] == "reply" and row["func"] == 9)
        overlay = next(row for row in rig.rows()
                       if row["event"] == "image_submitted" and row["kind"] == "overlay")
        assert overlay["task_id"] == reply["task_id"] == 2
        assert overlay["seq_event"] < reply["seq_event"]
        flushed, published = queue_order[:2]
        assert flushed[0] == "flush" and published[0] == "publish" and published[2]
        assert flushed[1] <= published[1] < reply["mono"]
    finally:
        rig.close()
