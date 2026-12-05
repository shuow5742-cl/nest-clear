"""通过真实 Modbus TCP 模拟 PLC 验证整盘握手及故障。"""

from collections.abc import Iterator
from dataclasses import replace
import json
import shutil
from pathlib import Path
import threading
import time

import pytest

from calibration_fixtures import seed_chain, write_camera
from nest_clear.config import Scan, load_config
from nest_clear.main import Application
from nest_clear.vision.detector import PixelTarget
from sim.fake_plc import FakePLC

ROOT = Path(__file__).resolve().parents[1]


class SequenceDetector:
    """首张图返回两个目标，后续图为空，用于检验不重复拍照。"""

    def __init__(self) -> None:
        """初始化采图计数。"""
        self.calls = 0

    def detect(self, image: object) -> list[PixelTarget]:
        """依次生成两目标和空目标。"""
        self.calls += 1
        if self.calls == 1:
            return [PixelTarget(640, 480, 0.9), PixelTarget(660, 480, 0.8)]
        if self.calls == 2:
            return [PixelTarget(660, 480, 0.8)]
        return []


@pytest.fixture
def running(tmp_path: Path) -> Iterator[tuple[FakePLC, Application, SequenceDetector, Path]]:
    """启动模拟 PLC、Mock 相机和后台主循环。"""
    calibration_dir = tmp_path / 'calibration'
    shutil.copytree(ROOT / 'config/calibration/examples', calibration_dir)
    with FakePLC(wrap=3) as plc:
        config = load_config(ROOT / "config/nest_clear.yaml")
        config = replace(
            config,
            travel=((-500., 500.),)*3,
            plc=replace(config.plc, ip=plc.host, port=plc.port),
            scan=Scan(((1.0, 0.0), (0.0, 0.0), (1.0, 0.0)), 1.0, 1.0, 0.0),
            record_directory=str(tmp_path),
            tools=((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
            vision=replace(config.vision, calibration=str(calibration_dir / "camera.yaml"), camera_backend="mock", detector="stub", allow_placeholder_calibration=True,
                           responsibility_zone=False),
            tool_calibration=replace(config.tool_calibration, enabled=False, directory=str(calibration_dir)),
        )
        camera_path = write_camera(calibration_dir / 'camera.yaml')
        seed_chain(calibration_dir, camera_path, config.tools, z=config.pick_depth_z)
        detector = SequenceDetector()
        app = Application(config, ROOT / "config/nest_clear.yaml", detector=detector)
        stopped = threading.Event()
        errors = []

        def loop() -> None:
            """运行高频测试时钟并收集后台异常。"""
            try:
                while not stopped.is_set():
                    app.step()
                    time.sleep(0.002)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=loop)
        thread.start()
        yield plc, app, detector, tmp_path
        stopped.set()
        thread.join(3)
        app.close()
        assert not errors


def test_full_tray_and_wrap(running, monkeypatch):
    """多视野依次经历三种精定位失败与成功，再检查两工具和提交顺序。"""
    from types import SimpleNamespace
    from nest_clear.vision.fine import FineResult
    from nest_clear.vision.detector import ModuleTarget
    from nest_clear.vision.hair import HairCandidate
    from nest_clear.vision.hair_integration import Observation
    from nest_clear.workers.vision import VisionWorker
    plc, app, detector, directory = running
    statuses = iter(("fine_empty", "fine_point_outside", "fine_rejected", "ok"))
    def execute(worker, payload):
        """注入确定的视觉结果，实际握手仍通过 TCP。"""
        cycle = payload["cycle"]
        if payload["work_action"] == "coarse":
            observations = []
            if cycle.view_index == 0 and cycle.attempt_count < 4:
                for x in (10., 20., 30., 40.):
                    u, v = int(300 + x * 50), 1000
                    candidate = HairCandidate((u, v), None, ((u-20,v-10),(u+20,v-10),(u+20,v+10),(u-20,v+10)),
                                              (u-20,v-10,u+20,v+10), (u,v), 40, 800, .4, .6, None, "test")
                    observations.append(Observation(ModuleTarget(PixelTarget(u, v, .9), (x, 0., 0.)),
                                                    (x, 0., 0.), candidate, 3., 50-x, None))
            return {"observations": observations}
        status = next(statuses)
        return {"fine_result": FineResult(status, target_xyz=(40., 0., 0.) if status == "ok" else None)}
    monkeypatch.setattr(VisionWorker, "execute", execute)
    records = plc.drive_tray(timeout_s=5)
    assert records[-1]["func_code"] == 9
    # The reply may arrive before the background archive has enqueued the image.
    deadline = time.monotonic() + 10
    images = []
    while time.monotonic() < deadline:
        images = list(app.events.run_directory.glob("images/000001_coarse_t0001_v01_c01_ovl.jpg"))
        rows = app.events.run_directory / "events.jsonl"
        if images and rows.exists() and any(
            '"image_written"' in line and images[0].name in line
            for line in rows.read_text().splitlines()
        ):
            break
        time.sleep(.01)
    else:
        pytest.fail("coarse overlay was not archived")
    import cv2
    import numpy as np
    images = list(app.events.run_directory.glob("images/000001_coarse_t0001_v01_c01_ovl.jpg"))
    assert len(images) == 1
    overlay = cv2.imread(str(images[0]))
    assert np.max(overlay[:300, :1800]) > 245
    assert np.any(np.max(overlay[-500:, -1200:], axis=2) - np.min(overlay[-500:, -1200:], axis=2) > 50)
    assert np.any((overlay[:, :, 1] > 180) & (overlay[:, :, 0] < 100) & (overlay[:, :, 2] < 100))
    assert sum(row["func_code"] == 3 for row in records) == 1
    pick = next(row for row in records if row["func_code"] == 3)
    depth = app.config.pick_depth_z
    assert pick["pick1_xyz"] == pytest.approx([41., 2., depth + 3.])
    assert pick["pick2_xyz"] == pytest.approx([44., 5., depth + 6.])
    writes = [address for address, _ in plc.writes]
    i = writes.index(plc.contract["pick1_x"].address)
    assert writes[i:i + 4] == [plc.contract[name].address for name in ("pick1_x", "pick2_x", "reply_func", "result_id")]
    assert plc.contract["pc_tool_id"].address not in writes
    assert plc.wait_reply(plc.request(20), 5)["func_code"] == 999
    # T179 故障锁存：回 999 后必须 PLC 重新初始化，直接发 1 仍回 999
    assert plc.wait_reply(plc.request(1), 5)["func_code"] == 999



def test_unknown_and_arrival_warning(running: tuple[FakePLC, Application, SequenceDetector, Path]) -> None:
    """扫描到位超差只记录并继续拍照；未知请求返回 999 并进入故障锁存。"""
    plc, app, detector, directory = running
    task = plc.request(1)
    reply = plc.wait_reply(task, 5)
    assert reply["func_code"] == 1
    assert detector.calls == 0
    scan = reply["scan_xyz"]
    plc.set_actual_xyz([scan[0] + .2, scan[1], scan[2]])
    task = plc.request(20)
    assert plc.wait_reply(task, 5)["func_code"] != 999
    assert detector.calls > 0
    task = plc.request(123)
    assert plc.wait_reply(task, 5)["func_code"] == 999
    # T179 故障锁存：未知功能码回 999 后后续请求均回 999
    assert plc.wait_reply(plc.request(1), 5)["func_code"] == 999
    events = [json.loads(line) for line in next(directory.glob("*/*/events.jsonl")).read_text().splitlines()]
    assert any(event["event"] == "error" and "功能码 123" in event["reason"] for event in events)
    assert any(event["event"] == "arrival_warning" and not event["ok"] for event in events)


def test_nonzero_baseline_ignored(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """启动时清应答并忽略已有编号，只处理后续变化。"""
    calibration_dir = tmp_path / 'calibration'
    shutil.copytree(ROOT / 'config/calibration/examples', calibration_dir)
    with FakePLC(wrap=3) as plc:
        plc.task_id = 2
        plc.io.write("request_func", 1)
        plc.io.write("task_id", 2)
        plc.io.write("result_id", 2)
        plc.io.write("reply_func", 1)
        config = load_config(ROOT / "config/nest_clear.yaml")
        config = replace(
            config,
            travel=((-500., 500.),)*3,
            plc=replace(config.plc, ip=plc.host, port=plc.port),
            record_directory=str(tmp_path),
            vision=replace(config.vision, calibration=str(calibration_dir / "camera.yaml"), camera_backend="mock", detector="stub", allow_placeholder_calibration=True),
            tool_calibration=replace(config.tool_calibration, enabled=False, directory=str(calibration_dir)),
        )
        camera_path = write_camera(calibration_dir / 'camera.yaml')
        seed_chain(calibration_dir, camera_path, config.tools, z=config.pick_depth_z)
        app = Application(config, ROOT / "config/nest_clear.yaml")
        try:
            assert plc.io.read("result_id") == 2
            assert plc.io.read("reply_func") == 1
            for _ in range(60):
                app.step()
                time.sleep(0.002)
            assert plc.io.read("result_id") == 2
            task = plc.request(1)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and plc.io.read("result_id") != task:
                app.step()
                time.sleep(0.002)
            assert plc.io.read("result_id") == task
            assert plc.io.read("reply_func") == 1
        finally:
            app.close()


def test_detector_failure_returns_999(running: tuple[FakePLC, Application, SequenceDetector, Path]) -> None:
    """检测器异常必须通过 999 和事件暴露，不能被完成编号掩盖。"""
    plc, app, detector, directory = running

    def broken(image: object) -> list[PixelTarget]:
        """模拟检测设备失败。"""
        raise RuntimeError("检测器离线")

    detector.detect = broken
    task = plc.request(1)
    reply = plc.wait_reply(task, 5)
    plc.set_actual_xyz(reply["scan_xyz"])
    task = plc.request(20)
    assert plc.wait_reply(task, 5)["func_code"] == 999
    app.archive.close()
    events = [json.loads(line) for line in next(directory.glob("*/*/events.jsonl")).read_text().splitlines()]
    error = next(event for event in events if event["event"] == "error" and "检测器离线" in event["reason"])
    assert error["raw_path"] and (directory / error["raw_path"]).exists()
    reply = next(event for event in events if event["event"] == "reply" and event["func"] == 999)
    assert reply["raw_path"] == error["raw_path"]


def test_terminal_rejects_new_tray(running, monkeypatch):
    """一盘回 9 结束后非 1 请求回 999 并触发故障锁存（T179）。"""
    from nest_clear.workers.vision import VisionWorker
    plc, app, detector, directory = running
    monkeypatch.setattr(VisionWorker, "execute", lambda worker, payload: {"observations": []})
    assert plc.drive_tray(timeout_s=5)[-1]["func_code"] == 9
    assert plc.wait_reply(plc.request(20), 5)["func_code"] == 999
    assert plc.wait_reply(plc.request(1), 5)["func_code"] == 999


def test_run_record_end_to_end(running):
    """一盘实际握手后，以运行目录核对快照、每张图片及 PLC 流水。"""
    import re
    plc, app, _, root = running
    assert plc.drive_tray(timeout_s=10)[-1]["func_code"] == 9
    run = app.events.run_directory
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
        if any(row["event"] == "tray_end" for row in rows):
            break
        time.sleep(.01)
    else:
        pytest.fail("没有盘结束事件")
    app.archive.close()
    rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", run.parent.name)
    assert re.fullmatch(r"\d{6}_\d+", run.name)
    meta = json.loads((run / "meta.json").read_text())
    assert {"run_id", "machine_id", "code", "auto_weaver", "config", "contract", "calibration", "tools", "camera", "detection_scales"} <= meta.keys()
    assert {"sha", "dirty"} <= meta["code"].keys()
    assert {"content", "sha256", "mtime"} <= meta["calibration"].keys()
    assert {"sn", "model", "width", "height", "settings", "readback"} <= meta["camera"].keys()
    captures = [row for row in rows if row["event"] == "capture"]
    assert captures
    required = {"capture_id", "kind", "tray", "view", "shot", "task_id", "request_func", "xid", "actual_xyz", "target_xyz", "frame_id", "device_timestamp", "pc_time_before", "pc_time_after", "pc_mono_before", "pc_mono_after", "exposure_us", "gain_db", "width", "height", "flushed_frames", "raw_path", "ovl_path", "queued_wall"}
    written = [row for row in rows if row["event"] == "image_written"]
    detections = [row for row in rows if row["event"] == "detection"]
    assert detections and any(row["candidates"] for row in detections)
    assert all(row.get("capture_id") for row in detections)
    assert all({"target_id", "bbox_px", "identity_px", "identity_xyz", "pick_px", "pick_xyz", "status", "rank"} <= candidate.keys()
               for row in detections for candidate in row["candidates"])
    for capture in captures:
        assert required <= capture.keys()
        assert (root / capture["raw_path"]).is_file()
        assert re.search(r"\d{6}_(coarse|fine)_t.+_v\d{2}_[cf]\d+_raw\.png$", capture["raw_path"])
        assert any(item["capture_id"] == capture["capture_id"] and item["path"] == capture["raw_path"] and item["bytes"] > 0 and len(item["sha1"]) == 12 for item in written)
    edges = [json.loads(line) for line in (run / "plc.jsonl").read_text().splitlines()]
    requests = [edge for edge in edges if edge["event"] == "request"]
    assert requests
    for edge in requests:
        assert any(row["event"] == "request" and row["task_id"] == edge["task_id"] and row["xid"] == edge["xid"] for row in rows)
    for edge in (edge for edge in edges if edge["event"] == "reply"):
        assert any(row["event"] == "reply" and row["task_id"] == edge["task_id"] and row["xid"] == edge["xid"] for row in rows)


@pytest.mark.parametrize('stage', ['coarse', 'fine'])
def test_capture_failure_returns_999_and_context(running, monkeypatch, stage):
    from types import SimpleNamespace
    from nest_clear.workers.vision import VisionWorker
    plc, app, _, directory = running
    def broken():
        raise RuntimeError('Failed to capture image')
    monkeypatch.setattr('nest_clear.flow.picking.render', lambda image, *args, **kwargs: image)
    monkeypatch.setattr(VisionWorker, 'execute', lambda worker, payload: {
        'observations': [SimpleNamespace(target=SimpleNamespace(xyz=(0., 0., 0.)),
                                         status='eligible', reason=None, area=3.)]})
    if stage == 'coarse':
        monkeypatch.setattr(app.camera.camera, 'snapshot', broken)
    start = plc.wait_reply(plc.request(1), 5)
    plc.set_actual_xyz(start['scan_xyz'])
    if stage == 'fine':
        coarse = plc.wait_reply(plc.request(20), 5)
        assert coarse['func_code'] == 1
        plc.set_actual_xyz(coarse['scan_xyz'])
        monkeypatch.setattr(app.camera.camera, 'snapshot', broken)
    task = plc.request(20)
    assert plc.wait_reply(task, 5)['func_code'] == 999
    rows = [json.loads(line) for line in next(directory.glob('*/*/events.jsonl')).read_text().splitlines()]
    event = next(row for row in rows if row['event'] == 'error' and row.get('task_id') == task)
    assert all(value in event['reason'] for value in (app.config.camera_sn, '粗拍' if stage == 'coarse' else '精定位', str(task), '取图超时'))


def test_pick_region_over_tcp(running, monkeypatch):
    """范围外候选不写入可去数，精定位越界时不下发挑取坐标。"""
    from nest_clear.flow.work_cycle import WorkCycle
    from nest_clear.vision.fine import FineResult
    from nest_clear.vision.detector import ModuleTarget
    from nest_clear.vision.hair import HairCandidate
    from nest_clear.vision.hair_integration import Observation
    from nest_clear.workers.vision import VisionWorker

    plc, app, _, _ = running
    monkeypatch.setattr(WorkCycle, 'in_pick_region', lambda self, xyz: 0 <= xyz[0] <= 20)

    def execute(worker, payload):
        cycle = payload['cycle']
        if payload['work_action'] == 'fine':
            return {'observations': [], 'fine_result': FineResult('ok', target_xyz=(30., 0., 0.))}
        observations = []
        if cycle.view_index == 0 and cycle.attempt_count == 0:
            for x in (10., 30.):
                u, v = int(300 + x * 10), 1000
                candidate = HairCandidate((u, v), None, ((u-10,v-5),(u+10,v-5),(u+10,v+5),(u-10,v+5)),
                                          (u-10,v-5,u+10,v+5), (u,v), 20, 200, .4, .6, None, 'test')
                observations.append(Observation(ModuleTarget(PixelTarget(u, v, .9), (x, 0., 0.)),
                                                (x, 0., 0.), candidate, 3., 20., None))
        return {'observations': observations}

    monkeypatch.setattr(VisionWorker, 'execute', execute)
    records = plc.drive_tray(timeout_s=5)
    assert records[-1]['func_code'] == 9
    assert all(row['func_code'] != 3 for row in records)
    events = [json.loads(line) for line in (app.events.run_directory / 'events.jsonl').read_text().splitlines()]
    coarse = next(row for row in events if row.get('event') == 'detection' and row.get('kind') == 'coarse' and row.get('count') == 2)
    assert coarse['eligible_count'] == 1
    assert any(c['status'] == 'out_of_range' for c in coarse['candidates'])
    assert any(row.get('event') == 'fine_result' and row.get('result') == 'fine_out_of_range' for row in events)
