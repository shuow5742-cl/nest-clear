"""结论帧从业务出口到设备源地址绑定的回归测试。"""

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from nest_clear.camcal.session import Step
from nest_clear.config import ImagePushConfig, load_config
from nest_clear.display import push
from nest_clear.flow.calibration import CalibrationFailed
from nest_clear.flow.camera_calibration import Process
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.flow.pick_accuracy import PickAccuracy
from nest_clear.flow.picking import FinishCapture
from nest_clear.flow.tool_offset import ToolOffset
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.record.events import EventRecorder
from nest_clear.vision.geometry import Calibration

import test_auto_baseline as auto
from test_auto_baseline import plc_loop
from test_baseline_ui_session import cmd, rig as baseline_rig
from test_t149_image_push import _wait_until
from test_t150_calib_push import wire_batch_publisher
from test_tooltip_change import Board


IMAGE = np.zeros((32, 48, 3), np.uint8)
LOCAL = ImagePushConfig(enabled=True, url="http://127.0.0.1:9/upload", source_ip="127.0.0.1")


def test_missing_source_disables_push(caplog):
    publisher = push.ImagePublisher(replace(LOCAL, source_ip="192.0.2.181"))
    assert not publisher.enabled
    assert "本机不是设备工控机，关键帧推送停用" in caplog.text


@pytest.mark.tcp
def test_loopback_receiver_observes_bound_source(monkeypatch):
    peers = []
    sources = []
    connect = push.HTTPConnection.connect

    def inspect_source(connection):
        sources.append(connection.source_address)
        return connect(connection)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = self.rfile.read(int(self.headers["Content-Length"]))
            peers.append((self.client_address[0], request))
            payload = b'{"success":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    monkeypatch.setattr(push.HTTPConnection, "connect", inspect_source)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/upload"
            publisher = push.ImagePublisher(replace(LOCAL, url=url))
            publisher.publish("main", IMAGE, title="终帧", final=True)
            publisher.close()
            assert publisher.stats == push.PushStats(1, 0, 0)
        finally:
            server.shutdown()
            thread.join()
    assert sources == [("127.0.0.1", 0)]
    assert [(peer, "终帧".encode() in data) for peer, data in peers] == [("127.0.0.1", True)]


def hold_sender(monkeypatch):
    entered, release = Event(), Event()
    sent = []

    def send(self, frame):
        if frame.title == "inflight":
            entered.set()
            assert release.wait(2)
        sent.append(frame.title)

    monkeypatch.setattr(push.ImagePublisher, "_send", send)
    return entered, release, sent


def test_ordinary_eviction_preserves_finals(monkeypatch):
    entered, release, sent = hold_sender(monkeypatch)
    publisher = push.ImagePublisher(replace(LOCAL, queue_size=2))
    try:
        publisher.publish("main", IMAGE, title="inflight")
        assert entered.wait(1)
        publisher.publish("main", IMAGE, title="ordinary-1")
        publisher.publish("main", IMAGE, title="final-A", final=True)
        publisher.publish("main", IMAGE, title="ordinary-2")
        publisher.publish("main", IMAGE, title="ordinary-3")
        publisher.publish("main", IMAGE, title="final-B", final=True)
        assert publisher.pending_count == 4
        assert publisher.stats.dropped == 1
        release.set()
        _wait_until(lambda: publisher.stats.sent == 5)
        assert sent == ["inflight", "final-A", "ordinary-2", "ordinary-3", "final-B"]
    finally:
        release.set()
        publisher.close()


def test_close_keeps_latest_eight_finals_and_drops_ordinary(monkeypatch):
    entered, release, sent = hold_sender(monkeypatch)
    publisher = push.ImagePublisher(LOCAL)
    publisher.publish("main", IMAGE, title="inflight")
    try:
        assert entered.wait(1)
        publisher.publish("main", IMAGE, title="ordinary")
        for index in range(9):
            publisher.publish("main", IMAGE, title=str(index), final=True)
        closer = Thread(target=publisher.close)
        closer.start()
        _wait_until(lambda: not publisher.enabled)
        release.set()
        closer.join(1)
        assert not closer.is_alive()
        assert sent == ["inflight", *(str(index) for index in range(1, 9))]
        assert publisher.stats.dropped == 2
    finally:
        release.set()
        publisher.close()


@pytest.mark.parametrize("budget", [0., .04])
def test_close_is_bounded_while_send_is_stalled(monkeypatch, budget):
    entered, release, sent = hold_sender(monkeypatch)
    publisher = push.ImagePublisher(replace(LOCAL, drain_timeout_s=.04))
    try:
        publisher.publish("main", IMAGE, title="inflight")
        assert entered.wait(1)
        publisher.publish("main", IMAGE, title="unsent-final", final=True)
        start = monotonic()
        publisher.close(timeout=0 if budget == 0 else None)
        assert monotonic() - start < budget + .15
        assert publisher.pending_count == 0
        assert publisher.stats.dropped == 1
        release.set()
        _wait_until(lambda: publisher.stats.sent == 1)
        assert sent == ["inflight"]
    finally:
        release.set()
        publisher.close()


def test_final_retries_with_backoff_even_during_close(monkeypatch):
    attempts = []

    def post(self, body, headers):
        attempts.append(monotonic())
        raise push._UploadError(503, "test")

    monkeypatch.setattr(push.ImagePublisher, "_post", post)
    publisher = push.ImagePublisher(replace(LOCAL, backoff_s=.025, retry=2))
    try:
        publisher.publish("main", IMAGE, title="ordinary")
        _wait_until(lambda: publisher.stats.failed == 1)
        assert len(attempts) == 1
        publisher.publish("main", IMAGE, title="final", final=True)
        publisher.close()
        assert publisher.stats == push.PushStats(0, 2, 0)
        assert len(attempts) == 4
        assert min(attempts[2] - attempts[1], attempts[3] - attempts[2]) >= .020
    finally:
        publisher.close()


class Recorder:
    def __init__(self, snapshot=lambda: None):
        self.frames = []
        self.snapshot = snapshot

    def publish(self, camera, image, *, title, batch_id, final=False):
        if final:
            self.frames.append((camera, title, self.snapshot()))


@pytest.mark.parametrize("film", [False, True])
def test_work_and_film_final_queued_before_tray_reply(tmp_path, film):
    config = load_config("config/nest_clear.yaml")
    pose = (0., 0., 0.)
    cal = Calibration(np.array([[50., 0, 24], [0, 50., 16], [0, 0, 1.]]),
                      np.zeros(5), np.eye(3), np.zeros(3), 100.)
    events = EventRecorder(tmp_path)
    cycle = WorkCycle([pose], lambda _, p: p, lambda xyz: (xyz, xyz), config.vision, tray="test", film_mode=film)
    cycle.start()
    board = Board(work_cycle=cycle, work_action="coarse", detection={"observations": []}, image=IMAGE,
                  actual=pose, task_id=1, request_func=20, mode=Mode.PICKING, next_index=1)
    publisher = Recorder(lambda: board.read("reply_func"))
    ctx = FlowContext(None, config, [pose], RequestTracker(0), events, cal, publisher=publisher)
    node = FinishCapture(ctx)
    node._blackboard = board
    node.perform()
    assert board.read("reply_func") == 9
    assert publisher.frames == [("main", f"盘test {'菲林' if film else '挑毛'} 完成", None)]


def test_manual_baseline_save_enqueues_both_views_before_saved(baseline_rig):
    session, *_ = baseline_rig
    publisher = session.publisher = Recorder(lambda: session.phase)
    cmd(session, "baseline_measure", "success")
    cmd(session, "baseline_save", "confirm")
    cmd(session, "baseline_confirm", "saved", {"accept": True})
    assert publisher.frames[-2:] == [
        ("cam1", "工具1 人工基准 保存成功 正面", "confirm"),
        ("cam2", "工具1 人工基准 保存成功 侧面", "confirm"),
    ]


def test_auto_baseline_final_queued_before_idle_and_plc_ack(request, monkeypatch):
    wire = {}
    publisher = Recorder(lambda: (wire["registers"].read_u16(40934), wire["events"].status.data.get("mode")))
    wire_batch_publisher(monkeypatch, auto, publisher)
    loop = request.getfixturevalue("plc_loop")
    send, registers, _, _, events, _ = loop
    wire.update(registers=registers, events=events)
    point = auto.run_plc_search(loop, 1)
    assert send(130, point) == 130
    assert publisher.frames == [
        ("cam1", "工具1 自动基准 130 最终复测通过 正面", (111, Mode.AUTO_BASELINE.value)),
        ("cam2", "工具1 自动基准 130 最终复测通过 侧面", (111, Mode.AUTO_BASELINE.value)),
    ]


def flow_rig(tmp_path, mode, **values):
    board = Board(task_id=1, mode=mode, **values)
    publisher = Recorder(lambda: (board.read("mode"), board.read("reply_func")))
    ctx = SimpleNamespace(config=load_config("config/nest_clear.yaml"),
                          events=EventRecorder(tmp_path), publisher=publisher)
    return ctx, board, publisher


def test_camcal_failure_enqueues_before_82(tmp_path):
    session = dict(directory="s", start_time="now", shots=1, push_image=IMAGE,
                   push_terminal=("fail", "相机标定 第1张 求解失败", "s"))
    ctx, board, publisher = flow_rig(tmp_path, Mode.CAMERA_CALIBRATING, camcal_session=session,
                                     camcal_result={"step": Step("fail", reason="拟合失败"), "raw_path": None})
    node = Process(ctx)
    node._blackboard = board
    node.perform()
    assert board.read("reply_func") == 82
    assert publisher.frames == [("main", "相机标定 第1张 求解失败", (Mode.CAMERA_CALIBRATING, None))]


def test_tool_offset_failure_enqueues_before_end(tmp_path, monkeypatch):
    ctx, board, publisher = flow_rig(tmp_path, Mode.TOOL_OFFSET, tooloffset_session=None)
    node = ToolOffset(ctx)
    node._blackboard = board
    monkeypatch.setattr(node, "publish", lambda *args, **kwargs: None)
    node._finish_fail("图像不可用")
    assert board.read("reply_func") == 99 and board.read("mode") == Mode.IDLE
    assert publisher.frames[0][:2] == ("main", "工具偏移 失败：图像不可用")
    assert publisher.frames[0][2][0] == Mode.TOOL_OFFSET


def test_tool_change_failure_enqueues_before_131(tmp_path):
    ctx, board, publisher = flow_rig(tmp_path, Mode.CALIBRATING_1, error="识别失败")
    node = CalibrationFailed(ctx)
    node._blackboard = board
    node.perform()
    assert board.read("reply_func") == 131
    assert publisher.frames == [("main", "换针对刀 失败：识别失败", (Mode.CALIBRATING_1, None))]


def test_pick_accuracy_point_and_failure_enqueue_before_reply(tmp_path, monkeypatch):
    samples = []

    def add_sample(*args, **kwargs):
        samples.append({"target": "T03", "pick_z_mm": 1.25})
        return "continue"

    engine = SimpleNamespace(is_v3=True, cfg={}, add_sample=add_sample, samples=samples,
                             candidate=None, skipped=[], plans={})
    path = tmp_path / "tools.yaml"
    session = dict(tool=1, directory="s", start_time="now", shots=1, requests=[], commands=[],
                   engine=engine, tools_path=path, tools_file_version=None, push_pick_crop=IMAGE)
    ctx, board, publisher = flow_rig(tmp_path, Mode.PICK_ACCURACY, pickaccuracy_session=session)
    node = PickAccuracy(ctx)
    node._blackboard = board
    node.stage = "settle_z"
    monkeypatch.setattr(node, "command", lambda allowed: None)
    monkeypatch.setattr(node, "settle_measurement", lambda *args: ((0., 0., 1.25), .001))
    monkeypatch.setattr(node, "publish", lambda *args, **kwargs: None)
    node.on_running()
    assert board.read("reply_func") == 156
    node.fail("取消保存")
    assert board.read("reply_func") == 152
    assert publisher.frames == [
        ("cam2", "工具1 挑取精度 T03 记录成功 Z=1.250 mm", (Mode.PICK_ACCURACY, None)),
        ("cam2", "工具1 挑取精度 失败：取消保存", (Mode.PICK_ACCURACY, 156)),
    ]


def test_tooltip_summary_skips_cached_push_images(tmp_path):
    """换针对刀会话缓存的上位机结果图不得进对刀摘要（12-05 现场 ndarray 导致摘要写入失败）。"""
    import json
    from datetime import datetime
    from types import SimpleNamespace
    import numpy as np
    from nest_clear.record.summary import write_tooltip_summary

    events = SimpleNamespace(clock=lambda: datetime(2026, 12, 5).astimezone(), run_directory=tmp_path, directory=tmp_path)
    session = {"tool": 1, "push_result_views": {"front": np.zeros((4, 4, 3), np.uint8)}}
    write_tooltip_summary(events, session, "成功")
    row = json.loads((tmp_path / "tooltip_summary.jsonl").read_text(encoding="utf-8"))
    assert row["tool"] == 1 and row["result"] == "成功" and "push_result_views" not in row
    assert "push_result_views" in session
