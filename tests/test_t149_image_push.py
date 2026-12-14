from dataclasses import replace
"""电气上位机关键帧接口、性能和真实流程出口。"""

from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from datetime import datetime
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
import socket
import statistics
from threading import Event, Thread, current_thread
import time

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.config import ImagePushConfig, load_config
from nest_clear.display import push
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.leaves import CommitReply
from nest_clear.flow.modes import Mode
from nest_clear.flow.picking import FinishCapture
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair_integration import FINE_VIEW_COLOR, measure
from test_hair_integration import Board, Events, candidate


def _wait_until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "等待后台发送线程超时"
        time.sleep(.005)


@contextmanager
def _publisher(**options):
    # 自测只允许本机地址（conftest 设置 NEST_CLEAR_IMAGE_PUSH_LOOPBACK_ONLY=1）；未指定时用本机占位地址，_send 由用例替换。
    options.setdefault("url", "http://127.0.0.1:9/upload")
    options.setdefault("source_ip", "127.0.0.1")
    publisher = push.ImagePublisher(replace(ImagePushConfig(enabled=True), **options))
    try:
        yield publisher
    finally:
        publisher.close()


def _multipart(content_type, body):
    message = (b"Content-Type: " + content_type.encode("ascii")
               + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    parts = {}
    for part in BytesParser(policy=policy.default).parsebytes(message).iter_parts():
        key = part.get_param("name", header="Content-Disposition")
        assert key not in parts
        parts[key] = part
    return parts


@contextmanager
def _receiver(transport, monkeypatch, status=200):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            parts = _multipart(self.headers["Content-Type"], body)
            assert self.path == "/upload"
            assert {"file", "camera", "batch_id", "photo_key", "timestamp"} <= parts.keys()
            assert len(body) <= 20 * 1024 * 1024
            uploaded = parts.pop("file")
            assert uploaded.get_content_type() == "image/jpeg"
            fields = {name: part.get_payload(decode=True).decode("utf-8")
                      for name, part in parts.items()}
            assert fields["camera"] in ("main", "cam1", "cam2")
            datetime.strptime(fields["timestamp"], "%Y-%m-%d %H:%M:%S")
            assert uploaded.get_filename() == fields["photo_key"] + ".jpg"
            image = cv2.imdecode(np.frombuffer(uploaded.get_payload(decode=True), np.uint8), cv2.IMREAD_COLOR)
            assert image is not None and image.shape[0] * image.shape[1] <= 16_000_000
            received.append((fields, image))
            code = status if len(received) <= 2 else 200
            response = b'{"success":true}' if code == 200 else b'{"success":false,"error":"test error"}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    if transport == "memory":
        # 保留 http.client 和 HTTP 请求处理器的真实字节格式，仅在内存中传输。
        class MemorySocket:
            def __init__(self):
                self.request_bytes = BytesIO()

            def settimeout(self, timeout):
                pass

            def sendall(self, data):
                self.request_bytes.write(data)

            def makefile(self, mode):
                self.request_bytes.seek(0)
                request_bytes, response_bytes = self.request_bytes, BytesIO()

                class MemoryHandler(Handler):
                    def setup(self):
                        self.rfile, self.wfile = request_bytes, response_bytes

                    def finish(self):
                        pass

                MemoryHandler(self, ("127.0.0.1", 0), None)
                response_bytes.seek(0)
                return response_bytes

            def close(self):
                self.request_bytes.close()

        def connect(connection):
            connection.sock = MemorySocket()

        monkeypatch.setattr(push.HTTPConnection, "connect", connect)
        yield "http://127.0.0.1:8088/upload", received
        return

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/upload", received
        finally:
            server.shutdown()
            thread.join(timeout=1)


@pytest.fixture(params=[pytest.param("tcp", marks=pytest.mark.tcp), "memory"])
def http_transport(request):
    return request.param


def test_http_multipart_order_size_and_jpeg(http_transport, monkeypatch):
    with _receiver(http_transport, monkeypatch) as (url, received), _publisher(url=url, max_width=80) as publisher:
        large = np.full((100, 200, 3), (31, 139, 220), np.uint8)
        small = large[:30, :60].copy()
        publisher.publish("main", large, title="盘1 粗拍", batch_id="tray")
        publisher.publish("cam1", small, title="左", batch_id="pair1", position="P1")
        publisher.publish("cam2", large, title="右", batch_id="pair1")
        publisher.publish("cam1", small, title="下一轮左", batch_id="pair2")
        publisher.publish("main", large, title="盘1 精定位", batch_id="tray")
        _wait_until(lambda: publisher.stats.sent == 5)
        assert [fields["camera"] for fields, _ in received] == ["main", "cam1", "cam2", "cam1", "main"]
        assert [fields["batch_id"] for fields, _ in received] == ["tray", "pair1", "pair1", "pair2", "tray"]
        assert received[1][0]["position"] == "P1"
        assert [image.shape[:2] for _, image in received] == [(40, 80), (30, 60), (40, 80), (30, 60), (40, 80)]
        assert np.allclose(received[0][1][20, 40], large[0, 0], atol=3)


def _failure_sequence(publisher):
    image = np.zeros((16, 32, 3), np.uint8)
    for count in (1, 2):
        publisher.publish("main", image, title="failed")
        _wait_until(lambda: publisher.stats.failed == count)
    start = time.perf_counter()
    publisher.publish("main", image, title="during backoff")
    assert time.perf_counter() - start < .005
    assert publisher.pending_count == 0
    assert publisher.stats == push.PushStats(sent=0, failed=2, dropped=1)


@pytest.mark.parametrize("status", [400, 503])
def test_http_status_and_recovery(http_transport, status, caplog, monkeypatch):
    caplog.set_level("INFO", logger=push.__name__)
    with _receiver(http_transport, monkeypatch, status) as (url, received), _publisher(url=url, backoff_s=.2) as publisher:
        _failure_sequence(publisher)
        assert len(received) == 2
        assert sum(f"HTTP {status}" in record.message for record in caplog.records) == 1
        assert "test error" in caplog.text
        time.sleep(.22)
        publisher.publish("main", np.zeros((12, 12, 3), np.uint8), title="recovery")
        _wait_until(lambda: publisher.stats.sent == 1)
        assert "关键帧推送已恢复" in caplog.text


def test_http_retry_is_bounded_and_counts_one_frame(monkeypatch, caplog):
    with _receiver("memory", monkeypatch, 503) as (url, received), _publisher(url=url, backoff_s=.01) as publisher:
        publisher.publish("main", np.zeros((12, 12, 3), np.uint8), title="retry", final=True)
        _wait_until(lambda: publisher.stats.sent == 1)
        assert len(received) == 3
        assert publisher.stats == push.PushStats(1, 0, 0)
        assert sum("HTTP 503" in record.message for record in caplog.records) == 1


@pytest.mark.tcp
def test_real_connection_refused():
    # 绑定本地端口但不 listen，使连接被拒绝且端口不会被其他测试抢占。
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/upload"
        with _publisher(url=url, backoff_s=2, connect_timeout_s=.2) as publisher:
            _failure_sequence(publisher)


@pytest.mark.parametrize("status", [400, 503, None])
def test_http_failures_without_tcp(monkeypatch, status, caplog):
    requests = []

    class Connection:
        def __init__(self, host, port, *, timeout, source_address):
            assert source_address == ("127.0.0.1", 0)
            assert (host, port, timeout) == ("127.0.0.1", 8088, 1.0)
            self.sock = self

        def connect(self):
            if status is None:
                raise ConnectionRefusedError("connection refused")

        def settimeout(self, timeout):
            assert timeout == 3.0

        def request(self, method, path, *, body, headers):
            assert (method, path) == ("POST", "/upload")
            data = b"".join(body)
            assert len(data) == int(headers["Content-Length"])
            parts = _multipart(headers["Content-Type"], data)
            assert parts["file"].get_content_type() == "image/jpeg"
            assert parts["file"].get_filename() == "failed.jpg"
            assert cv2.imdecode(np.frombuffer(parts["file"].get_payload(decode=True), np.uint8),
                                cv2.IMREAD_COLOR).shape == (16, 32, 3)
            requests.append(path)

        def getresponse(self):
            return self

        def read(self, count):
            return b"X" * (count - 1) + b"Y"

        def close(self):
            pass

    Connection.status = status
    monkeypatch.setattr(push, "HTTPConnection", Connection)
    with _publisher(url="http://127.0.0.1:8088/upload", backoff_s=2) as publisher:
        _failure_sequence(publisher)
        if status is None:
            assert "connection refused" in caplog.text
        else:
            assert len(requests) == 2
            errors = [record.message for record in caplog.records if f"HTTP {status}" in record.message]
            assert len(errors) == 1
            assert errors[0].endswith("X" * 200) and not errors[0].endswith("X" * 201)


def test_queue_discards_oldest_and_keeps_references(monkeypatch, caplog):
    entered, release = Event(), Event()
    received = []

    def send(publisher, frame):
        received.append(frame)
        assert current_thread().daemon
        entered.set()
        assert release.wait(3)

    monkeypatch.setattr(push.ImagePublisher, "_send", send)
    with _publisher(queue_size=2) as publisher:
        image = np.zeros((32, 32, 3), np.uint8)
        try:
            publisher.publish("main", image, title="in progress")
            assert entered.wait(2)
            for title in ("oldest", "next", "latest"):
                publisher.publish("main", image, title=title)
            publisher.publish("invalid", image, title="invalid")
            publisher.publish([], image, title="invalid")
            assert publisher.pending_count == 2 and publisher.stats.dropped == 3
        finally:
            release.set()
        _wait_until(lambda: publisher.stats.sent == 3)
        assert [frame.title for frame in received] == ["in progress", "next", "latest"]
        assert all(frame.image is image for frame in received)
        assert "非法 camera" in caplog.text


@pytest.mark.parametrize("config", [ImagePushConfig(), ImagePushConfig(enabled=True, url="file:///upload")])
def test_inactive_does_not_start_thread(config, monkeypatch):
    def unexpected_thread(*args, **kwargs):
        pytest.fail("停用的 publisher 启动了线程")

    monkeypatch.setattr(push, "Thread", unexpected_thread)
    publisher = push.ImagePublisher(config)
    publisher.publish("main", None, title="disabled")
    publisher.close()
    assert not publisher.enabled and publisher.stats == push.PushStats(0, 0, 0)


def test_close_bounds_wait(monkeypatch):
    entered, release = Event(), Event()

    def stuck_send(*args):
        entered.set()
        assert release.wait(3)

    monkeypatch.setattr(push.ImagePublisher, "_send", stuck_send)
    with _publisher() as publisher:
        image = np.zeros((32, 32, 3), np.uint8)
        publisher.publish("main", image, title="in flight")
        assert entered.wait(2)
        publisher.publish("main", image, title="pending")
        try:
            start = time.perf_counter()
            publisher.close(timeout=.03)
            assert time.perf_counter() - start < .2
            assert not publisher.enabled and publisher.pending_count == 0
            assert publisher.stats.dropped == 1
        finally:
            release.set()


def _publish_benchmark(publisher):
    image = np.zeros((3036, 4024, 3), np.uint8)
    samples = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        publisher.publish("main", image, title="4024×3036")
        samples.append((time.perf_counter_ns() - start) / 1e6)
        assert publisher.pending_count <= 8
    print(f"publish 1000 次，中位数 {statistics.median(samples):.6f} ms，最大 {max(samples):.6f} ms")
    assert statistics.median(samples) < .2
    assert max(samples) < 5


def test_publish_benchmark_with_slow_refused_connection(monkeypatch):
    entered, release = Event(), Event()

    class RefusedConnection:
        def __init__(self, *args, **kwargs):
            pass

        def connect(self):
            entered.set()
            assert release.wait(3)
            raise ConnectionRefusedError("simulation")

        def close(self):
            pass

    monkeypatch.setattr(push, "HTTPConnection", RefusedConnection)
    with _publisher(url="http://127.0.0.1:8088/upload") as publisher:
        try:
            publisher.publish("main", np.zeros((3036, 4024, 3), np.uint8), title="initial frame")
            assert entered.wait(2)
            _publish_benchmark(publisher)
            assert publisher.pending_count == 8
            assert publisher.stats.dropped == 992
        finally:
            release.set()
        _wait_until(lambda: publisher.stats.failed == 2)


@pytest.mark.tcp
def test_publish_benchmark_with_real_unreachable_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        with _publisher(url=f"http://127.0.0.1:{sock.getsockname()[1]}/upload") as publisher:
            _publish_benchmark(publisher)
            _wait_until(lambda: publisher.stats.failed == 2)


def _config_path(tmp_path, options):
    data = yaml.safe_load(Path("config/nest_clear.yaml").read_text())
    data.pop("image_push")
    if options is not None:
        data["image_push"] = options
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_config_default_and_explicit(tmp_path):
    assert load_config(_config_path(tmp_path, None)).image_push == ImagePushConfig()
    assert load_config("config/nest_clear.yaml").image_push == replace(
        ImagePushConfig(), enabled=True, url="http://192.168.10.111:8088/upload")
    options = {"enabled": True, "url": "http://127.0.0.1:8088/upload", "queue_size": 3,
               "connect_timeout_s": .25, "retry": 1, "max_width": 800, "jpeg_quality": 100}
    config = load_config(_config_path(tmp_path, options)).image_push
    assert config == replace(ImagePushConfig(), **options)
    with pytest.raises(FrozenInstanceError):
        config.enabled = False


@pytest.mark.parametrize(("options", "field"), [
    ([], "image_push"), ({"unknown": False}, "image_push"), ({1: True, "q": 2}, "image_push"),
    ({"enabled": 1}, "enabled"), ({"url": "ftp://host/upload"}, "url"),
    ({"url": "https://host/upload"}, "url"), ({"url": "http:///upload"}, "url"),
    ({"url": "http://host:70000/upload"}, "url"), ({"url": "http://host /upload"}, "url"),
    ({"url": 8}, "url"), ({"connect_timeout_s": 0}, "connect_timeout_s"),
    ({"upload_timeout_s": float("inf")}, "upload_timeout_s"), ({"backoff_s": True}, "backoff_s"),
    ({"retry": -1}, "retry"), ({"retry": 1.0}, "retry"), ({"queue_size": 0}, "queue_size"),
    ({"max_width": True}, "max_width"), ({"jpeg_quality": -1}, "jpeg_quality"),
    ({"jpeg_quality": 101}, "jpeg_quality"),
])
def test_config_invalid(tmp_path, options, field):
    with pytest.raises(GuardError) as error:
        load_config(_config_path(tmp_path, options))
    assert error.value.code == "CONFIG-INVALID"
    assert error.value.where == ("配置项 image_push" if field == "image_push" else f"配置项 image_push.{field}")


@pytest.mark.parametrize(("film", "committed"), [(False, 3), (False, 999), (True, 3)])
def test_work_and_film_capture_push(film, committed, tmp_path):
    order = []

    class Publisher:
        def publish(self, camera, image, *, title, batch_id, final=False):
            order.append(("publish", image, image.copy(), camera, title, batch_id))

    class Archive:
        def rendered(self, image, *args, **kwargs):
            order.append(("archive", image))

        def rendered_deferred(self, render_fn, *args, on_rendered=None, **kwargs):
            image = render_fn()
            if on_rendered is not None:
                on_rendered(image)
            self.rendered(image)

    class FlowEvents(Events):
        def emit(self, event, **kwargs):
            super().emit(event, **kwargs)
            if event == "reply":
                order.append(("reply", kwargs["func"]))

    config = load_config("config/nest_clear.yaml")
    calibration = Calibration(np.array([[2000., 0, 320], [0, 2000., 240], [0, 0, 1]]),
                              np.zeros(5), np.eye(3), np.zeros(3), 100.)
    events = FlowEvents()
    events.directory = events.run_directory = tmp_path
    events.archive = Archive()
    events.tray_id = "test"
    pose = (0., 0., 0.)
    ctx = FlowContext(None, config, [pose], RequestTracker(0), events, calibration, publisher=Publisher())
    cycle = WorkCycle([pose], lambda _, p: p, lambda xyz: (xyz, xyz),
                      replace(config.vision, cap_ratio=1), tray="test", film_mode=film)
    cycle.start()
    raw = candidate(w=32, h=24)
    raw = replace(raw, pick_uv=(350, 265), identity_uv=(350, 265), bbox=(334, 253, 366, 277),
                  polygon=((334, 253), (366, 253), (366, 277), (334, 277)))
    image = np.full((480, 640, 3), 160, np.uint8)

    def observation():
        target = measure(raw, pose, calibration, config.vision.hair_detector)
        target.status, target.reason, target.film_label = "eligible", None, "T02"
        return target

    board = Board(work_cycle=cycle, work_action="coarse", detection={"observations": [observation()]},
                  image=image, capture_id="coarse", actual=pose, task_id=1,
                  raw_path="capture.png", next_index=1, request_func=20, mode=Mode.PICKING)
    finish = FinishCapture(ctx)
    commit = CommitReply(events, ctx)
    for leaf in (finish, commit):
        leaf._blackboard = board
    finish.perform()
    assert [row[0] for row in order] == (["publish", "archive"] if film else [])
    board.data.update(committed_func=board.read("reply_func"), started=time.monotonic())
    commit.perform()
    assert [row[0] for row in order] == (["publish", "archive", "reply"] if film else ["reply", "publish", "archive"])
    coarse = next(row for row in order if row[0] == "publish")
    assert coarse[3:] == ("main", f"盘test {'菲林 ' if film else ''}粗拍 第1拍", "test")
    assert not np.any(np.all(coarse[1] == FINE_VIEW_COLOR, axis=2))
    assert coarse[1] is next(row[1] for row in order if row[0] == "archive")
    assert not np.shares_memory(coarse[1], image)

    order.clear()
    cycle.begin_fine("fine", 2, 20)
    target = observation()
    result = FineResult("ok", candidate=raw, pick_uv=raw.pick_uv, target_xyz=target.target.xyz)
    board.data.update(work_action="fine", detection={"observations": [target], "fine_result": result},
                      capture_id="fine", task_id=2)
    finish.perform()
    assert board.read("reply_func") == 3
    assert [row[0] for row in order] == (["publish", "archive"] if film else [])
    board.data.update(committed_func=committed, started=time.monotonic())
    commit.perform()
    assert [row[0] for row in order] == (["publish", "archive", "reply"] if film else ["reply", "publish", "archive"])
    fine = next(row for row in order if row[0] == "publish")
    assert fine[3:] == ("main", f"盘test {'菲林 精拍' if film else '精定位'}", "test")
    assert np.array_equal(fine[1][240, 240], FINE_VIEW_COLOR)
    assert np.array_equal(fine[1][210, 280], (160, 160, 160))
    assert np.array_equal(fine[1][200, 100], (104, 104, 104))
    assert fine[1] is next(row[1] for row in order if row[0] == "archive")
    assert not np.shares_memory(fine[1], image)
    if film:
        assert np.array_equal(fine[1][253, 334], (255, 255, 255))
    elif committed == 3:
        assert np.array_equal(fine[1][265, 358], (255, 255, 0))
        assert np.array_equal(fine[1][265, 350], image[265, 350])
    else:
        assert order[0] == ("reply", 999)
        assert not np.array_equal(fine[1][265, 358], (255, 255, 0))
        return

    cycle.mark_done(3, 0)
    cycle.on_picked()
    cycle.on_next()
    order.clear()
    board.data.update(work_action="coarse", detection={"observations": [observation()]},
                      capture_id="review", task_id=4)
    finish.perform()
    assert [row[0] for row in order] == (["publish", "archive"] if film else [])
    board.data.update(committed_func=board.read("reply_func"), started=time.monotonic())
    commit.perform()
    assert [row[0] for row in order] == (["publish", "archive", "reply"] if film else ["reply", "publish", "archive"])
    conclusion = next(row for row in order if row[0] == "publish")
    assert conclusion[4] == ("盘test 菲林 完成" if film else "盘test 挑毛 完成")
    assert np.array_equal(coarse[1], coarse[2]) and np.array_equal(fine[1], fine[2])
    assert np.all(image == 160)


def test_selftest_refuses_non_loopback_push(monkeypatch):
    """自测环境下推送地址不是本机时必须停用，防止测试图推到现场电气上位机。"""
    monkeypatch.setenv(push.LOOPBACK_ONLY_ENV, "1")
    publisher = push.ImagePublisher(ImagePushConfig(enabled=True, url="http://192.168.10.99:8088/upload"))
    try:
        assert not publisher.enabled
    finally:
        publisher.close()
