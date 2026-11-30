"""验证双相机 Worker 及主程序的设备预检和释放。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.main import Application
from nest_clear.workers.calib_camera import CalibCameraWorker
from sim.fake_plc import FakePLC

ROOT = Path(__file__).resolve().parents[1]


def test_capture_and_mock_offset() -> None:
    """两视图均返回图像，注入针尖偏差后两视图的针尖随之移动。"""
    configs = {name: {"backend": "mock"} for name in ("front", "side")}
    position = [0, 0, 0]
    original = CalibCameraWorker(configs, lambda: position)
    shifted = CalibCameraWorker(configs, lambda: position, [1, 2, 0])
    original.open()
    shifted.open()
    try:
        before = original.execute({})
        after = shifted.execute({})
        assert set(before) == {"front", "side"}
        for name, shift in (("front", 10), ("side", 20)):
            assert before[name].shape == (480, 640)
            # 默认 mock 标定尖从第 450 行起入镜，与上方的工具剪影分开。
            tool_before, ref_before = np.split(before[name] == 0, [450])
            tool_after, ref_after = np.split(after[name] == 0, [450])
            assert np.where(tool_after)[1].mean() - np.where(tool_before)[1].mean() == shift
            assert ref_before.any()
            np.testing.assert_array_equal(ref_after, ref_before)
        position[2] = 1
        front_z = original.execute({})["front"]
        assert np.where(front_z[:450] == 0)[0].mean() > np.where(before["front"][:450] == 0)[0].mean()
        np.testing.assert_array_equal(front_z[450:], before["front"][450:])
    finally:
        original.on_stop()
        shifted.on_stop()


def test_calibration_run_captures_share_sequence_and_archive(tmp_path):
    import json
    from nest_clear.record.events import EventRecorder
    from nest_clear.record.images import ImageArchive
    events = EventRecorder(tmp_path, run=True)
    events.begin_request(7, 110)
    events.next_capture()  # 前一张主相机图。
    archive = ImageArchive(events, True, "png", 3, 30)
    events.archive = archive
    worker = CalibCameraWorker({name: {"backend": "mock"} for name in ("front", "side")}, events=events)
    worker.open()
    try:
        images = worker.execute({"task_id": 7, "request_func": 110, "iteration": 4,
                                 "actual": [1, 2, 3], "target": [1, 2, 3]})
        archive.close()
        rows = [json.loads(line) for line in (events.run_directory / "events.jsonl").read_text().splitlines()]
        captures = [row for row in rows if row["event"] == "capture"]
        assert [row["capture_seq"] for row in captures] == [2, 3]
        assert [row["kind"] for row in captures] == ["calib_front", "calib_side"]
        for row in captures:
            assert row["shot"] == "i04" and row["actual_xyz"] == [1, 2, 3]
            assert row["pc_time_before"] <= row["pc_time_after"]
            assert (tmp_path / row["raw_path"]).exists()
            assert any(w["event"] == "image_written" and w["capture_id"] == row["capture_id"] for w in rows)
        assert all(images.raw_paths.values())
    finally:
        worker.on_stop()


def test_capture_failure_identifies_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    """单台采图失败时保留视图、后端和现场排查建议。"""
    worker = CalibCameraWorker({name: {"backend": "mock"} for name in ("front", "side")})
    worker.open()
    monkeypatch.setattr(worker.cameras["side"], "position", lambda: 1 / 0)
    try:
        with pytest.raises(GuardError) as error:
            worker.execute({})
        assert all(text in str(error.value) for text in ("side", "mock", "检查"))
    finally:
        worker.on_stop()


def test_open_failure_releases_first_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    """侧面相机预检失败时释放已打开的正面设备。"""
    from nest_clear.devices.calib_cameras import CalibCamera
    closed = []
    monkeypatch.setattr('nest_clear.workers.calib_camera.resolve_tooltip_roles', lambda *args: {
        'front': '/dev/v4l/by-path/pci-usb-0:5:1.0-video-index0',
        'side': '/dev/v4l/by-path/pci-usb-0:6:1.0-video-index0'})
    def fail_open(camera):
        if camera.name == 'side': raise RuntimeError('side uvc 打开失败')
        camera.device = object()
    def close(camera):
        if camera.device is not None: closed.append(camera.name)
        camera.device = None
    monkeypatch.setattr(CalibCamera, 'open', fail_open)
    monkeypatch.setattr(CalibCamera, 'close', close)
    worker = CalibCameraWorker({name: {'backend': 'uvc', 'device': 'auto'} for name in ('front', 'side')})
    with pytest.raises(GuardError, match='side uvc'):
        worker.open()
    worker.on_stop()
    assert closed == ['front']


def test_application_attaches_and_closes_calibration_cameras(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """启用时预检并装配两台模拟相机，退出时关闭它们。"""
    closed = []
    from nest_clear.devices.calib_cameras import CalibCamera

    original_close = CalibCamera.close

    def close(camera: CalibCamera) -> None:
        """记录关闭动作并保留真实清理逻辑。"""
        closed.append(camera.name)
        original_close(camera)

    monkeypatch.setattr(CalibCamera, "close", close)
    with FakePLC() as plc:
        config = load_config(ROOT / "config/nest_clear.yaml")
        config = replace(
            config,
            plc=replace(config.plc, ip=plc.host, port=plc.port),
            vision=replace(config.vision, camera_backend="mock"),
            tool_calibration=replace(config.tool_calibration, enabled=True, cameras={name: {"backend": "mock"} for name in ("front", "side")}),
            record_directory=str(tmp_path),
        )
        app = Application(config, ROOT / "config/nest_clear.yaml")
        assert app.calib_camera is not None
        app.calib_camera.open()
        app.close()
        assert sorted(closed) == ["front", "side"]


@pytest.mark.parametrize("enabled", [True, False])
def test_application_camera_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """启动时不打开对刀设备；关闭时不创建设备。"""
    calls = []

    def fail_open(self: object) -> None:
        """模拟指定设备无法打开并记录预检调用。"""
        calls.append(self)
        raise GuardError("TEST", "side 打开失败", "后端 uvc", "检查连接")

    monkeypatch.setattr("nest_clear.devices.calib_cameras.CalibCamera.open", fail_open)
    with FakePLC() as plc:
        config = load_config(ROOT / "config/nest_clear.yaml")
        config = replace(
            config,
            plc=replace(config.plc, ip=plc.host, port=plc.port),
            vision=replace(config.vision, camera_backend="mock"),
            tool_calibration=replace(config.tool_calibration, enabled=enabled),
            record_directory=str(tmp_path),
        )
        app = Application(config, ROOT / "config/nest_clear.yaml")
        try:
            assert (app.calib_camera is not None) is enabled
            assert not calls
        finally:
            app.close()


def test_warmup_discards_frames_until_stable_and_warns_on_timeout(tmp_path, caplog):
    """验证相机打开后至少丢 3 帧并等待连续两帧均值变化 <3%，最多再丢 10 帧且超时告警继续；及立即发布实时图。"""
    from nest_clear.record.events import EventRecorder
    from nest_clear.paths import live_image_file

    events = EventRecorder(tmp_path, run=True)
    worker = CalibCameraWorker({name: {"backend": "mock", "warmup": True} for name in ("front", "side")}, events=events)

    # front: 前 3 帧仍在剧烈变化 (50, 100, 150)，第 4 帧 200，第 5 帧 200 (变化 0% < 3%) -> 丢 5 帧后取正式帧 200
    front_means = iter([50, 100, 150, 200, 200] + [201] * 10)
    # side: 一直剧烈振荡 (50 <-> 200)，丢满 3 + 10 = 13 帧后记录告警继续，取第 14 帧起
    side_seq = [50 if i % 2 == 0 else 200 for i in range(13)] + [180, 181, 182, 183, 184]
    side_means = iter(side_seq)

    worker.cameras["front"].capture = lambda: np.full((32, 32), next(front_means), dtype=np.uint8)
    worker.cameras["side"].capture = lambda: np.full((32, 32), next(side_means), dtype=np.uint8)

    try:
        with caplog.at_level("WARNING"):
            images = worker.execute({"stage": "baseline_auto", "frames_per_view": 5})
        assert [int(f[0, 0]) for f in images.frames["front"]] == [201] * 5
        assert [int(f[0, 0]) for f in images.frames["side"]] == [180, 181, 182, 183, 184]
        assert any("预热 13 帧" in rec.message for rec in caplog.records)
        assert live_image_file(tmp_path, "auto_baseline_front").is_file()
        assert live_image_file(tmp_path, "auto_baseline_side").is_file()

        # 已打开期间再次采图不重复预热
        front_next = iter([111, 112, 113, 114, 115])
        side_next = iter([211, 212, 213, 214, 215])
        worker.cameras["front"].capture = lambda: np.full((32, 32), next(front_next), dtype=np.uint8)
        worker.cameras["side"].capture = lambda: np.full((32, 32), next(side_next), dtype=np.uint8)
        second = worker.execute({"stage": "baseline_auto", "frames_per_view": 5})
        assert [int(f[0, 0]) for f in second.frames["front"]] == [111, 112, 113, 114, 115]
        assert [int(f[0, 0]) for f in second.frames["side"]] == [211, 212, 213, 214, 215]

        # 关闭后重新打开会重新预热（至少丢 3 帧）
        worker.on_stop()
        reopen_front = iter([120, 120, 120, 222, 223, 224, 225, 226])
        reopen_side = iter([130, 130, 130, 232, 233, 234, 235, 236])
        worker.cameras["front"].capture = lambda: np.full((32, 32), next(reopen_front), dtype=np.uint8)
        worker.cameras["side"].capture = lambda: np.full((32, 32), next(reopen_side), dtype=np.uint8)
        reopened = worker.execute({"stage": "baseline_auto", "frames_per_view": 5})
        assert [int(f[0, 0]) for f in reopened.frames["front"]] == [222, 223, 224, 225, 226]
        assert [int(f[0, 0]) for f in reopened.frames["side"]] == [232, 233, 234, 235, 236]

        # 非 mock（如 uvc）默认启用预热
        worker.on_stop()
        for name in ("front", "side"):
            cam = worker.cameras[name]
            cam.backend = "uvc"
            cam.config["backend"] = "uvc"
            cam.config.pop("warmup", None)
            cam.open = lambda c=cam: setattr(c, "device", type("Dev", (), {"get": lambda self, k: 1})())
            cam.close = lambda c=cam: setattr(c, "device", None)
            cam.actual_settings = {"device": f"/dev/video{name}"}
        worker.resolve_roles = lambda: {"front": "/dev/videofront", "side": "/dev/videoside"}
        uvc_f = iter([50, 100, 100, 201, 202, 203, 204, 205])
        uvc_s = iter([60, 110, 110, 211, 212, 213, 214, 215])
        worker.cameras["front"].capture = lambda: np.full((32, 32), next(uvc_f), dtype=np.uint8)
        worker.cameras["side"].capture = lambda: np.full((32, 32), next(uvc_s), dtype=np.uint8)
        uvc_imgs = worker.execute({"stage": "baseline_auto", "frames_per_view": 5})
        assert [int(f[0, 0]) for f in uvc_imgs.frames["front"]] == [201, 202, 203, 204, 205]
        assert [int(f[0, 0]) for f in uvc_imgs.frames["side"]] == [211, 212, 213, 214, 215]
    finally:
        worker.on_stop()


def test_prepare_parallel_preserves_frames_and_recognition(tmp_path):
    import threading

    from nest_clear.baseline.auto_capture import FocusCapture
    from nest_clear.baseline.auto_config import AutoBaselineConfig
    from nest_clear.paths import live_image_file
    from nest_clear.record.events import EventRecorder

    cameras = {name: {'backend': 'mock', 'warmup': True, 'noise_px': .5} for name in ('front', 'side')}
    reference = CalibCameraWorker(cameras)
    events = EventRecorder(tmp_path)
    worker = CalibCameraWorker(cameras, events=events)
    rendezvous = threading.Barrier(2)
    for name, camera in worker.cameras.items():
        original_open = camera.open
        original_capture = camera.capture
        def open_camera(original_open=original_open):
            rendezvous.wait(3)
            original_open()

        def capture(name=name, original_capture=original_capture, reads=iter(range(1, 9))):
            index = next(reads)
            rendezvous.wait(3)
            if index == 5:
                # Read 4 was the first formal frame and must already be visible.
                assert live_image_file(tmp_path, f'auto_baseline_{name}').exists()
            return original_capture()

        camera.open = open_camera
        camera.capture = capture

    try:
        request = {'frames_per_view': 5, 'stage': 'baseline_auto'}
        expected = reference.execute(request)
        timing = {}
        actual = worker.execute({**request, 'prepare_timings': timing})
        detector = {name: {'method': 'silhouette', 'direction': [0, 1]} for name in cameras}
        matcher = FocusCapture(detector, AutoBaselineConfig())
        for name in cameras:
            assert len(actual.frames[name]) == len(expected.frames[name]) == 5
            np.testing.assert_array_equal(actual.frames[name], expected.frames[name])
            assert timing['cameras'][name]['warmup_discarded'] == 3
        measured = matcher.measure(actual, (0., 0., 0.))
        assert measured == matcher.measure(expected, (0., 0., 0.))
        assert all(view['identified_frames'] == 5 for view in measured.views.values())
    finally:
        worker.on_stop()
        reference.on_stop()


def test_prepare_reuses_recent_preview_but_reopens_expired_preview(monkeypatch):
    from nest_clear.workers import calib_camera

    worker = CalibCameraWorker({name: {'backend': 'mock', 'warmup': True} for name in ('front', 'side')})
    now = calib_camera.time.monotonic()
    retained_times = iter([now, now - 2.1])
    try:
        for name in worker.cameras:
            # Simulate that the same process has already opened both streams.
            worker.cameras[name].open()
            with monkeypatch.context() as patch:
                patch.setattr(calib_camera.time, 'monotonic', lambda: next(retained_times))
                worker.retain_preview(name)
        timings = {}
        worker.execute({'stage': 'baseline_auto', 'frames_per_view': 5, 'prepare_timings': timings})
        assert timings['cameras']['front']['reused_preview']
        assert timings['cameras']['front']['warmup_discarded'] == 0
        assert not timings['cameras']['side']['reused_preview']
        assert timings['cameras']['side']['warmup_discarded'] == 3
    finally:
        worker.on_stop()


def test_baseline_auto_steady_state_captures_in_parallel():
    import threading

    cameras = {name: {'backend': 'mock'} for name in ('front', 'side')}
    worker = CalibCameraWorker(cameras)
    worker.open()
    rendezvous = threading.Barrier(2)
    for camera in worker.cameras.values():
        original_capture = camera.capture
        def parallel_capture(original_capture=original_capture):
            rendezvous.wait(3)
            return original_capture()
        camera.capture = parallel_capture
    try:
        images = worker.execute({'stage': 'baseline_auto', 'frames_per_view': 3})
        assert all(len(images.frames[name]) == 3 for name in ('front', 'side'))
    finally:
        worker.on_stop()
