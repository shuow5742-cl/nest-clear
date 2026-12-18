"""小毛两路检测的输出、线程分工与异常传播。"""
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.vision.film_window import WindowLocation
from nest_clear.vision.geometry import Calibration, pixel_to_module
from nest_clear.vision.modes import small
from nest_clear.workers.vision import HairDetector, VisionWorker


@pytest.fixture
def make_worker(monkeypatch):
    config = load_config("config/nest_clear.yaml").vision
    image = np.full((360, 480, 3), 215, np.uint8)
    cv2.line(image, (170, 170), (280, 170), (20, 20, 20), 9)
    cv2.line(image, (200, 210), (290, 205), (45, 102, 145), 7)
    inset = np.float32([(10, 10), (469, 10), (469, 349), (10, 349)])
    calibration = Calibration(np.array([[1000., 0., 240.], [0., 1000., 180.], [0., 0., 1.]]),
                              np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    pose = (0., 0., 0.)
    target = SimpleNamespace(target=SimpleNamespace(xyz=pixel_to_module(240, 180, pose, calibration)))
    cycle = SimpleNamespace(current_target=lambda: target, is_attempted=lambda xyz: False)
    workers = []

    def build(parallel, *, enabled=True):
        vision = replace(config, small_hair=replace(config.small_hair_settings, parallel_detect=parallel),
                         foreign_detector=replace(config.foreign_detector, enabled=enabled),
                         exposure_gate=replace(config.exposure_gate, shadow_record=False))
        detector = HairDetector(vision.small_hair_settings.hair_detector)
        worker = VisionWorker(detector, calibration, 0., 0, vision)
        workers.append(worker)
        monkeypatch.setattr(worker._film_window, "locate",
                            lambda *args, **kwargs: WindowLocation(inset, inset, "markers", 8, 0.))
        return worker, dict(image=image, pose=pose, cycle=cycle)

    yield build
    for worker in workers:
        worker.on_stop()


@pytest.mark.parametrize("stage", ["coarse", "fine"])
def test_parallel_matches_serial(make_worker, stage):
    outputs = []
    for parallel in (False, True):
        worker, payload = make_worker(parallel)
        original = payload["image"].copy()
        result = worker.execute(dict(payload, work_action=stage))
        np.testing.assert_array_equal(payload["image"], original)
        assert result["observations"]
        assert result["foreign_detections"]
        assert result.pop("foreign_elapsed_ms") > 0
        result.pop("elapsed_ms")
        result.pop("film_window_outline")
        result["film_window"].pop("elapsed_ms")
        outputs.append(result)
    assert list(outputs[0]) == list(outputs[1])
    assert outputs[0] == outputs[1]


def test_parallel_color_exception_reaches_caller(make_worker, monkeypatch):
    worker, payload = make_worker(True)
    caller = get_ident()
    legacy_started = Event()
    foreign_started = Event()
    error = RuntimeError("颜色法故障")

    def detect_legacy(_):
        assert get_ident() == caller
        legacy_started.set()
        assert foreign_started.wait(timeout=5)
        return []

    def fail_color(*args, **kwargs):
        assert get_ident() != caller
        foreign_started.set()
        assert legacy_started.wait(timeout=5)
        raise error

    monkeypatch.setattr(worker.detector, "detect", detect_legacy)
    monkeypatch.setattr(small, "project_foreign", fail_color)
    with pytest.raises(RuntimeError) as exc:
        worker.execute(dict(payload, work_action="coarse"))
    assert exc.value is error


def test_parallel_foreign_failure_isolation_matches_serial(make_worker, monkeypatch):
    error = RuntimeError("模拟异物检测故障")
    monkeypatch.setattr(small, "detect_foreign", lambda *args, **kwargs: (_ for _ in ()).throw(error))
    outputs = []
    for parallel in (False, True):
        worker, payload = make_worker(parallel)
        result = worker.execute(dict(payload, work_action="coarse"))
        assert result["foreign"] == ()
        assert result["foreign_error"] == "模拟异物检测故障"
        assert result.pop("foreign_elapsed_ms") >= 0
        result.pop("elapsed_ms")
        result.pop("film_window_outline")
        result["film_window"].pop("elapsed_ms")
        outputs.append(result)
    assert list(outputs[0]) == list(outputs[1])
    assert outputs[0] == outputs[1]


def test_disabled_foreign_does_not_submit(make_worker, monkeypatch):
    worker, payload = make_worker(True, enabled=False)

    def unexpected(*args, **kwargs):
        pytest.fail("颜色法已关闭")

    monkeypatch.setattr(small, "detect_foreign", unexpected)
    assert worker._modes["small"]._executor is None
    result = worker.execute(dict(payload, work_action="coarse"))
    assert "foreign" not in result
    assert "foreign_elapsed_ms" not in result


def test_persistent_executor_reused_across_frames_and_waits_on_legacy_error(make_worker, monkeypatch):
    worker, payload = make_worker(True)
    mode = worker._modes["small"]
    executor = mode._executor
    assert executor is not None

    thread_ids = []
    foreign_finished = Event()
    legacy_error = RuntimeError("旧线检测故障")

    def track_foreign(frame, result, detect, erosion_px):
        thread_ids.append(get_ident())
        result["foreign"] = ()
        result["foreign_elapsed_ms"] = 1.0
        foreign_finished.set()

    monkeypatch.setattr(small, "project_foreign", track_foreign)
    monkeypatch.setattr(worker.detector, "detect", lambda _: [])
    worker.execute(dict(payload, work_action="coarse"))
    assert mode._executor is executor

    foreign_finished.clear()
    monkeypatch.setattr(worker.detector, "detect", lambda _: (_ for _ in ()).throw(legacy_error))
    with pytest.raises(RuntimeError) as exc:
        worker.execute(dict(payload, work_action="coarse"))
    assert exc.value is legacy_error
    assert foreign_finished.is_set()
    assert mode._executor is executor
    assert len(thread_ids) == 2 and thread_ids[0] == thread_ids[1] and thread_ids[0] != get_ident()
