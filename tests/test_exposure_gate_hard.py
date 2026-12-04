"""验证难挑规则、记录与后台影子判定。"""
from dataclasses import replace
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import pytest
import yaml

from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.record.report import _work_stats
from nest_clear.ui.model import picking_text
from nest_clear.ui.status import MainStatus
from nest_clear.vision import exposure_gate, hair_integration
from nest_clear.vision.exposure_gate import ExposureGateConfig, apply, judge
from nest_clear.vision.exposure_shadow import ShadowJudge
from nest_clear.workers.vision import VisionWorker
from test_exposure_gate import CONFIG, DATA, POSE, UM_PER_PX, detection, finish_coarse, frame, new_cycle, region


@pytest.fixture
def candidates():
    image = cv2.imread(str(DATA / "hard_synthetic.png"))
    easy = region(40, 35, 365, 90)
    hard = region(40, 145, 365, 185)
    return image, easy, hard


def observation(candidate, identity=(0., 0., 0.), status="eligible"):
    return SimpleNamespace(candidate=candidate, identity=identity, status=status, reason=None)


def test_hard_features_and_covered_precedence(candidates):
    image, easy, hard = candidates
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cfg = ExposureGateConfig()
    for candidate, expected in [(easy, None), (hard, "hard")]:
        verdict, features = judge(gray, candidate, UM_PER_PX, cfg)
        assert verdict == expected
        assert features["clear_run_mm"] > cfg.min_clear_run_mm
        assert features["would_hard"] is (candidate is hard)
        assert features["fill_ratio"] == pytest.approx(features["dark_area_mm2"] / features["mask_area_mm2"])
    assert judge(gray, easy, UM_PER_PX, cfg)[1]["fill_ratio"] > 0.9
    assert judge(gray, hard, UM_PER_PX, cfg)[1]["fill_ratio"] < 0.1
    verdict, features = judge(gray, hard, UM_PER_PX, replace(cfg, min_clear_run_mm=5))
    assert verdict == "covered"
    assert features["would_hard"]


@pytest.mark.parametrize("skip_hard", [True, False])
def test_apply_hard_can_be_disabled_without_changing_features(candidates, skip_hard):
    image, _, hard = candidates
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    missing = observation(region(0, 0, gray.shape[1] - 1, gray.shape[0] - 1))
    measured = observation(hard)
    cfg = ExposureGateConfig(skip_hard=skip_hard)
    _, (valid, invalid) = apply([measured, missing], gray, UM_PER_PX, cfg, enabled=True)
    assert valid["would_hard"] and valid["hard"] is skip_hard and not valid["covered"]
    assert measured.status == ("hard" if skip_hard else "eligible")
    assert measured.reason == ("hard" if skip_hard else None)
    assert missing.status == "eligible" and missing.reason is None
    assert invalid["unmeasurable"] and not invalid["would_hard"] and not invalid["hard"]
    assert invalid["easy_score"] is None


def test_hard_coarse_and_fine_use_non_pick_status(frame, monkeypatch):
    image, original, cal, config = frame
    cycle = new_cycle(frame, True)
    worker = VisionWorker(SimpleNamespace(detect=lambda _: original), cal, 1, 10,
                          replace(config.vision, exposure_gate=ExposureGateConfig(shadow_record=True)))
    payload = dict(image=image, pose=POSE, cycle=cycle, work_action="coarse")
    coarse = worker.execute(payload)
    legend = Mock()
    monkeypatch.setattr(hair_integration, "_legend", legend)
    hair_integration.render(image, coarse["observations"])
    assert legend.call_args.args[1][-2:] == (("COVERED", (255, 0, 255)), ("HARD", (0, 128, 255)))
    rows, _ = finish_coarse(frame, cycle, coarse)
    assert dict(rows)["detection"]["hard_count"] == 1
    assert dict(rows)["detection"]["rejections"] == {"过短": 1}
    assert dict(rows)["exposure_gate_frame"]["candidates"][0]["hard"]
    assert not cycle.targets and cycle.attempt_count == 0
    assert worker._shadow._executor is None

    cycle = new_cycle(frame, True)
    cycle.on_coarse(POSE, detection(frame, cycle)["observations"])
    result = worker.execute(dict(payload, cycle=cycle, work_action="fine"))["fine_result"]
    assert result.status == "fine_covered"  # 同框层下优先
    worker.detector.detect = lambda _: original[:1]
    result = worker.execute(dict(payload, cycle=cycle, work_action="fine"))["fine_result"]
    assert result.status == "fine_hard" and result.pick_uv is None
    reply = cycle.on_fine(POSE, result)
    assert reply.func_code == 1 and cycle.attempt_count == 0
    assert cycle.attempts_ledger[-1]["outcome"] == "not_sent"
    assert not cycle.is_attempted(coarse["observations"][0].identity)
    stats = _work_stats([{"event": "work_cycle", **reply.event},
                         {"event": "detection", "hard_count": 1}])
    assert not stats["fine_failures"] and stats["hard_count"] == 1


def test_main_status_shows_hard_count(tmp_path):
    status = MainStatus(tmp_path)
    status.observe({"event": "tray_start", "exposure_gate": True})
    status.observe({"event": "detection", "covered_count": 3, "hard_count": 2})
    status.flush()
    assert picking_text(status.data["picking"]).endswith(" · 层下 3 · 难挑 2")


@pytest.mark.parametrize("settings", [
    {"skip_hard": 1}, {"easy_bias": float("inf")},
    {"easy_area_coef": False}, {"easy_fill_coef": "1.691"},
])
def test_hard_config_validates_new_fields_and_loads_legacy(tmp_path, settings):
    data = yaml.safe_load(CONFIG.read_text())
    path = tmp_path / "config.yaml"
    data["vision"]["exposure_gate"] = {"shadow_record": False}
    path.write_text(yaml.safe_dump(data))
    assert load_config(path, require_tools=False).vision.exposure_gate == ExposureGateConfig()
    data["vision"]["exposure_gate"].update(settings)
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match=next(iter(settings))):
        load_config(path, require_tools=False)


def wait_for_shadow(shadow):
    """测试等待真实子进程完成，再走非阻塞回收入口。"""
    from concurrent.futures import wait
    _, pending = wait([shadow._pending[0]], timeout=15)
    assert not pending
    return shadow.poll()


@pytest.mark.parametrize("scale", [UM_PER_PX, 24.36])
def test_shadow_matches_synchronous_features(candidates, scale):
    image, easy, hard = candidates
    edge = region(-3, 40, 42, 90)
    invalid = replace(easy, polygon=())
    observations = [observation(c, (i, 0., 0.)) for i, c in enumerate([easy, hard, edge, invalid])]
    observations.append(observation(easy, status="rejected"))
    cfg = ExposureGateConfig(shadow_record=True)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, expected = apply(observations, gray, scale, cfg, enabled=False)
    shadow = ShadowJudge()
    try:
        assert shadow.submit(observations, image, scale, cfg, frame={"capture_id": "test"})
        # 生产相机可复用输入缓冲，影子必须读取自己的拷贝。
        image[:] = 0
        event, fields = wait_for_shadow(shadow)
    finally:
        shadow.shutdown()
    assert event == "exposure_gate_shadow"
    assert fields["capture_id"] == "test" and fields["dropped"] == 0
    def stable(rows):
        return [{key: value for key, value in row.items() if key != "elapsed_ms"} for row in rows]
    assert stable(fields["candidates"]) == stable(expected)


def test_shadow_child_exception_disables_once(candidates):
    image, easy, _ = candidates
    shadow = ShadowJudge()
    cfg = ExposureGateConfig(shadow_record=True)
    batch = [observation(easy)]
    try:
        # 二通道小图成功提交，由子进程的灰度转换抛出异常。
        assert shadow.submit(batch, image[:, :, :2], UM_PER_PX, cfg, frame={"capture_id": "bad"})
        event, fields = wait_for_shadow(shadow)
        assert event == "exposure_gate_shadow_warning"
        assert fields["capture_id"] == "bad" and fields["reason"]
        assert not shadow.submit(batch, image, UM_PER_PX, cfg, frame={"capture_id": "next"})
        assert shadow.poll() is None
    finally:
        shadow.shutdown()


def test_shadow_submit_drops_busy_frame_and_keeps_median_low(candidates, monkeypatch):
    from concurrent.futures import Future

    image, _, _ = candidates
    image = cv2.resize(image, (586, 439))
    # 60 个约二代大小的候选，模拟可异步回收的进程池。
    batch = [observation(region(20 + i % 10 * 52, 10 + i // 10 * 60,
                                55 + i % 10 * 52, 32 + i // 10 * 60)) for i in range(60)]
    executor = Mock()
    executor.submit.side_effect = lambda *args: Future()
    monkeypatch.setattr("nest_clear.vision.exposure_shadow.ProcessPoolExecutor", Mock(return_value=executor))
    shadow = ShadowJudge()
    cfg = ExposureGateConfig(shadow_record=True)
    timings = []
    try:
        for i in range(20):
            start = perf_counter()
            assert shadow.submit(batch, image, 24.36, cfg, frame={"capture_id": i})
            timings.append((perf_counter() - start) * 1000)
            assert not shadow.submit(batch, image, 24.36, cfg, frame={"capture_id": "drop"})
            assert shadow.dropped == i + 1
            assert shadow.poll() is None
            shadow._pending[0].set_result({"capture_id": i, "candidates": []})
            assert shadow.poll()[1]["dropped"] == i + 1
    finally:
        shadow.shutdown()
    assert median(timings) < 10
    assert executor.submit.call_count == 20
    executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
