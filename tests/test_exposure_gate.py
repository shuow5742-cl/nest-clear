"""验证裸露筛选的实验复现、工作流程与默认兼容性。"""
from dataclasses import replace
from hashlib import sha256
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from nest_clear import exposure_gate_mode
from nest_clear.config import load_config
from nest_clear.flow.leaves import CommitReply
from nest_clear.flow.picking import FinishCapture
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.record.report import _work_stats
from nest_clear.ui.model import picking_text
from nest_clear.ui.status import MainStatus
from nest_clear.vision import exposure_gate, hair_integration
from nest_clear.vision.exposure_gate import ExposureGateConfig, clear_run_mm, judge
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair import HairCandidate
from nest_clear.workers.vision import VisionWorker
from test_hair_integration import Board, Events


DATA = Path(__file__).parent / "data" / "exposure_gate"
SAMPLES = json.loads((DATA / "candidates.json").read_text())
CONFIG = Path("config/nest_clear.yaml")
POSE = (0., 0., 0.)
UM_PER_PX = 6.959
MAGENTA = (255, 0, 255)


@pytest.mark.parametrize("sample", SAMPLES, ids=[sample["id"] for sample in SAMPLES])
def test_clear_run_reproduces_t157_original(sample):
    image = cv2.imread(str(DATA / sample["image"]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    run = clear_run_mm(gray, sample["polygon"], sample["um_per_px"], ExposureGateConfig())
    assert run == pytest.approx(sample["clear_run_mm_0_55"], abs=0.02)


@pytest.mark.parametrize("gray, polygon", [
    (np.zeros((100, 120), np.uint8), [(31, 31), (85, 31), (85, 61), (31, 61)]),
    (np.full((100, 120), 200, np.uint8), [(0, 0), (119, 0), (119, 99), (0, 99)]),
    (np.full((100, 120), 200, np.uint8), []),
])
def test_unmeasurable_is_passed(gray, polygon):
    covered, features = judge(gray, SimpleNamespace(polygon=polygon), UM_PER_PX, ExposureGateConfig())
    assert not covered
    assert features["unmeasurable"] and features["clear_run_mm"] is None
    assert features["elapsed_ms"] >= 0


def region(x0, y0, x1, y1):
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    return HairCandidate(center, None, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                         (x0, y0, x1, y1), center, x1 - x0, (x1 - x0) * (y1 - y0),
                         None, None, None, "test")


@pytest.fixture
def frame():
    line = region(65, 82, 410, 94)
    blob = region(140, 160, 300, 225)
    tiny = region(30, 250, 50, 254)
    image = np.full((384, 512, 3), 200, np.uint8)
    cv2.rectangle(image, (65, 82), (410, 94), (45, 45, 45), -1)
    cv2.ellipse(image, (220, 192), (68, 28), 0, 0, 360, (128, 128, 128), -1)
    crop = image[150:236, 130:310]
    crop[:] = cv2.GaussianBlur(crop, (21, 21), 5)
    cal = Calibration(np.array([[1000 / UM_PER_PX, 0, 256], [0, 1000 / UM_PER_PX, 192], [0, 0, 1]]),
                      np.zeros(5), np.eye(3), np.zeros(3), 1.)
    config = load_config(CONFIG)
    vision = replace(config.vision, pick_region_mm=None, ignore_regions_px=(),
                     big_fine_roi_mm=None,
                     big_review=replace(config.vision.big_review, enabled=False),
                     big_foreign_detector=replace(config.vision.big_foreign_detector, enabled=False),
                     hair_detector=replace(config.vision.hair_detector, min_length_mm=.5,
                                           min_area_mm2=.01, min_width_mm=.02))
    return image, [line, blob, tiny], cal, replace(config, vision=vision)


def detection(frame, cycle, *, stage="coarse", candidates=None, shadow=False, scan_path=None):
    image, original, cal, config = frame
    detector = SimpleNamespace(detect=lambda _: original if candidates is None else candidates)
    # 此组沿用 T160 的层下用例，原有细线按 T165 规则属于难挑。
    vision = replace(config.vision, exposure_gate=ExposureGateConfig(shadow_record=shadow, skip_hard=False))
    worker = VisionWorker(detector, cal, 1, 10, vision)
    payload = {"image": image, "pose": POSE, "work_action": stage, "cycle": cycle,
               "scan": POSE, "scan_path": scan_path, "capture_id": "cap-1"}
    try:
        first = worker.execute(payload)
        if shadow and not first.get("exposure_gate_shadow_events") and worker._shadow._pending is not None:
            worker._shadow._pending[0].result(timeout=15)
            second = worker.execute(dict(payload, capture_id="cap-2"))
            events = [(event, fields) for event, fields in second["exposure_gate_shadow_events"]
                      if fields["capture_id"] == payload["capture_id"]]
            return dict(first, exposure_gate_shadow_events=events)
        return first
    finally:
        worker.on_stop()


def new_cycle(frame, enabled=False):
    cycle = WorkCycle([POSE], lambda xyz, pose: pose, lambda xyz: (xyz, xyz), frame[3].vision,
                      exposure_gate=enabled, hair_mode="big")
    cycle.start()
    return cycle


def finish_coarse(frame, cycle, result, *, capture_id="cap-1"):
    image, _, cal, config = frame
    events = Events()
    published = []
    publisher = SimpleNamespace(publish=lambda _, image, **fields: published.append(image.tobytes()))
    ctx = SimpleNamespace(events=events, config=config, path=[POSE], calibration=cal, publisher=publisher)
    leaf = FinishCapture(ctx)
    leaf._blackboard = Board(work_cycle=cycle, detection=result, work_action="coarse", actual=POSE, image=image,
                             task_id=17, capture_id=capture_id, capture_shot=1, next_index=0)
    leaf.perform()
    capture_events = list(events.rows)
    reply = leaf._blackboard.read("reply_func")
    assert len(published) == int(reply == 9)
    leaf._blackboard.data.update(committed_func=reply, started=time.monotonic())
    commit = CommitReply(events, ctx)
    commit._blackboard = leaf._blackboard
    commit.perform()
    assert len(published) == 1
    return capture_events, published[0]


def test_default_gate_keeps_baseline_bytes_and_never_judges(frame, monkeypatch):
    run = Mock(side_effect=AssertionError("关闭时不应调用判别"))
    monkeypatch.setattr(exposure_gate, "judge", run)
    cycle = new_cycle(frame)
    result = detection(frame, cycle)
    observations = result["observations"]
    assert [o.status for o in observations] == ["eligible", "eligible", "rejected"]
    assert [o.reason for o in observations] == [None, None, "short"]
    rendered = hair_integration.render(frame[0], observations).tobytes()
    # 0290fd3 的 worker 和 render 对同一个固定图和候选生成的原始 BGR 字节。
    assert sha256(rendered).hexdigest() == "4b5ec7f3154323f8c9ceab600e785b64327f82dfd4bfdd26c7e7cc03bdefa354"
    result["elapsed_ms"] = 0
    rows, published = finish_coarse(frame, cycle, result)
    # 推送画面包含 T200 新增的当前大毛模式标识。
    assert sha256(published).hexdigest() == "4803f2b1647824bf331766ad3b212ce6c9f1de1f0faec4e28b6d0e0160e11cd6"
    for _, fields in rows:  # T193 新增候选来源字段
        for candidate in fields.get("candidates", []):
            candidate.pop("source", None)
    # T200 增加模式字段，T226 批量度量导致末位浮点舍入变化。
    event_bytes = json.dumps(rows, ensure_ascii=False).encode()
    assert sha256(event_bytes).hexdigest() == "86887f9d50b4386647839c1326a5320d42152b2ab59da5bb6b4bdc38f08ca3c5"
    assert not any(event.startswith("exposure_gate_") for event, _ in rows)
    assert "covered_count" not in dict(rows)["detection"]
    run.assert_not_called()


def test_enabled_gate_filters_with_unchanged_geometry_and_magenta_legend(frame, monkeypatch):
    closed = detection(frame, new_cycle(frame))
    cycle = new_cycle(frame, True)
    opened = detection(frame, cycle)
    observations = opened["observations"]
    assert [o.status for o in observations] == ["eligible", "covered", "rejected"]
    assert [o.reason for o in observations] == [None, "covered", "short"]
    for before, after in zip(closed["observations"], observations):
        assert (before.target, before.identity, before.area, before.length) == (
            after.target, after.identity, after.area, after.length,
        )
    entries = []
    legend = hair_integration._legend
    def capture(image, items, factor):
        entries.extend(items)
        legend(image, items, factor)
    monkeypatch.setattr(hair_integration, "_legend", capture)
    rendered = hair_integration.render(frame[0], observations)
    assert tuple(rendered[160, 140]) == MAGENTA
    assert entries[-1] == ("COVERED", MAGENTA)

    rows, _ = finish_coarse(frame, cycle, opened)
    names = [name for name, _ in rows]
    assert names.count("exposure_gate_frame") == 1
    event = dict(rows)["exposure_gate_frame"]
    assert event["capture_id"] == "cap-1"
    assert [x["covered"] for x in event["candidates"]] == [False, True]
    assert [x["identity"] for x in event["candidates"]] == [o.identity for o in observations[:2]]
    assert event["candidates"][0]["clear_run_mm"] > 1.77
    assert event["candidates"][1]["clear_run_mm"] <= 1.77
    assert dict(rows)["detection"]["covered_count"] == 1
    assert dict(rows)["detection"]["rejections"] == {"过短": 1}
    assert cycle.red_count == 0
    assert [o.candidate for o in cycle.targets] == frame[1][:1]

    closed_fine = detection(frame, new_cycle(frame), stage="fine")["fine_result"]
    assert closed_fine.candidate is frame[1][1]
    opened_fine = detection(frame, cycle, stage="fine")["fine_result"]
    exposed_only = detection(frame, new_cycle(frame), stage="fine", candidates=frame[1][:1])["fine_result"]
    assert opened_fine.candidate is frame[1][0]
    assert (opened_fine.pick_uv, opened_fine.target_xyz, opened_fine.identity) == (
        exposed_only.pick_uv, exposed_only.target_xyz, exposed_only.identity,
    )


def test_covered_fine_is_not_sent_and_not_counted_as_failure(frame):
    cycle = new_cycle(frame, True)
    coarse = detection(frame, cycle)["observations"]
    cycle.on_coarse(POSE, coarse)
    fine = detection(frame, cycle, stage="fine", candidates=frame[1][1:2])
    result = fine["fine_result"]
    assert result.status == "fine_covered" and result.pick_uv is None
    reply = cycle.on_fine(POSE, result)
    assert reply.func_code == 1 and cycle.attempt_count == 0
    assert cycle.attempts_ledger[-1]["outcome"] == "not_sent"
    assert not cycle.is_attempted(coarse[0].identity)
    stats = _work_stats([{"event": "work_cycle", **reply.event},
                         {"event": "detection", "covered_count": 1}])
    assert not stats["fine_failures"]
    assert stats["covered_count"] == 1


def test_shadow_keeps_status_and_push_bytes_and_only_adds_frame_event(frame, monkeypatch):
    run = Mock(wraps=judge)
    monkeypatch.setattr(exposure_gate, "judge", run)
    off, shadow = new_cycle(frame), new_cycle(frame)
    before = detection(frame, off)
    after = detection(frame, shadow, shadow=True)
    run.assert_not_called()
    assert [o.status for o in after["observations"]] == [o.status for o in before["observations"]]
    # Elapsed time is normally variable. Fix it when comparing detection event payloads.
    before["elapsed_ms"] = after["elapsed_ms"] = 0
    old_events, old_bytes = finish_coarse(frame, off, before, capture_id="cap-2")
    new_events, new_bytes = finish_coarse(frame, shadow, after, capture_id="cap-2")
    assert new_bytes == old_bytes
    assert [(name, row) for name, row in new_events if name != "exposure_gate_shadow"] == old_events
    events = [row for name, row in new_events if name == "exposure_gate_shadow"]
    assert len(events) == 1
    assert events[0]["capture_id"] == "cap-1"
    assert [item["would_cover"] for item in events[0]["candidates"]] == [False, True]
    assert all("covered" not in item for item in events[0]["candidates"])


def test_film_bypasses_gate_even_with_shadow(frame, monkeypatch):
    run = Mock(side_effect=AssertionError("菲林不应调用判别"))
    film = Mock(return_value={"observations": []})
    monkeypatch.setattr(exposure_gate, "judge", run)
    monkeypatch.setattr(VisionWorker, "_film_detect", film)
    cycle = SimpleNamespace(film_mode=True, exposure_gate=True)
    assert detection(frame, cycle, shadow=True) == {"observations": []}
    film.assert_called_once()
    run.assert_not_called()


@pytest.mark.parametrize("enabled", [True, False], ids=["active", "shadow"])
def test_gate_only_judges_eligible_candidates_in_current_view(frame, monkeypatch, enabled):
    monkeypatch.setattr(exposure_gate, "judge", Mock(wraps=judge))
    neighbor = (-56 * UM_PER_PX / 1000, 0., 0.)
    result = detection(frame, new_cycle(frame, enabled), shadow=not enabled, scan_path=[POSE, neighbor])
    observations = result["observations"]
    assert [obs.status for obs in observations] == ["eligible", "other_view", "rejected"]
    if enabled:
        event, decisions = result["exposure_gate_event"]
        assert event == "exposure_gate_frame"
        exposure_gate.judge.assert_called_once()
        assert exposure_gate.judge.call_args.args[1] is frame[1][0]
    else:
        (event, fields), = result["exposure_gate_shadow_events"]
        assert event == "exposure_gate_shadow"
        decisions = fields["candidates"]
        exposure_gate.judge.assert_not_called()
    assert [item["identity"] for item in decisions] == [observations[0].identity]


def test_exposure_mode_uses_its_own_state_and_only_the_shared_tray_marker(tmp_path):
    assert exposure_gate_mode.read_mode(tmp_path) is False
    exposure_gate_mode.write_mode(tmp_path, True)
    assert exposure_gate_mode.start_tray(tmp_path) is True
    assert sorted(p.name for p in (tmp_path / "state").iterdir()) == ["exposure_gate.json", "exposure_gate.lock"]
    exposure_gate_mode.write_mode(tmp_path, False)
    assert exposure_gate_mode.read_mode(tmp_path) is False


@pytest.mark.parametrize("invalid, field", [
    ({"core_ratio": 0}, "core_ratio"),
    ({"core_ratio": 1}, "core_ratio"),
    ({"core_ratio": float("nan")}, "core_ratio"),
    ({"min_clear_run_mm": -1}, "min_clear_run_mm"),
    ({"bg_inner_mm": -1}, "bg_inner_mm"),
    ({"bg_outer_mm": .104}, "bg_inner_mm"),
    ({"shadow_record": 1}, "shadow_record"),
    ({"typo": 1}, "typo"),
    (None, "exposure_gate"),
])
def test_config_validation(tmp_path, invalid, field):
    data = yaml.safe_load(CONFIG.read_text())
    data["vision"]["exposure_gate"] = invalid
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError) as error:
        load_config(path, require_tools=False)
    assert "exposure_gate" in error.value.where
    assert field in f"{error.value.where} {error.value}"


def test_status_records_tray_mode_and_count(tmp_path):
    status = MainStatus(tmp_path)
    status.observe({"event": "tray_start", "exposure_gate": True})
    status.observe({"event": "exposure_gate_tray", "enabled": True})
    status.observe({"event": "detection", "covered_count": 3})
    status.flush()
    assert status.data["exposure_gate"] is True
    assert picking_text(status.data["picking"]).endswith(" · 层下 3")
    status.observe({"event": "tray_start", "exposure_gate": False})
    status.observe({"event": "exposure_gate_tray", "enabled": False})
    status.flush()
    assert status.data["exposure_gate"] is False
    assert "层下" not in picking_text(status.data["picking"])
