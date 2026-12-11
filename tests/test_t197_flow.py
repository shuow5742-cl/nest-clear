from pathlib import Path
from types import SimpleNamespace

import pytest

from nest_clear.config import VisionConfig, load_config
from nest_clear.flow.work_cycle import State, WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision.fine import FineResult

POSE = (10., 20., 30.)
VIEWS = (POSE, (100., 20., 30.), (200., 20., 30.))
CONFIG = Path(__file__).resolve().parents[1] / "config/nest_clear.yaml"


def observation(x, source="hair"):
    xyz = (x, 0., 0.)
    return SimpleNamespace(target=SimpleNamespace(xyz=xyz), identity=xyz,
                           candidate=SimpleNamespace(source=source),
                           area=1., status="eligible", reason=None)


def start_cycle(*, views=(POSE,), film_mode=False, **options):
    params = VisionConfig("mock", "", (), 0.1, 10, **options)
    cycle = WorkCycle(list(views), lambda xyz, pose: (xyz[0], *pose[1:]),
                      lambda xyz: (xyz, xyz), params, film_mode=film_mode)
    assert cycle.start().scan_xyz == views[0]
    return cycle


@pytest.mark.parametrize("film_mode", [False, True])
def test_fine_rejection_moves_to_next_target(film_mode):
    cycle = start_cycle(film_mode=film_mode)
    first, second = observation(1.), observation(3.)
    first_reply = cycle.on_coarse(POSE, [first, second], "coarse")
    first_attempt = cycle.begin_fine("fine-1", 21, 20, 1)

    reply = cycle.on_fine(first_reply.scan_xyz, FineResult("fine_rejected", reason="精拍未通过"))

    assert (reply.func_code, reply.scan_xyz) == (1, (3., 20., 30.))
    assert reply.event == dict(type="fine", view_index=0, reason="fine_rejected",
                               coarse_xyz=first.target.xyz, fine_xyz=None, pose=first_reply.scan_xyz,
                               offset_mm=None, attempts=1, next="next_target")
    assert cycle.state == State.WAIT_FINE and cycle.expect(20) == "fine"
    assert cycle.current_target() is second and cycle.coarse_shots == 1
    assert first_attempt["outcome"] == "not_sent" and first_attempt["sent"] is False
    assert cycle.active_attempt is first_attempt

    second_attempt = cycle.begin_fine("fine-2", 22, 20, 2)
    assert cycle.active_attempt is second_attempt
    assert second_attempt["target_id"] == second.target_id
    assert second_attempt["capture_id"] == "fine-2"
    assert second_attempt["coarse_capture_id"] == "coarse"
    assert cycle.on_fine(reply.scan_xyz, FineResult("ok", target_xyz=second.target.xyz)).func_code == 3
    cycle.mark_reply(22, 2, {})
    assert second_attempt["sent"] and not first_attempt["sent"]
    assert cycle.attempts_ledger == [first_attempt, second_attempt]


def test_last_rejected_target_returns_to_coarse():
    cycle = start_cycle()
    fine = cycle.on_coarse(POSE, [observation(1.)])
    reply = cycle.on_fine(fine.scan_xyz, FineResult("fine_rejected"))

    assert (reply.func_code, reply.scan_xyz) == (1, POSE)
    assert reply.event["next"] == "list_exhausted"
    assert cycle.state == State.WAIT_COARSE and not cycle.final_check


def test_rejection_at_cap_returns_to_coarse_for_final_check():
    cycle = start_cycle(cap_ratio=0.5)
    fine = cycle.on_coarse(POSE, [observation(1.), observation(3.)])
    reply = cycle.on_fine(fine.scan_xyz, FineResult("fine_rejected"))

    assert (reply.func_code, reply.scan_xyz) == (1, POSE)
    assert reply.event["next"] == "cap"
    assert cycle.state == State.WAIT_COARSE and cycle.final_check
    final = cycle.on_coarse(POSE, [observation(3.)])
    assert (final.func_code, final.event["reason"], cycle.state) == (9, "cap", State.DONE)


def test_rejection_skips_next_already_attempted_foreign_target():
    cycle = start_cycle()
    first, duplicate, last = observation(1.), observation(1., "foreign"), observation(3.)
    fine = cycle.on_coarse(POSE, [first, duplicate, last])
    reply = cycle.on_fine(fine.scan_xyz, FineResult("fine_rejected"))

    assert (reply.func_code, reply.scan_xyz) == (1, (3., 20., 30.))
    assert cycle.current_target() is last
    assert reply.event["next"] == "next_target"
    assert cycle.on_fine(reply.scan_xyz, FineResult("fine_empty")).event["next"] == "list_exhausted"
    assert [attempt["target_id"] for attempt in cycle.attempts_ledger] == [first.target_id, last.target_id]


@pytest.mark.parametrize("enabled", [False, True])
def test_tool_check_after_majority_failure(enabled):
    cycle = start_cycle(views=VIEWS, cap_ratio=1., tool_check_enabled=enabled)

    for index, pose in enumerate(VIEWS):
        def targets():
            return [observation(pose[0] + offset) for offset in (1., 3., 5.)]

        assert cycle.view_index == index
        reply = cycle.on_coarse(pose, targets())
        for _ in range(3):
            target = cycle.current_target().target.xyz
            assert cycle.on_fine(reply.scan_xyz, FineResult("ok", target_xyz=target)).func_code == 3
            cycle.mark_reply(1, 1, {})
            cycle.mark_done(1, 1)
            assert cycle.on_picked().func_code == 60
            reply = cycle.on_next()
        assert reply.event["reason"] == "cap"

        reply = cycle.on_coarse(pose, targets())
        assert reply.event["tool_check_total"] == 3
        assert reply.event["tool_check_threshold"] == 1.5
        assert reply.event["tool_check_disabled"] is (not enabled)
        assert reply.event["tool_change"] is enabled
        assert all(attempt["outcome"] == "failed" for attempt in cycle.attempts_ledger)
        if enabled:
            assert (reply.func_code, cycle.state, cycle.view_index) == (10, State.TOOL_CHANGE, 0)
            return
        if index + 1 < len(VIEWS):
            assert (reply.func_code, reply.scan_xyz, cycle.state) == (1, VIEWS[index + 1], State.WAIT_COARSE)
        else:
            assert (reply.func_code, cycle.state) == (9, State.DONE)


@pytest.mark.parametrize("value, expected", [(None, True), ("true", True), ("false", False),
                                            ('"false"', None), ("0", None), ("null", None)])
def test_tool_check_yaml_requires_boolean(tmp_path, value, expected):
    source = CONFIG.read_text(encoding="utf-8")
    line = next(line for line in source.splitlines() if line.strip().startswith("tool_check_enabled:"))
    path = tmp_path / "nest_clear.yaml"
    path.write_text(source.replace(line, "" if value is None else f"  tool_check_enabled: {value}"),
                    encoding="utf-8")
    if expected is None:
        with pytest.raises(GuardError, match=r"vision\.tool_check_enabled"):
            load_config(path)
    else:
        assert load_config(path).vision.tool_check_enabled is expected
