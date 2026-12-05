"""T171 自动基准与换针对刀的间隙保护回归测试。"""

from types import SimpleNamespace

import numpy as np
import pytest
from autoweaver.motion_policy.nodes.node import Status

from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoBaselineFailed, AutoSearch, Sample, VIEWS
from nest_clear.baseline.ref_cone_guard import ConeClearance, ConeGap
from nest_clear.flow.calibration import ConfirmCalibration, _evaluate_tooltip_collision, _plan_tooltip_clearance_lift
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.ref_cone import RefConeResult
from nest_clear.tooltip.ref_cone_gap import SCALE_MODE

from test_t171_recapture import _DummyEvents, _FakeBB


def _make_sample(xyz, gap_mm, *, tip_v=300.0):
    cone = RefConeResult(ok=True, point_uv=(320.0, tip_v + gap_mm / 0.0135), gap_resolvable=True)
    clearance = ConeClearance(
        front=ConeGap(gap_mm, '', SCALE_MODE, gap_mm, cone, (320.0, tip_v)),
        side=ConeGap(gap_mm, '', SCALE_MODE, gap_mm, cone, (320.0, tip_v)),
        avg_mm_per_px=0.0135,
    )
    views = {
        name: {'uv': [320.0, tip_v], 'size': [640, 480], 'focus': 100.0, 'edge': 1.8, 'identified_frames': 5, 'measured_frames': 5, 'reasons': []}
        for name in VIEWS
    }
    return Sample(tuple(xyz), views, clearance=clearance)


@pytest.mark.parametrize('center', [False, True])
def test_auto_search_safe_current_unsafe_pure_down_keeps_original_guard(center):
    cfg = AutoBaselineConfig(ref_cone_guard='required', min_clearance_mm=1.0)
    start = (0.0, 0.0, -10.0)
    search = AutoSearch(cfg)
    search.set_initial(start)
    search.current = _make_sample(start, gap_mm=1.5)
    floor = start[2] + cfg.min_clearance_mm - search.cone_gap()
    assert floor < start[2]
    requested = (0.0, 0.0, -11.0)
    move = search.move(requested, center=center)
    if center:
        target = next(move)
        assert target[:2] == start[:2]
        assert target[2] == pytest.approx(floor)
        assert requested[2] < target[2] < start[2]
        assert search.z_constraints[-1]['reason'] == '标准尖间隙下限'
    else:
        with pytest.raises(AutoBaselineFailed, match='标准尖间隙不足：预测保守间隙'):
            next(move)
        assert search.moves == 0
        assert not search.z_constraints


@pytest.mark.parametrize(('gap', 'target_z'), [(0.6, -10.0), (1.5, -11.0), (2.5, -12.0)])
def test_auto_search_low_clearance_lifts_z_then_continues(gap, target_z):
    cfg = AutoBaselineConfig(ref_cone_guard='required', min_clearance_mm=1.0, z_limit_mm=5.0)
    search = AutoSearch(
        cfg,
        travel=((-10.0, 10.0), (-10.0, 10.0), (-40.0, 0.0)),
        mm_per_px={'front': 0.0135, 'side': 0.0135},
        align_clearance_mm=2.0,
    )
    start = (0.0, 0.0, -10.0)
    search.set_initial(start)
    search.current = _make_sample(start, gap_mm=gap, tip_v=300.0)

    gen = search.move((0.5, 0.0, target_z), center=True)
    lift_target = next(gen)
    # 应保持 XY 不变，只抬 Z 使预测间隙 >= align_clearance_mm (2.0)
    assert lift_target[:2] == pytest.approx(start[:2])
    assert lift_target[2] > start[2]

    # 抬 Z 到位并重新识别后间隙恢复到 2.4 mm -> 继续原 XY 移动（在抬高后的 Z 上）
    lifted_sample = _make_sample(lift_target, gap_mm=2.4, tip_v=180.0)
    search.current = lifted_sample
    next_target = gen.send(lifted_sample)
    assert next_target[:2] == pytest.approx((0.5, 0.0))
    assert next_target[2] == pytest.approx(lift_target[2])


def test_auto_search_equal_clearance_threshold_and_target_recovers_after_one_lift():
    threshold = 2.0
    cfg = AutoBaselineConfig(ref_cone_guard='required', min_clearance_mm=threshold)
    search = AutoSearch(cfg, align_clearance_mm=threshold)
    start = (0.0, 0.0, -10.0)
    search.set_initial(start)
    raw_gap = (threshold - 1e-5 + cfg.safety_margin_fallback_mm) / (1 - cfg.scale_mode_relative_tol)
    search.current = _make_sample(start, gap_mm=raw_gap)
    assert search.cone_gap() == pytest.approx(threshold - 1e-5)

    move = search.move(start, center=True)
    lift_target = next(move)
    assert lift_target[:2] == start[:2]
    assert lift_target[2] >= start[2] + 0.2

    lifted = _make_sample(lift_target, gap_mm=raw_gap + lift_target[2] - start[2])
    search.current = lifted
    with pytest.raises(StopIteration) as finished:
        move.send(lifted)
    assert finished.value.value.xyz == lift_target
    assert search.cone_gap() >= threshold
    assert search.moves == 1


def test_auto_search_low_clearance_cannot_lift_fails_with_reason():
    cfg = AutoBaselineConfig(ref_cone_guard='required', min_clearance_mm=1.0, z_limit_mm=5.0)
    # Z 已经贴近上行程 0.0，无法抬到 align_clearance_mm=2.0
    search = AutoSearch(
        cfg,
        travel=((-10.0, 10.0), (-10.0, 10.0), (-40.0, 0.0)),
        mm_per_px={'front': 0.0135, 'side': 0.0135},
        align_clearance_mm=2.0,
    )
    start = (0.0, 0.0, -0.3)
    search.set_initial(start)
    search.current = _make_sample(start, gap_mm=0.6, tip_v=300.0)

    gen = search.move((0.5, 0.0, -0.3))
    with pytest.raises(AutoBaselineFailed, match='已抬升 Z 0 次'):
        next(gen)


def test_auto_search_two_consecutive_lifts_still_insufficient_fails():
    cfg = AutoBaselineConfig(ref_cone_guard='required', min_clearance_mm=1.0, z_limit_mm=10.0)
    search = AutoSearch(
        cfg,
        travel=((-10.0, 10.0), (-10.0, 10.0), (-40.0, 0.0)),
        mm_per_px={'front': 0.0135, 'side': 0.0135},
        align_clearance_mm=2.0,
    )
    start = (0.0, 0.0, -20.0)
    search.set_initial(start)
    search.current = _make_sample(start, gap_mm=0.6, tip_v=350.0)

    gen = search.move((0.5, 0.0, -20.0))
    lift1 = next(gen)
    assert lift1[:2] == pytest.approx(start[:2])
    s1 = _make_sample(lift1, gap_mm=0.7, tip_v=260.0)
    search.current = s1
    lift2 = gen.send(s1)
    assert lift2[:2] == pytest.approx(start[:2])
    s2 = _make_sample(lift2, gap_mm=0.8, tip_v=180.0)
    search.current = s2
    with pytest.raises(AutoBaselineFailed, match='连续抬升 Z 2 次'):
        gen.send(s2)


def _make_calibration_ctx_bb(actual_xyz, tip_uv, ref_uv, *, z_max=0.0, side_v_per_x=0.0):
    j_front = np.array([[75.0, 0.0, 0.0], [0.0, 0.0, -75.0]], dtype=float)
    j_side = np.array([[0.0, 75.0, 0.0], [side_v_per_x, 0.0, -75.0]], dtype=float)
    baseline = ToolTipBaseline(
        'tool1',
        (-10.0, 20.0, -20.0),
        (ViewCalib('front', (320.0, 240.0), j_front), ViewCalib('side', (320.0, 240.0), j_side)),
        (0.0, 0.0, -10.0),
    )
    events = _DummyEvents()
    events.clock = lambda: SimpleNamespace(isoformat=lambda: '2026-12-04T00:00:00')
    events.run_directory = None
    cfg = SimpleNamespace(
        tool_calibration=SimpleNamespace(
            enabled=True,
            tip_tolerance_mm=0.05,
            max_step_mm=0.5,
            max_moves=20,
            probe_step_mm=0.2,
            change_z_min_mm=-42.0,
            station_z_max_mm=z_max,
            max_residual_mm=0.1,
            max_condition=300.0,
            z_disagreement_mm=0.2,
        ),
        tool_offset={'align': {'min_gap_mm': 1.0, 'align_clearance_mm': 2.0}},
    )
    ctx = SimpleNamespace(config=cfg, events=events)
    session = {
        'tool': 1,
        'probing': False,
        'probe_samples': [],
        'rounds': [],
        'images': [{'iteration': 1, 'raw': {}, 'overlay': {}}],
        'task_ids': [1],
        'iterations': 0,
        'moves': 0,
        'station_origin': tuple(actual_xyz),
    }
    bb = _FakeBB({
        'task_id': 1,
        'plc_tool_id': 2,
        'actual': tuple(actual_xyz),
        'tooltip_session': session,
        'tooltip_baseline': baseline,
        'tooltip_points': {'front': tuple(tip_uv), 'side': tuple(tip_uv)},
        'tooltip_ref_points': {'front': tuple(ref_uv), 'side': tuple(ref_uv)},
        'tooltip_focus': {
            'front': {'focused': True, 'coarse': False, 'edge_width_px': 1.5, 'width_px': 10.0},
            'side': {'focused': True, 'coarse': False, 'edge_width_px': 1.5, 'width_px': 10.0},
        },
        'tooltip_target_live': {'front': (320.0, 240.0), 'side': (320.0, 240.0)},
    })
    return ctx, bb, events


@pytest.fixture(autouse=True)
def fake_calibration(monkeypatch):
    from nest_clear.flow import calibration as cal_mod
    monkeypatch.setattr(cal_mod, 'view_settings', lambda: {'main_um_per_px': 13.63, 'aux_um_per_px': 11.72, 'edge_margin_px': 40.0})
    monkeypatch.setattr('nest_clear.flow.tool_offset.reader', lambda _ctx: SimpleNamespace(poll=lambda *_a, **_kw: None, last_seq=0))


def test_tooltip_change_safe_current_unsafe_pure_down_fails():
    actual = (-10.0, 20.0, -20.0)
    ctx, bb, events = _make_calibration_ctx_bb(actual, (320.0, 210.0), (320.0, 308.0))
    gap, threshold, _, _, current, *_ = _evaluate_tooltip_collision(
        ctx, bb, bb.read('tooltip_points'), (0.0, 0.0, -0.4),
    )
    assert gap < threshold <= current.conservative_gap_mm
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.FAILURE
    assert '标准尖间隙不足（保守竖直间隙' in bb.read('error')
    assert bb.read('reply_coordinates') is None
    assert not any(name == 'tooltip_clearance_lift' for name, _ in events.records)


@pytest.mark.parametrize(('ref_v', 'down'), [(308.0, -0.4), (420.0, -2.0)])
def test_tooltip_change_xy_and_down_prediction_triggers_lift(ref_v, down):
    actual = (-10.0, 20.0, -20.0)
    ctx, bb, _ = _make_calibration_ctx_bb(actual, (320.0, 210.0), (320.0, ref_v))
    points = bb.read('tooltip_points')
    delta = np.array([0.4, 0.0, down])
    gap, threshold, _, _, current, *_ = _evaluate_tooltip_collision(ctx, bb, points, delta)
    assert gap < threshold <= current.conservative_gap_mm
    target, lifted_gap, before = _plan_tooltip_clearance_lift(
        ctx, bb, bb.read('tooltip_session'), actual, points, delta, ctx.config.tool_calibration, '换针对刀',
    )
    assert target[:2] == pytest.approx(actual[:2])
    assert target[2] > actual[2]
    assert lifted_gap > current.conservative_gap_mm
    assert before == pytest.approx(gap)


def test_tooltip_change_safe_current_unsafe_xy_lifts_z_first():
    actual = (-10.0, 20.0, -20.0)
    ctx, bb, events = _make_calibration_ctx_bb(
        actual, (290.0, 240.0), (290.0, 339.0), side_v_per_x=60.0,
    )
    bb.read('tooltip_points')['side'] = (320.0, 216.0)
    bb.read('tooltip_ref_points')['side'] = (320.0, 315.0)
    gap, threshold, _, _, current, *_ = _evaluate_tooltip_collision(
        ctx, bb, bb.read('tooltip_points'), (0.4, 0.0, 0.0),
    )
    assert gap < threshold <= current.conservative_gap_mm
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS
    target = bb.read('reply_coordinates')['calibration1_xyz']
    assert target[:2] == pytest.approx(actual[:2])
    assert target[2] > actual[2]
    assert any(name == 'tooltip_clearance_lift' for name, _ in events.records)


def test_tooltip_change_low_clearance_lifts_z_keeping_xy():
    # ref_uv=(320, 420), tip_uv=(340, 380) -> gap ≈ (420-380)/75 = 0.533 mm < 1.0 mm
    ctx, bb, events = _make_calibration_ctx_bb((-10.0, 20.0, -20.0), (340.0, 380.0), (320.0, 420.0))
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS
    assert bb.read('reply_func') == 100
    target = bb.read('reply_coordinates')['calibration1_xyz']
    assert target[:2] == pytest.approx((-10.0, 20.0))
    assert target[2] > -20.0 + 1.0
    assert bb.read('tooltip_session')['clearance_lifts'] == 1
    assert any(name == 'tooltip_clearance_lift' for name, _ in events.records)

    # 到位后用新图重算，间隙恢复就继续 XY 对准并清零连续抬升次数。
    bb.write('actual', target)
    bb.write('task_id', 2)
    tip_uv = (340.0, 380.0 - 75.0 * (target[2] + 20.0))
    bb.write('tooltip_points', {'front': tip_uv, 'side': tip_uv})
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS
    assert bb.read('reply_coordinates')['calibration1_xyz'][:2] != pytest.approx(target[:2])
    assert bb.read('tooltip_session')['clearance_lifts'] == 0


def test_tooltip_change_cannot_lift_z_fails_with_reason():
    # 场景 1：Z 已贴近 station_z_max_mm=0.0 抬不上去（tip_v 与 target_v 一致仅 XY 偏差，但间隙 0.533 < 1.0）
    ctx, bb, _ = _make_calibration_ctx_bb((-10.0, 20.0, -0.3), (340.0, 240.0), (320.0, 280.0), z_max=0.0)
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.FAILURE
    assert '已抬升 Z 0 次' in bb.read('error')


def test_tooltip_change_two_consecutive_lifts_still_insufficient_fails():
    actual = (-10.0, 20.0, -20.0)
    ctx, bb, _ = _make_calibration_ctx_bb(actual, (340.0, 380.0), (320.0, 420.0))
    for count in (1, 2):
        node = ConfirmCalibration(ctx)
        node._blackboard = bb
        assert node.on_start() == Status.SUCCESS
        target = bb.read('reply_coordinates')['calibration1_xyz']
        assert target[:2] == pytest.approx(actual[:2])
        assert target[2] > actual[2]
        assert bb.read('tooltip_session')['clearance_lifts'] == count
        actual = target
        bb.write('actual', actual)
        # 新采样仍显示间隙不足，递增任务编号模拟 PLC 的下一轮请求。
        bb.write('tooltip_guard_jacobian_cache', None)
        bb.write('task_id', count + 1)
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.FAILURE
    assert '已抬升 Z 2 次' in bb.read('error')
