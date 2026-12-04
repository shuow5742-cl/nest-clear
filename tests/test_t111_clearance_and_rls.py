"""T111: 保守间隙判定 + 仅拦明显识别错误 + 雅可比在线 RLS 更新（三流程统一 + 现场回放）。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from calibration_fixtures import LEGACY_STATION_MM_PER_PX
from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoBaselineFailed, AutoSearch, Sample, VIEWS
from nest_clear.baseline.ref_cone_guard import ConeClearance, ConeGap
from nest_clear.flow.calibration import _check_tooltip_collision
from nest_clear.guard import GuardError
from nest_clear.tooloffset.alignment import AlignConfig, ToolAlignmentSession, evaluate_collision_gap
from nest_clear.tooltip import fit_view_jacobian
from nest_clear.tooltip.ref_cone import RefConeResult
from nest_clear.tooltip.ref_cone_gap import (
    JACOBIAN_MODE,
    SCALE_MODE,
    ClearanceRecognitionError,
    OnlineJacobianEstimator,
)

AUTOBASE6_DIR = Path('/home/shuow/nest-clear-field/20261130_autobase6')
AUTOBASE4_DIR = Path('/home/shuow/nest-clear-field/20261130_autobase4/034800_437571/baseline/034904_214992_tool1_task1')
TRAVEL = ((-200.0, 200.0), (-200.0, 300.0), (-80.0, 20.0))


def _load_clearance_events(session_dir: Path) -> list[dict]:
    events_path = session_dir / 'events.jsonl'
    if not events_path.is_file():
        pytest.skip(f'现场回放数据不存在：{events_path}')
    rows = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return [row for row in rows if row.get('event') == 'ref_cone_clearance']


def _sample_from_event(event: dict, mm_per_px: dict[str, float], jacobians: dict[str, np.ndarray], *, tip_shift=None) -> Sample:
    tip_shift = tip_shift or {}
    gaps = {}
    views = {}
    for name in VIEWS:
        g = event['gap'][name]
        cone_raw = g['cone']
        cone = RefConeResult(
            ok=bool(cone_raw['ok']),
            diagnostic=cone_raw.get('diagnostic', ''),
            point_uv=tuple(float(v) for v in cone_raw['point_uv']),
            axis_direction=tuple(float(v) for v in cone_raw['axis_direction']),
            gap_resolvable=bool(cone_raw['gap_resolvable']),
        )
        du, dv = tip_shift.get(name, (0.0, 0.0))
        tip_uv = (float(g['tip_uv'][0]) + du, float(g['tip_uv'][1]) + dv)
        gaps[name] = ConeGap(None, cone=cone, tip_uv=tip_uv)
        views[name] = {'uv': tip_uv, 'size': (1280, 1024), 'focus': 100.0, 'edge': 2.0}
    clearance = ConeClearance(**gaps).reproject(mm_per_px, jacobians)
    return Sample(tuple(float(v) for v in event['actual']), views, clearance)


def _replay_field_session(session_dir: Path) -> list[dict]:
    events = _load_clearance_events(session_dir)
    assert len(events) >= 7
    search = AutoSearch(AutoBaselineConfig(), TRAVEL, LEGACY_STATION_MM_PER_PX)
    probe_samples: list[Sample] = []
    history = []

    for idx, ev in enumerate(events):
        sample = _sample_from_event(ev, LEGACY_STATION_MM_PER_PX, search.guard_jacobians)
        # 在做间隙计算之前先执行在线雅可比更新
        sample = search.update_guard_jacobians(sample)
        search.current = sample
        if idx < 4:
            probe_samples.append(sample)
        if idx == 3:
            # 模拟第 4 步（初始 Z/X/Y 探测齐备）建立初始先验并转入雅可比模式
            first = probe_samples[0]
            matrices = {
                name: fit_view_jacobian([
                    (np.subtract(s.xyz, first.xyz), np.subtract(s.views[name]['uv'], first.views[name]['uv']))
                    for s in probe_samples[1:]
                ]).jacobian
                for name in VIEWS
            }
            search.set_guard_jacobians(matrices, samples=probe_samples)

        cons_gap = search.cone_gap()
        search.constrain_z(search.current.xyz)
        ev_detail = search.guard_evaluation
        assert ev_detail is not None
        assert not ev_detail.gross_error
        assert cons_gap >= search.cfg.min_clearance_mm
        history.append({
            'step': idx + 1,
            'mode': ev_detail.mode,
            'conservative_gap_mm': cons_gap,
            'uncertainty_margin_mm': ev_detail.uncertainty_margin_mm,
            'joint_residual_rms_px': ev_detail.joint_residual_rms_px,
            'gap_difference_mm': ev_detail.gap_difference_mm,
        })
    return history


def test_field_replay_autobase6_all_steps_pass_without_false_block():
    """20261130_autobase6 全部 8 步回放不再误拦，且在线 RLS 将第 8 步残差从 3.96px 降至 <3px。"""
    history = _replay_field_session(AUTOBASE6_DIR)
    assert len(history) == 8
    assert history[0]['mode'] == SCALE_MODE
    assert all(row['mode'] == JACOBIAN_MODE for row in history[3:])
    assert all(row['conservative_gap_mm'] > 3.2 for row in history)
    # 现场第 8 步原本因 3.963px > 3px 被误拦；新方案在线更新后残差下降且保守间隙充足
    assert history[-1]['joint_residual_rms_px'] < 3.0
    assert history[-1]['uncertainty_margin_mm'] < 0.12


def test_field_replay_autobase4_all_steps_pass_without_false_block():
    """20261130_autobase4 全部 7 步回放不再误拦。"""
    history = _replay_field_session(AUTOBASE4_DIR)
    assert len(history) == 7
    assert history[0]['mode'] == SCALE_MODE
    assert all(row['mode'] == JACOBIAN_MODE for row in history[3:])
    assert all(row['conservative_gap_mm'] > 3.2 for row in history)
    assert history[-1]['joint_residual_rms_px'] < 3.5


def test_synthetic_auto_baseline_40px_jump_and_low_clearance_both_modes():
    """合成测试：40px 跳变触发疑似识别错误；真实间隙逼近 0.5mm 触发间隙不足（雅可比+比例尺双模式）。"""
    mm_per_px = {'front': 0.0135, 'side': 0.0135}
    j_front = np.array([[-74.0, 2.0, 1.5], [1.0, 4.0, -75.0]])
    j_side = np.array([[1.0, -74.0, 1.0], [-1.0, 1.0, -75.0]])
    jacobians = {'front': j_front, 'side': j_side}
    cone_uv = {'front': (960.0, 810.0), 'side': (810.0, 830.0)}

    def make_sample(xyz, gap_z_mm, *, jac_map, tip_shift=None):
        tip_shift = tip_shift or {}
        gaps, views = {}, {}
        for name in VIEWS:
            cone = RefConeResult(ok=True, point_uv=cone_uv[name], axis_direction=(0.0, -1.0), gap_resolvable=True)
            if jac_map:
                base_uv = np.asarray(cone_uv[name]) + jac_map[name] @ np.array([xyz[0], xyz[1], gap_z_mm])
            else:
                base_uv = np.array([cone_uv[name][0], cone_uv[name][1] - gap_z_mm / mm_per_px[name]])
            du, dv = tip_shift.get(name, (0.0, 0.0))
            tip_uv = (float(base_uv[0] + du), float(base_uv[1] + dv))
            gaps[name] = ConeGap(None, cone=cone, tip_uv=tip_uv)
            views[name] = {'uv': tip_uv, 'size': (1280, 1024), 'focus': 100.0, 'edge': 2.0}
        clearance = ConeClearance(**gaps).reproject(mm_per_px, jac_map)
        return Sample(tuple(xyz), views, clearance)

    # 1) 雅可比模式：针尖识别跳 40px -> 疑似识别错误拦截，且在线 RLS 门控不被污染
    search_j = AutoSearch(AutoBaselineConfig(), TRAVEL, mm_per_px)
    s0 = make_sample((0.0, 0.0, -30.0), 3.0, jac_map=jacobians)
    search_j.set_guard_jacobians(jacobians, samples=[s0])
    j_before = search_j.guard_jacobians['front'].copy()

    s_jump = make_sample((0.0, 0.2, -30.0), 3.0, jac_map=jacobians, tip_shift={'front': (0.0, 40.0)})
    s_jump = search_j.update_guard_jacobians(s_jump)
    assert np.allclose(search_j.guard_jacobians['front'], j_before)  # 40px 离群点未污染雅可比
    search_j.current = s_jump
    with pytest.raises(AutoBaselineFailed, match='疑似识别错误'):
        search_j.cone_gap()
    assert search_j.guard_error_kind == '疑似识别错误'

    # 2) 雅可比模式：真实间隙逼近 0.5mm（如 0.52mm，扣除 0.05mm 余量后 0.47mm < 0.5mm）-> 间隙不足拦截
    s_low = make_sample((0.0, 0.0, -30.0), 0.52, jac_map=jacobians)
    search_j.current = s_low
    with pytest.raises(AutoBaselineFailed, match='标准尖间隙不足'):
        search_j.constrain_z((0.0, 0.0, -30.0))
    assert search_j.guard_error_kind == '间隙不足'

    # 3) 比例尺模式：针尖跳 40px -> 疑似识别错误拦截
    search_s = AutoSearch(AutoBaselineConfig(), TRAVEL, mm_per_px)
    search_s.current = make_sample((0.0, 0.0, -30.0), 3.0, jac_map={}, tip_shift={'front': (0.0, 40.0)})
    with pytest.raises(AutoBaselineFailed, match='疑似识别错误'):
        search_s.cone_gap()
    assert search_s.guard_error_kind == '疑似识别错误'

    # 4) 比例尺模式：真实间隙逼近 0.5mm（0.65mm 扣除 0.15 + 3%*0.65 = 0.1695 后 0.48mm < 0.5mm）-> 间隙不足拦截
    search_s.current = make_sample((0.0, 0.0, -30.0), 0.65, jac_map={})
    with pytest.raises(AutoBaselineFailed, match='标准尖间隙不足'):
        search_s.constrain_z((0.0, 0.0, -30.0))
    assert search_s.guard_error_kind == '间隙不足'


def test_auto_baseline_xy_probe_step_0_5mm_and_rls_online_update():
    """验证自动对刀基准 X/Y 探测步长为 0.5mm（Z 不变 0.2mm），并在线更新雅可比。"""
    cfg = AutoBaselineConfig.parse({})
    assert cfg.xy_probe_mm == 0.5
    assert cfg.z_probe_mm == 0.2
    assert cfg.gross_residual_px == 15.0
    assert cfg.gross_gap_diff_mm == 0.5
    assert cfg.gross_gap_diff_ratio == 0.15

    # 用真实斜率与带偏差先验测试 OnlineJacobianEstimator 在多样本下收敛
    j_true_f = np.array([[-75.0, 2.0, 1.0], [1.0, 8.0, -80.0]])
    j_true_s = np.array([[1.0, -75.0, 1.0], [-1.0, 1.0, -74.0]])
    j_prior_f = j_true_f.copy()
    j_prior_f[1, 1] = 0.5  # 初始小步探测对不可观测轴 Y 的串扰估不准
    est = OnlineJacobianEstimator(prior_weight=0.01, innovation_gate_px=15.0)
    est.set_prior({'front': j_prior_f, 'side': j_true_s})

    origin_uv = {'front': np.array([960.0, 540.0]), 'side': np.array([810.0, 575.0])}
    for xyz in [(0.0, 0.0, 0.0), (0.0, 0.0, 0.2), (0.5, 0.0, 0.2), (0.0, -1.5, 0.0), (0.0, -1.0, 0.0), (0.0, -0.5, 0.0)]:
        p = np.array(xyz)
        uvs = {'front': origin_uv['front'] + j_true_f @ p, 'side': origin_uv['side'] + j_true_s @ p}
        est.update(p, uvs)
    assert abs(est.jacobians['front'][1, 1] - 8.0) < 0.2


def test_tool_offset_alignment_conservative_clearance_and_rls():
    """工具偏移标定：模型残差 ~4px 放行、40px 跳变拦截、低间隙抬 Z、在线 RLS 更新。"""
    j_f = np.array([[75.0, -2.0, 1.0], [2.0, 6.0, -75.0]])
    j_s = np.array([[1.0, 75.0, 1.5], [4.0, -1.0, -75.0]])
    ref = {'front': (320.0, 420.0), 'side': (320.0, 420.0)}
    target_xy = (100.0, 50.0)
    true_aligned = (110.0, 45.0, -6.5)

    def obs(pose, *, shift=None):
        shift = shift or {}
        d = np.asarray(pose) - np.asarray(true_aligned)
        tp = {}
        for name, j in (('front', j_f), ('side', j_s)):
            du, dv = shift.get(name, (0.0, 0.0))
            p = np.asarray(ref[name]) + j @ d + np.array([du, dv])
            tp[name] = (float(p[0]), float(p[1]))
        return tp, ref

    sess = ToolAlignmentSession(
        1, target_xy, ((80.0, 150.0), (20.0, 80.0), (-15.0, 5.0)),
        AlignConfig(min_gap_mm=1.0),
    )
    pose = (109.2, 45.8, -3.0)  # 真实间隙 3.5mm
    for _ in range(5):
        tp, rp = obs(pose)
        dec = sess.step(pose, tp, rp)
        assert dec['status'] == 'move', dec
        pose = dec['target']
    assert sess.jacobian_estimator.initialized

    # 1) 模型残差 ~4px（间隙 ~3.5mm）-> 不再拦截，正常继续对准
    pose = (pose[0], pose[1], -3.0)
    tp_res, rp = obs(pose, shift={'front': (0.0, 8.0)})
    dec_ok = sess.step(pose, tp_res, rp)
    assert dec_ok['status'] in ('move', 'converged'), dec_ok

    # 2) 针尖跳 40px -> 疑似识别错误拦截
    tp_jump, rp = obs(pose, shift={'front': (0.0, 40.0)})
    dec_jump = sess.step(pose, tp_jump, rp)
    assert dec_jump['status'] == 'failed'
    assert '疑似识别错误' in dec_jump['reason']

    # 3) 真实间隙逼近 1.0mm（1.02mm 扣除余量后 < 1.0mm）-> 先纯抬 Z 再识别
    low_pose = (pose[0], pose[1], true_aligned[2] + 1.02)
    tp_low, rp = obs(low_pose)
    dec_low = sess.step(low_pose, tp_low, rp)
    assert (dec_low['status'], dec_low['kind']) == ('move', 'lift')
    assert dec_low['target'][:2] == low_pose[:2]
    assert dec_low['predicted_gap_mm'] >= 2.0
    assert sess.step(dec_low['target'], *obs(dec_low['target']))['status'] in ('move', 'converged')


@pytest.mark.usefixtures('legacy_station_scales')
def test_tool_change_collision_guard_conservative_and_gross_error():
    """换针对刀防撞：模型残差 ~4px 放行、40px 跳变疑似识别错误、低间隙不足、在线 RLS 且会话可 JSON 序列化。"""
    j_f = np.array([[75.0, -2.0, 1.0], [2.0, 6.0, -75.0]])
    j_s = np.array([[1.0, 75.0, 1.5], [4.0, -1.0, -75.0]])
    baseline = SimpleNamespace(views=[
        SimpleNamespace(name='front', jacobian=j_f),
        SimpleNamespace(name='side', jacobian=j_s),
    ])
    ref = {'front': (320.0, 420.0), 'side': (320.0, 420.0)}
    ctx = SimpleNamespace(config=SimpleNamespace(tool_offset={'align': {'min_gap_mm': 1.0}}))

    class Board:
        def __init__(self, **values):
            self.data = values
        def read(self, key, default=None):
            return self.data.get(key, default)
        def write(self, key, value, name):
            self.data[key] = value

    session = {'id': 'tc1', 'tool': 1}
    bb = Board(
        tooltip_baseline=baseline,
        tooltip_ref_points=ref,
        tooltip_session=session,
        actual=(100.0, 50.0, -3.0),
    )

    # 1) 真实间隙 3.3mm + 8px 残差（RMS ~4px）-> 放行，且 tooltip_session 可 JSON 序列化
    pts_mod = {
        'front': tuple((np.asarray(ref['front']) + j_f @ np.array([0.0, 0.0, 3.3]) + np.array([0.0, 8.0])).tolist()),
        'side': tuple((np.asarray(ref['side']) + j_s @ np.array([0.0, 0.0, 3.3])).tolist()),
    }
    _check_tooltip_collision(ctx, bb, pts_mod, (0.0, 0.0, 0.0))
    assert json.dumps(session)  # 确保 estimator 未污染可序列化会话字典
    assert session['last_clearance']['conservative_gap_mm'] > 3.0

    # 2) 针尖跳 40px -> 疑似识别错误拦截
    pts_jump = {
        'front': tuple((np.asarray(ref['front']) + j_f @ np.array([0.0, 0.0, 3.3]) + np.array([0.0, 40.0])).tolist()),
        'side': tuple((np.asarray(ref['side']) + j_s @ np.array([0.0, 0.0, 3.3])).tolist()),
    }
    with pytest.raises(GuardError, match='疑似识别错误'):
        _check_tooltip_collision(ctx, bb, pts_jump, (0.0, 0.0, 0.0))

    # 3) 真实间隙逼近 1.0mm（1.02mm，保守间隙 0.97mm < 1.0mm）-> 标准尖间隙不足拦截
    pts_low = {
        'front': tuple((np.asarray(ref['front']) + j_f @ np.array([0.0, 0.0, 1.02])).tolist()),
        'side': tuple((np.asarray(ref['side']) + j_s @ np.array([0.0, 0.0, 1.02])).tolist()),
    }
    with pytest.raises(GuardError, match='标准尖间隙不足'):
        _check_tooltip_collision(ctx, bb, pts_low, (0.0, 0.0, 0.0))
