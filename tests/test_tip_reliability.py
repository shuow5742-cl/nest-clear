from types import SimpleNamespace
import numpy as np
import pytest
from nest_clear.flow.calibration import SolveTips
from nest_clear.tooltip import ViewCalib, ToolTipBaseline
from nest_clear.guard import GuardError


class Board:
    def __init__(self, **values): self.values = values
    def read(self, key): return self.values.get(key)
    def write(self, key, value, name): self.values[key] = value


class Events:
    def emit(self, *args, **kwargs): pass


def context():
    cfg = SimpleNamespace(max_residual_mm=.1, max_condition=10., z_disagreement_mm=.1,
                          max_step_mm=.5, consistency_relative_ratio=.10,
                          tip_tolerance_mm=.03, click_timeout_s=.01, quality_hard_fail=True)
    return SimpleNamespace(config=SimpleNamespace(tool_calibration=cfg), events=Events())


def board():
    baseline = ToolTipBaseline('tool1', (0,0,0), [
        ViewCalib('front', (0,0), ((10,0,0),(0,0,10)), 10),
        ViewCalib('side', (0,0), ((0,10,0),(0,0,10)), 10)])
    focus = {v: dict(focused=True, coarse=False, width_px=10) for v in ('front','side')}
    return Board(tooltip_baseline=baseline, tooltip_points={'front': (0.,0.), 'side': (0.,0.)},
                 tooltip_focus=focus, tooltip_session={'tool': 1, 'images': [{}]}, task_id=1)


@pytest.mark.parametrize('kind,reason', [('missing','检测失败'), ('coarse','coarse'), ('blur','不清晰'),
                                         ('width','宽度'), ('z','Z 分歧'), ('condition','条件数')])
def test_reliability_reasons(kind, reason):
    ctx, bb = context(), board()
    if kind == 'missing': bb.values['tooltip_points']['front'] = None
    if kind == 'coarse': bb.values['tooltip_focus']['front']['coarse'] = True
    if kind == 'blur': bb.values['tooltip_focus']['front']['focused'] = False
    if kind == 'width': bb.values['tooltip_focus']['front']['width_px'] = 14
    if kind == 'z': bb.values['tooltip_points']['side'] = (0, 10)
    if kind == 'condition': ctx.config.tool_calibration.max_condition = 1.01
    node = SolveTips(ctx); node._blackboard = bb
    if kind == 'missing':
        with pytest.raises(GuardError, match=reason):
            node.perform()
    else:
        node.perform()
        assert any(reason in note for note in bb.read('tooltip_session')['round_warnings'])
        assert bb.read('tooltip_result') is not None


@pytest.mark.parametrize('delta,disagreement,limit', [
    ((.5, .5, 0.), .15, .10),  # 各轴刚好在单步上限内
    ((.02, .02, 0.), .15, .10),  # 修正量已在到位容差内
    ((0., 0., 3.), .45, .10),  # 远处也使用相同诊断门限
])
def test_consistency_limits_only_record_diagnostics(delta, disagreement, limit):
    ctx, bb = context(), board()
    x, y, z = delta
    bb.values['tooltip_points'] = {'front': (-10 * x, -10 * z),
                                   'side': (-10 * y, -10 * (z + disagreement))}
    node = SolveTips(ctx)
    node._blackboard = bb
    node.perform()
    warnings = bb.read('tooltip_session')['round_warnings']
    assert f'侧面相机投影残差 {disagreement:.3f} mm 超过阈值 {limit:.3f} mm' in warnings
    assert f'两视图 Z 分歧 {disagreement:.3f} mm 超过阈值 {limit:.3f} mm' in warnings
    assert bb.read('tooltip_result').delta_xyz == pytest.approx(delta)


def test_missing_detection_keeps_original_diagnostic_and_advice():
    ctx, bb = context(), board()
    bb.read('tooltip_points')['front'] = None
    bb.read('tooltip_focus')['front']['diagnostic'] = 'no dark component'
    node = SolveTips(ctx); node._blackboard = bb
    with pytest.raises(GuardError) as exc:
        node.perform()
    assert '正面相机无法识别针尖：图像中未找到暗色针尖区域' in str(exc.value)
    assert '检查背光与曝光，以及针尖是否在画面内。' in str(exc.value)
