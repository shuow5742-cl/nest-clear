"""T171 单元测试：P4 五帧标准差超限原位重拍 + P3 自动基准/换针对刀间隙不足先抬 Z。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from autoweaver.motion_policy.nodes.node import Status

from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoBaselineFailed, AutoSearch, Sample, VIEWS
from nest_clear.baseline.ref_cone_guard import ConeClearance, ConeGap
from nest_clear.baseline.runout import (
    STD_EXCEED_MAX_RECAPTURES,
    format_std_recapture_failure,
    is_std_exceed_only,
    recapture_on_std_exceed,
)
from nest_clear.baseline.session import BaselineSession, DEFAULTS as BASELINE_DEFAULTS
from nest_clear.flow.calibration import ConfirmCalibration
from nest_clear.flow.tool_offset import ToolOffset
from nest_clear.guard import GuardError
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.ref_cone import RefConeResult
from nest_clear.tooltip.ref_cone_gap import JACOBIAN_MODE, SCALE_MODE


# ---------------------------------------------------------------------------
# B (P4): 共用重拍函数
# ---------------------------------------------------------------------------

def _std_report(rejected: bool, reason: str = '') -> dict:
    reasons = [reason] if (rejected and reason) else []
    return {
        'views': {
            'front': {'accepted': True, 'reasons': [], 'frames': [], 'median_uv': [100.0, 100.0]},
            'side': {'accepted': not rejected, 'reasons': reasons, 'frames': [], 'median_uv': [100.0, 100.0]},
        },
        'std_max_px': 0.3,
        'rejected': rejected,
        'reason': reason if rejected else '',
    }


def test_recapture_on_std_exceed_passes_after_recapture():
    calls = []
    recapture_events = []
    reports = [
        _std_report(True, '侧面标定尖五帧 v 标准差 0.320 > 0.3 px'),
        _std_report(False),
    ]

    def capture(attempt):
        calls.append(attempt)
        return {'attempt': attempt}

    def measure(img):
        rep = reports[img['attempt']]
        return ({'ok': not rep['rejected'], 'rep': rep}, (rep,))

    images, result, recaptures, std_final = recapture_on_std_exceed(
        capture,
        measure,
        on_recapture=lambda a, m, r, _i, _res: recapture_events.append((a, m, r)),
    )
    assert calls == [0, 1]
    assert images == {'attempt': 1}
    assert result['ok'] is True
    assert recaptures == 1
    assert std_final is False
    assert len(recapture_events) == 1
    assert recapture_events[0][:2] == (1, STD_EXCEED_MAX_RECAPTURES)


def test_recapture_on_std_exceed_fails_after_3_attempts_with_count():
    calls = []
    recapture_events = []
    reason = '侧面标定尖五帧 v 标准差 0.320 > 0.3 px'

    def capture(attempt):
        calls.append(attempt)
        return {'attempt': attempt}

    def measure(_img):
        rep = _std_report(True, reason)
        return ({'ok': False, 'rep': rep}, (rep,))

    _, result, recaptures, std_final = recapture_on_std_exceed(
        capture,
        measure,
        on_recapture=lambda a, m, r, _i, _res: recapture_events.append((a, m, r)),
    )
    assert calls == [0, 1, 2]
    assert result['ok'] is False
    assert recaptures == 2
    assert std_final is True
    assert len(recapture_events) == 2
    msg = format_std_recapture_failure(reason, recaptures)
    assert '已原位重拍 2 次' in msg


def test_recapture_does_not_retry_non_std_failure():
    calls = []
    rep = _std_report(True, '侧面无法识别针尖：图像中未找到暗色针尖区域')
    assert not is_std_exceed_only(rep)

    _, _, recaptures, std_final = recapture_on_std_exceed(
        lambda a: calls.append(a) or {'attempt': a},
        lambda _img: ({'ok': False}, (rep,)),
    )
    assert calls == [0]
    assert recaptures == 0
    assert std_final is False


# ---------------------------------------------------------------------------
# B (P4): 手动基准 BaselineSession 集成重拍
# ---------------------------------------------------------------------------

class _DummyEvents:
    def __init__(self):
        self.records = []

    def emit(self, name, **fields):
        self.records.append((name, fields))


class _DummyImages(dict):
    def __init__(self, idx):
        super().__init__(front=np.zeros((10, 10), dtype=np.uint8), side=np.zeros((10, 10), dtype=np.uint8))
        self.frames = {'front': [np.zeros((10, 10), dtype=np.uint8)] * 5, 'side': [np.zeros((10, 10), dtype=np.uint8)] * 5}
        self.capture_times = {}
        self.idx = idx


def _make_baseline_session_stub(reports, monkeypatch):
    from nest_clear.baseline import session as bs_mod

    obj = object.__new__(BaselineSession)
    obj.phase = 'live'
    obj.tool = 1
    obj.cfg = dict(BASELINE_DEFAULTS)
    obj.config = SimpleNamespace(
        tool_calibration=SimpleNamespace(
            detection={'front': {}, 'side': {}},
            frame_std_max_px=0.3,
        )
    )
    obj.events = _DummyEvents()
    obj.candidate = None
    obj.manual_points = {}
    obj.manual_clicks = {}
    obj.measurement = None
    obj.frames = None
    capture_count = {'n': 0}

    def fake_execute(_payload):
        idx = capture_count['n']
        capture_count['n'] += 1
        return _DummyImages(idx)

    obj.cameras = SimpleNamespace(execute=fake_execute)
    obj._archive = lambda _img: None
    obj._push_rejected_measurement = lambda *_a, **_kw: None
    obj._measure = lambda img: ({'front': SimpleNamespace(point_uv=(100.0, 100.0)), 'side': SimpleNamespace(point_uv=(100.0, 100.0))}, reports[img.idx])
    monkeypatch.setattr(bs_mod, 'measure_baseline_cone_frames', lambda *_a, **_kw: {})
    monkeypatch.setattr(bs_mod, 'station_ref_config', lambda *_a, **_kw: {})
    return obj, capture_count


def test_manual_baseline_recaptures_on_std_exceed_and_passes(monkeypatch):
    reports = [
        _std_report(True, '侧面五帧 v 标准差 0.350 > 0.3 px'),
        _std_report(False),
    ]
    obj, capture_count = _make_baseline_session_stub(reports, monkeypatch)
    obj._evaluate = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('reached_evaluate'))
    with pytest.raises(RuntimeError, match='reached_evaluate'):
        obj._command('baseline_measure', {})
    assert capture_count['n'] == 2
    recap_events = [e for e in obj.events.records if e[0] == 'baseline_std_recapture']
    assert len(recap_events) == 1
    assert recap_events[0][1]['attempt'] == 1


def test_manual_baseline_fails_after_3_std_exceeds_with_count(monkeypatch):
    reason = '侧面五帧 v 标准差 0.350 > 0.3 px'
    reports = [_std_report(True, reason) for _ in range(3)]
    obj, capture_count = _make_baseline_session_stub(reports, monkeypatch)
    with pytest.raises(ValueError, match='已原位重拍 2 次'):
        obj._command('baseline_measure', {})
    assert capture_count['n'] == 3
    recap_events = [e for e in obj.events.records if e[0] == 'baseline_std_recapture']
    assert len(recap_events) == 2


# ---------------------------------------------------------------------------
# B (P4): 90 对准识别 ToolOffset._handle_tool_align 集成重拍
# ---------------------------------------------------------------------------

class _FakeBB:
    def __init__(self, data):
        self._data = dict(data)

    def read(self, key, default=None):
        return self._data.get(key, default)

    def write(self, key, value, _who=''):
        self._data[key] = value


def _make_tooloffset_node_for_align(align_res):
    events = _DummyEvents()
    ctx = SimpleNamespace(events=events, config=SimpleNamespace(tool_offset={'align': {}}))
    node = ToolOffset(ctx)
    align_stub = SimpleNamespace(
        p0=(100.0, 30.0, -6.8),
        jacobian_fit_info={},
        probe_index=0,
        align_iteration=0,
        last_delta_xy=None,
        last_gap_mm=2.0,
        last_predicted_gap_mm=2.0,
    )
    session = {
        'tool': 1,
        'shots': 0,
        'p0': [100.0, 30.0, -6.8],
        'phase': 'probing',
        'align_session': align_stub,
        'cone_depth_mode': False,
    }
    bb = _FakeBB({
        'tooloffset_session': session,
        'tooloffset_align_step': align_res,
        'task_id': 42,
        'request_func': 100,
    })
    node._blackboard = bb
    node.actual = (100.0, 30.0, -6.8)
    node.align_expected_target = (100.0, 30.0, -6.8)
    node.align_std_recaptures = 0
    started_calls = []
    node.start_call = lambda worker, payload, key: started_calls.append((worker, payload, key))
    node.publish = lambda *_a, **_kw: None
    failures = []
    node.fail = lambda reason, **_kw: failures.append(reason) or Status.SUCCESS
    return node, bb, events, started_calls, failures


def test_tooloffset_align_recaptures_on_std_exceed_and_passes():
    reason = '侧面标定尖五帧 v 标准差 0.320 > 0.3 px'
    res_std = {
        'ok': False,
        'reason': reason,
        'tool_measurement': _std_report(False),
        'ref_measurement': _std_report(True, reason),
    }
    node, bb, events, started_calls, failures = _make_tooloffset_node_for_align(res_std)

    # 第 1 次超限 -> 原位重拍，不失败
    status = node._handle_tool_align()
    assert status == Status.RUNNING
    assert not failures
    assert node.align_std_recaptures == 1
    assert node.stage == 'capture_tool'
    assert len(started_calls) == 1 and started_calls[0][0] == 'calib_camera'
    assert [e for e in events.records if e[0] == 'tooloffset_std_recapture'][0][1]['attempt'] == 1

    # 第 2 次合格 -> 正常进入决策（不失败）
    bb.write('tooloffset_align_step', {
        'ok': True,
        'reason': '',
        'decision': {'status': 'move', 'phase': 'probing', 'probe_step': 1, 'target': (102.0, 30.0, -6.8), 'predicted_gap_mm': 2.5},
    })
    node.set_reply = lambda code, coords=None: (code, coords)
    reply = node._handle_tool_align()
    assert reply == (100, {'calibration1_xyz': (102.0, 30.0, -6.8)})
    assert not failures


def test_tooloffset_align_fails_after_3_std_exceeds_with_count():
    reason = '侧面标定尖五帧 v 标准差 0.320 > 0.3 px'
    res_std = {
        'ok': False,
        'reason': reason,
        'tool_measurement': _std_report(False),
        'ref_measurement': _std_report(True, reason),
    }
    node, _, events, started_calls, failures = _make_tooloffset_node_for_align(res_std)

    assert node._handle_tool_align() == Status.RUNNING  # 重拍 1
    assert node._handle_tool_align() == Status.RUNNING  # 重拍 2
    node._handle_tool_align()                           # 第 3 次仍超限 -> 失败
    assert len(started_calls) == 2
    assert len(failures) == 1
    assert '已原位重拍 2 次' in failures[0]
    assert len([e for e in events.records if e[0] == 'tooloffset_std_recapture']) == 2

