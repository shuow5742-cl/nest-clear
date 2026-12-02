import csv
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from nest_clear.tooloffset import cone_depth
from nest_clear.tooloffset.cone_depth import ConeDepthConfig, ConeFocusScanSession, fit_cone_focus_curve
from test_t124_cone_depth_mode import _make_e2e_rig


START = (-26.000, 199.932, -41.369)


def _field_curve():
    # 首测 20261201_152054_073064/focus_curve.csv 的 coarse 行，使用实测坐标。
    path = Path(__file__).parent / 'fixtures' / 't129_field_focus_curve.csv'
    with path.open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: float(row['z_actual']))
    z, ten, erf = (np.array([float(row[key]) for row in rows]) for key in rows[0])
    return z, ten, erf


def _run_scan(rig, *, settle_z_offset=0.0, limit=200):
    moves = []
    xy = rig.plc.actual[:2]
    for _ in range(limit):
        code, coordinates = rig.request(90)
        if code != 90:
            return code, moves
        target = coordinates['scan_xyz']
        assert target[:2] == xy
        assert -42 <= target[2] <= 0
        moves.append(target[2])
        rig.plc.actual = (*target[:2], target[2] + settle_z_offset)
    pytest.fail('90 扫描未结束')


def _mock_focus_measurement(rig, monkeypatch, score, *, cv=0, widths=lambda z: 3.5):
    def focus(payload):
        z = payload['z_actual']
        session = payload['session']['cone_focus_session']
        assert np.isclose(rig.plc.actual[2], z, rtol=0, atol=1e-9)
        assert len(payload['frames']) == session.cfg.frames_per_step
        assert all(meta['exposure_us'] == session.exposure_us for _, meta in payload['frames'])
        metrics = {'tenengrad': score(z), 'frame_cv': cv, 'erf_width_px': widths(z),
                   'frame_count': len(payload['frames'])}
        return {'metrics': metrics, 'roi_center_uv': payload['center_uv'], 'track_ok': True}

    monkeypatch.setattr(rig.worker, '_execute_cone_focus_shot', focus)


def _artifacts(rig):
    directory = next((rig.events.run_directory / 'conedepth').iterdir())
    with (directory / 'focus_curve.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    fit = json.loads((directory / 'focus_fit.json').read_text())
    return fit, rows


def test_replay_field_rise_finds_peak_above_old_window(tmp_path, monkeypatch):
    zs, scores, widths = _field_curve()
    peak = -36.2
    assert scores[-1] > scores[0] * 1.4
    assert peak > zs[-1]
    # 实测段插值，上一窗口外接连续的模拟峰。其 3% 半宽大于初始细扫窗口。
    curvature = 0.024
    peak_score = scores[-1] + curvature * (zs[-1] - peak)**2

    def score(z):
        if z <= zs[-1]:
            return float(np.interp(z, zs, scores))
        return peak_score - curvature * (z - peak)**2

    def erf(z):
        return float(widths[int(abs(z - zs[0]) * 91) % len(widths)])

    rig = _make_e2e_rig(tmp_path, start_xyz=START, z_peak_mm=peak,
                        focus_config={'fine_half_range_mm': 0.6, 'frames_per_step': 5})
    rig.cam.cone_world_xy = START[:2]
    try:
        _mock_focus_measurement(rig, monkeypatch, score, widths=erf)
        code, moves = _run_scan(rig, settle_z_offset=0.0001)
        assert code == 91
        fit, rows = _artifacts(rig)
        assert fit['z_cone_cam_mm'] == pytest.approx(peak, abs=0.01)
        assert fit['fine_fit']['endpoint_drop_ok']
        assert fit['fine_fit']['erf']['usage'] == '仅参考'
        assert fit['fine_expanded']
        assert fit['fine_count'] == 61
        assert fit['fine_fit']['tenengrad']['r2'] >= 0.8
        assert fit['z_uncertainty_mm'] >= 0
        search = [float(row['z_actual']) for row in rows if row['pass'] == 'search']
        assert min(search) < peak < max(search)
        assert sum(z > peak for z in search) >= 3
        assert search[0] == pytest.approx(START[2])
        assert [float(row['z_actual']) for row in rows[1:]] == pytest.approx(np.array(moves) + 0.0001, abs=1e-9)
        assert len(rows) == len(moves) + 1
        assert rig.cam.restored and rig.cam.exposure_us == 6000
    finally:
        rig.clock.shutdown()


@pytest.mark.parametrize(('direction', 'start_z', 'label'), [(1, -3, '往上'), (-1, -39, '往下')])
def test_peak_outside_range_returns_99_even_with_erf_peak(tmp_path, monkeypatch, direction, start_z, label):
    rig = _make_e2e_rig(tmp_path, start_xyz=(130, 70, start_z), z_peak_mm=start_z)
    try:
        _mock_focus_measurement(rig, monkeypatch, lambda z: 0.5 + 0.08 * direction * (z - start_z),
                                widths=lambda z: np.hypot(2.5, 1.2 * (z - start_z)))
        code, moves = _run_scan(rig)
        assert code == 99
        assert moves[-1] == (0 if direction == 1 else -42)
        reason = f'清晰度峰在 Z 范围外（{label}）'
        assert reason in rig.plc.diagnostic['what']
        fit, _ = _artifacts(rig)
        assert reason in fit['failure']
        assert fit['z_cone_cam_mm'] is None
        assert rig.cam.restored
    finally:
        rig.clock.shutdown()


def test_unstable_frames_return_99_with_valid_tenengrad_peak(tmp_path, monkeypatch):
    rig = _make_e2e_rig(tmp_path)
    try:
        _mock_focus_measurement(rig, monkeypatch, lambda z: 0.25 + 0.75 * np.exp(-((z + 18.35)/0.9)**2), cv=0.06)
        code, _ = _run_scan(rig)
        assert code == 99
        assert '画面不稳定' in rig.plc.diagnostic['what']
        fit, _ = _artifacts(rig)
        assert fit['fine_fit']['tenengrad']['r2'] >= 0.8
        assert fit['fine_fit']['frame_cv_median'] == 0.06
        assert rig.cam.restored
    finally:
        rig.clock.shutdown()


@pytest.mark.parametrize('persistent', [False, True])
def test_saturation_reduces_exposure_locks_and_restores(tmp_path, monkeypatch, persistent):
    rig = _make_e2e_rig(tmp_path, focus_config={'frames_per_step': 5})
    rig.cam.exposure_auto = 'Continuous'
    history = []
    execute = rig.cam.execute

    def capture(payload):
        shot, meta = execute(payload)
        if payload.get('operation') == 'set_exposure':
            rig.cam.exposure_auto = 'Off'
            history.append(('set', rig.cam.exposure_us))
        if shot is not None:
            recorded = rig.cam.exposure_us
            if persistent or recorded > 5000:
                uv = rig.worker._synth_tip_uv(shot)
                cv2.circle(shot, (round(uv[0] + 30), round(uv[1] - 30)), 18, 255, -1)
            history.append(('capture', recorded))
        return shot, meta

    monkeypatch.setattr(rig.cam, 'execute', capture)
    _mock_focus_measurement(rig, monkeypatch, lambda z: 0.2 + 0.8 * np.exp(-((z + 18.35)/0.9)**2))
    try:
        code, _ = _run_scan(rig)
        assert code == 91
        fit, _ = _artifacts(rig)
        locked = fit['exposure_us']
        writes = [exposure for action, exposure in history if action == 'set']
        assert writes == sorted(set(writes), reverse=True)
        assert writes[0] == 10000 and writes[-1] == locked
        assert fit['exposure_tries'] == len(writes) - 1
        assert all(exposure == locked for _, exposure in history[history.index(('set', locked)) + 1:])
        focus_ui = rig.events.status.data['tooloffset']['cone_depth']['focus']
        assert focus_ui['exposure_us'] == locked
        assert focus_ui['saturated_fraction'] == fit['saturated_fraction']
        if persistent:
            assert locked == 500
            assert fit['saturated_fraction'] > 0.01
            assert fit['exposure_warning']
        else:
            assert 500 <= locked < 10000
            assert fit['saturated_fraction'] <= 0.01
            assert fit['exposure_warning'] is None
        assert rig.cam.restored
        assert rig.cam.exposure_us == 6000
        assert rig.cam.exposure_auto == 'Continuous'
    finally:
        rig.clock.shutdown()


def test_frame_cv_uses_individual_scores(monkeypatch):
    monkeypatch.setattr(cone_depth, 'cone_roi_metrics', lambda score, *_args, **_kwargs: {
        'tenengrad': score, 'erf_width_px': None, 'valid_profiles': 0, 'saturated_fraction': 0,
        'roi_mean': 1, 'roi_p99': 1, 'roi_box': None,
    })
    scores = [0.9, 1, 1.1, 1, 1]
    result = cone_depth.measure_cone_focus_frames(scores, [(0, 0)] * len(scores))
    assert result['tenengrad'] == 1
    assert result['frame_cv'] == pytest.approx(np.std(scores))
    assert result['frame_count'] == 5


def test_scan_budget_includes_initial_sample():
    session = ConeFocusScanSession(replace(ConeDepthConfig(), max_scan_steps=2))
    xyz = (130, 70, -18)
    session.start_search(xyz, (200, 200), (400, 400))
    assert session.add_scan_sample(xyz, {'tenengrad': 0.5}, roi_center_uv=(200, 200), track_ok=True) == 'move'
    assert session.add_scan_sample(session.target_pose, {'tenengrad': 0.6},
                                   roi_center_uv=(200, 200), track_ok=True) == 'failed'
    assert '最大步数 2' in session.failure


def test_erf_peak_cannot_rescue_poor_tenengrad_fit():
    rows = [
        {'z_actual': float(z), 'tenengrad': 1 - 0.5 * (z + 10)**2 + 0.07 * (-1)**i,
         'erf_width_px': np.hypot(2, 1.2 * (z + 10)), 'frame_cv': 0}
        for i, z in enumerate(np.linspace(-10.6, -9.4, 25))
    ]
    result = fit_cone_focus_curve(rows, config=ConeDepthConfig(), scan_rows=rows)
    assert result['endpoint_drop_ok']
    assert result['erf']['z_peak'] == pytest.approx(-10)
    assert '拟合 R²' in result['reason']
    assert result['z_cone_cam'] is None


def test_start_at_peak_and_extend_both_sides():
    session = ConeFocusScanSession()
    xyz = (130, 70, -20)
    center = (200, 200)
    session.start_search(xyz, center, (400, 400))
    while session.phase == 'search':
        z = xyz[2]
        assert session.add_scan_sample(xyz, {'tenengrad': 1 - 0.03 * (z + 20)**2},
                                       roi_center_uv=center, track_ok=True) == 'move'
        xyz = session.target_pose
    assert session.phase == 'medium'
    zs = [row['z_actual'] for row in session.search_rows]
    assert zs[0] == -20
    assert min(zs) == -22
    assert max(zs) == -18


def test_abort_between_90_requests_restores_exposure_before_next_request(tmp_path):
    from nest_clear.tooloffset.commands import send

    rig = _make_e2e_rig(tmp_path)
    try:
        code, coordinates = rig.request(90)
        assert code == 90
        assert rig.cam.exposure_us == 10000
        send(rig.events.directory, 'tooloffset_abort')
        rig.clock.tick_once()
        assert rig.cam.restored and rig.cam.exposure_us == 6000
        rig.plc.actual = tuple(coordinates['scan_xyz'])
        code, _ = rig.request(90)
        assert code == 99
        assert '用户放弃' in rig.plc.diagnostic['what']
    finally:
        rig.clock.shutdown()
