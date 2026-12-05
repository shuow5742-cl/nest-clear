"""无 TCP 的换针对刀握手：模拟相机、命令文件和 PLC 坐标。"""
import csv
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from autoweaver.motion_policy.nodes.node import Status
from calibration_fixtures import seed_offset, with_chain, write_camera
from nest_clear.config import load_config
from nest_clear.devices.calib_cameras import CalibCamera
from nest_clear.flow.calibration import CheckPosition, ConfirmCalibration, DetectTips, StartCalibration, SaveCompensation, CalibrationFailed
from nest_clear.flow.modes import Mode
from nest_clear.tooltip import ToolTipBaseline, ViewCalib, fit_view_jacobian
from nest_clear.tooltip.jacobian_quality import check_station_jacobians
from nest_clear.tooltip.store import save_baseline, load_baseline, initialize_tools, load_tools
from nest_clear.tooloffset.commands import send
from nest_clear.workers.calib_camera import CaptureImages

ROOT = Path(__file__).resolve().parents[1]
FIELD_T117 = ROOT / 'tests/data/t117'  # 20261130_autobase9, tool 2, task 357.
P0 = (10., 20., 30.)
J = {'front': ((74, 0, 0), (0, 0, 74)), 'side': ((0, 74, 0), (0, 0, 74))}
STATION_J = {name: (jac[0], (0, 0, -74)) for name, jac in J.items()}

class Board:
    def __init__(self, **values): self.data = values
    def read(self, key, default=None): return self.data.get(key, default)
    def write(self, key, value, name): self.data[key] = value

class Events:
    def __init__(self, root): self.directory = root; self.run_directory = root / 'run'; self.rows = []
    def emit(self, name, **fields): self.rows.append((name, fields))
    def clock(self): return datetime.now().astimezone()
    def meta_update(self, **kw): pass

@pytest.fixture
def rig(tmp_path):
    config = load_config(ROOT / 'config/nest_clear.yaml')
    # Mock cameras render the legacy silhouette, not a three-pronged needle.
    for settings in config.tool_calibration.detection.values(): settings['method'] = 'silhouette'
    config = replace(config, travel=((-100., 100.),)*3, tool_calibration=replace(config.tool_calibration, enabled=True, directory=str(tmp_path), station_z_max_mm=100.0), tools=((1.,2.,3.),(4.,5.,6.)))
    cam_path = write_camera(tmp_path / 'camera.yaml')
    for tool in (1, 2):
        seed_offset(tmp_path, cam_path, tool, config.tools[tool - 1])
    config = replace(config, vision=replace(config.vision, calibration=str(cam_path)))
    events = Events(tmp_path)
    ctx = SimpleNamespace(config=config, events=events)
    return ctx, tmp_path

def setup(rig, tool=1, pending=False, offset=(0.,0.,0.), *, p0=P0, actual=None, jacobians=J,
          ref_v=400, target_v=242, mock_target_v=240, task_id=1):
    ctx, root = rig
    views = [ViewCalib(n, (320, target_v), None if pending else j) for n,j in jacobians.items()]
    baseline = ToolTipBaseline(f'tool{tool}', p0, views, ctx.config.tools[tool-1], jacobian_pending=pending)
    save_baseline(with_chain(baseline, tool), root / f'tool{tool}_baseline.yaml', tool=tool, source='test')
    bb = Board(request_func=100 if tool == 1 else 110, task_id=task_id, mode=Mode.IDLE, actual=p0 if actual is None else actual)
    start = StartCalibration(ctx); start._blackboard = bb; start.perform()
    check = CheckPosition(ctx, True); check._blackboard = bb; check.perform()
    cameras = {}
    for name, jac in jacobians.items():
        c = CalibCamera(name, {'backend':'mock','target_uv':[320,mock_target_v], 'p0':p0, 'jacobian':jac,
                              'tip_offset':offset, 'ref_tip_uv':[320,ref_v], 'size':[max(480, ref_v + 80), 640]},
                        lambda: bb.read('actual'))
        c.open(); cameras[name] = c
    return bb, cameras

def capture(ctx, bb, cameras):
    images = CaptureImages()
    for name, camera in cameras.items():
        images.frames[name] = [camera.capture() for _ in range(5)]
        images[name] = images.frames[name][0]
    bb.write('tooltip_images', images, 'test')
    bb.read('tooltip_session')['images'].append(
        {'raw': {}, 'overlay': {}, 'iteration': len(bb.read('tooltip_session')['images']) + 1})
    node = DetectTips(ctx)
    node._blackboard = bb
    return node.on_start()


def frame(ctx, bb, cameras):
    assert capture(ctx, bb, cameras) == Status.SUCCESS, bb.read('error')
    node = ConfirmCalibration(ctx); node._blackboard = bb
    node.start_status = node.on_start()
    assert node.start_status in (Status.RUNNING, Status.SUCCESS), bb.read('error')
    return node

def command(ctx, node, name):
    send(ctx.events.directory, name)
    return node.on_running()


def test_t121_task_243_replays_automatic_first_step(rig):
    ctx, _ = rig
    # 004720_20334 / task 243 / i01，使用 tooltip_detect 记录的针尖像素和修正量。
    actual = (-9.9462533, 173.17578125, -33.45084763)
    points = {'front': (955.18940068, 315.35134888), 'side': (845.49440860, 362.15420532)}
    dx, dy, dz = (-.55884048, 1.18495365, -2.74465542)
    # 用现场比例重建基准，并构造间隙充足的标定尖，走实际防撞守卫。
    jacobians = {'front': ((80.5, 0, 0), (0, 0, -80.5)),
                 'side': ((0, 75.1, 0), (0, 0, -75.1))}
    bb, _ = setup(rig, tool=2, p0=actual, jacobians=jacobians, task_id=243)
    baseline = bb.read('tooltip_baseline')
    views = (
        replace(baseline.views[0], target_uv=tuple(np.asarray(points['front']) + [80.5 * dx, -80.5 * dz])),
        replace(baseline.views[1], target_uv=tuple(np.asarray(points['side']) + [75.1 * dy, -75.1 * (dz - .15220786)])),
    )
    bb.write('tooltip_baseline', replace(baseline, views=views), 'test')
    bb.write('tooltip_points', points, 'test')
    bb.write('tooltip_ref_points', {v.name: (points[v.name][0], points[v.name][1] - 5 * v.jacobian[1][2])
                                   for v in views}, 'test')
    bb.write('tooltip_focus', {v: dict(focused=True, coarse=False, width_px=None, edge_width_px=2.)
                               for v in points}, 'test')
    session = bb.read('tooltip_session')
    session['images'].append({'raw': {}, 'overlay': {}, 'iteration': 1})

    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS, bb.read('error')
    assert bb.read('tooltip_result').axis_disagreement['z'] == pytest.approx(.15220786)
    assert bb.read('reply_func') == 110
    assert bb.read('reply_coordinates')['calibration2_xyz'] == pytest.approx(np.asarray(actual) + [-.5, .5, 0])
    assert session['rounds'][-1]['automatic']
    assert session['last_clearance']['conservative_gap_mm'] >= ctx.config.tool_offset['align']['min_gap_mm']
    assert not any(name == 'tooltip_state' and row['phase'] == 'limit' for name, row in ctx.events.rows)


@pytest.mark.parametrize('tool', [1, 2])
@pytest.mark.parametrize('pending,tip_offset', [
    (False, (.1, -.2, .3)),
    (True, (.1, -.2, .3)),
    (False, (0., 0., 2.)),
    (False, (0., 0., -2.)),
])
def test_off_p0_tool_change_fits_and_saves_true_compensation(rig, tool, pending, tip_offset):
    ctx, root = rig
    # The mock rasterizes to whole pixels. A 15px probe and the measured baseline
    # silhouette endpoint isolate the coordinate-math regression from raster bias.
    cfg = replace(ctx.config.tool_calibration, station_z_max_mm=0.0, tip_tolerance_mm=.009,
                  probe_step_mm=15 / 74)
    ctx.config = replace(ctx.config, tool_calibration=cfg)
    p0 = (-11.308, 223.739, -34.425)
    origin = tuple(np.asarray(p0) + [.51, -.78, .53])
    bb, cameras = setup(rig, tool, pending, tip_offset, p0=p0, actual=origin,
                        jacobians=STATION_J, target_v=242.49581699346,
                        ref_v=445 if abs(tip_offset[2]) == 2 else 400)
    session = bb.read('tooltip_session')
    assert session['station_origin'] == session['last_position'] == origin
    base = np.asarray(ctx.config.tools[tool - 1])
    verify = CheckPosition(ctx, False)
    verify._blackboard = bb
    min_gap = ctx.config.tool_offset['align']['min_gap_mm']
    from nest_clear.tooloffset.alignment import evaluate_collision_gap

    alignment_moves = fine_moves = 0
    for i in range(cfg.max_moves + 1):
        actual = np.asarray(bb.read('actual'))
        node = frame(ctx, bb, cameras)
        assert node.start_status == Status.SUCCESS
        if node.aligned:
            break
        assert session['rounds'][-1]['automatic']
        if node.stage == '对准':
            alignment_moves += 1
            fine_moves += int(np.max(np.abs(bb.read('tooltip_result').delta_xyz)) <= cfg.max_step_mm)
        assert session['iterations'] == fine_moves
        assert session['moves'] == i + 1
        assert bb.read('reply_func') == (100 if tool == 1 else 110)
        target = np.asarray(bb.read('reply_coordinates')[f'calibration{tool}_xyz'])
        step = target - actual
        assert np.max(np.abs(step)) <= cfg.max_step_mm + 1e-9
        if pending and i < 4:
            displacement = np.eye(3)[i] * cfg.probe_step_mm if i < 3 else np.zeros(3)
            assert target == pytest.approx(np.asarray(origin) + displacement)
        if step[2] < 0:
            assert step[:2] == pytest.approx([0, 0])
            if node.stage == '对准':
                assert actual[:2] == pytest.approx((np.asarray(p0) - tip_offset)[:2], abs=.02)
        pred, _ = evaluate_collision_gap(bb.read('tooltip_points'), bb.read('tooltip_ref_points'),
                                         STATION_J, step)
        assert pred.conservative_gap_mm >= min_gap
        assert session['last_clearance']['conservative_gap_mm'] >= min_gap
        assert session['rounds'][-1]['cumulative'] == pytest.approx(target - p0)
        bb.write('actual', tuple(target), 'test')
        verify.perform()
    else:
        pytest.fail('换针对刀未收敛')

    assert bb.read('reply_func') == (111 if tool == 1 else 121)
    assert session['ended'] and session['aligned_position'] == bb.read('actual')
    assert not any(name == 'tooltip_state' and row['phase'] in ('limit', 'probe', 'confirm_move', 'in_range')
                   for name, row in ctx.events.rows)
    confirmed = [row for name, row in ctx.events.rows if name == 'tooltip_confirmed'][-1]
    aligned = [row for name, row in ctx.events.rows if name == 'tooltip_aligned']
    assert confirmed['auto_confirmed'] is True and confirmed['target'] is None
    assert len(aligned) == 1 and aligned[0]['auto_confirmed'] is True
    state = ctx.events.rows[-1][1]
    assert state['phase'] == 'wait130' and state['auto_confirmed'] is True
    assert len([row for name, row in ctx.events.rows
                if name == 'tooltip_offset' and row['automatic']]) == alignment_moves + 4 * pending
    if tip_offset[2] == 2:
        assert alignment_moves >= 6
    elif tip_offset[2] == -2:
        assert alignment_moves >= 3
    finish = SaveCompensation(ctx)
    finish._blackboard = bb
    finish.perform()
    assert bb.read('reply_func') == 130
    assert session['delta'] == pytest.approx(-np.asarray(tip_offset), abs=.01)
    expected = base - tip_offset
    assert ctx.config.tools[tool - 1] == pytest.approx(expected, abs=.01)
    assert load_tools(root/'tools.yaml')['tools'][f'tool{tool}']['offset_xyz'] == pytest.approx(expected, abs=.01)
    record = json.loads((ctx.events.run_directory / 'tooltip/1/session_record.json').read_text())
    assert record['result'] == '成功' and record['rounds'][-1]['auto_confirmed'] is True
    assert bb.read('tooltip_session') is None


def test_downward_collision_allows_xy_but_replies_131_before_unsafe_z(rig):
    ctx, _ = rig
    p0 = (-11.308, 223.739, -34.425)
    origin = tuple(np.asarray(p0) + [.3, -.3, .55])
    bb, cameras = setup(rig, p0=p0, actual=origin, jacobians=STATION_J, ref_v=314)
    node = frame(ctx, bb, cameras)
    assert node.start_status == Status.SUCCESS
    target = bb.read('reply_coordinates')['calibration1_xyz']
    assert target[2] == origin[2]
    assert bb.read('tooltip_session')['last_clearance']['conservative_gap_mm'] >= ctx.config.tool_offset['align']['min_gap_mm']
    bb.write('actual', target, 'test')
    bb.write('reply_coordinates', {}, 'test')
    assert capture(ctx, bb, cameras) == Status.SUCCESS
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.FAILURE
    assert '标准尖间隙不足' in bb.read('error')
    failed = CalibrationFailed(ctx)
    failed._blackboard = bb
    failed.perform()
    assert bb.read('reply_func') == 131
    assert bb.read('reply_coordinates') == {}


def test_130_rechecks_clearance_for_actual_drift(rig):
    ctx, _ = rig
    p0 = (-11.308, 223.739, -34.425)
    bb, cameras = setup(rig, p0=p0, jacobians=STATION_J, ref_v=323)
    node = frame(ctx, bb, cameras)
    assert node.aligned
    assert node.start_status == Status.SUCCESS
    bb.write('actual', (*p0[:2], p0[2] - .09), 'test')
    finish = SaveCompensation(ctx)
    finish._blackboard = bb
    assert finish.on_start() == Status.FAILURE
    assert '标准尖间隙不足' in bb.read('error')


def test_hard_move_limit(rig):
    ctx, _ = rig
    ctx.config = replace(ctx.config, tool_calibration=replace(ctx.config.tool_calibration, max_moves=1))
    bb, cameras = setup(rig, offset=(-1.2, 0, 0))
    first = frame(ctx, bb, cameras)
    assert first.start_status == Status.SUCCESS
    assert bb.read('tooltip_session')['iterations'] == 0
    assert bb.read('tooltip_session')['moves'] == 1
    bb.write('actual', bb.read('reply_coordinates')['calibration1_xyz'], 'test')
    bb.write('reply_coordinates', {}, 'test')
    check = CheckPosition(ctx, False)
    check._blackboard = bb
    assert check.on_start() == Status.SUCCESS
    assert capture(ctx, bb, cameras) == Status.SUCCESS
    second = ConfirmCalibration(ctx)
    second._blackboard = bb
    assert second.on_start() == Status.FAILURE
    assert 'max_moves=1' in bb.read('error')
    failed = CalibrationFailed(ctx); failed._blackboard = bb; failed.perform()
    assert bb.read('reply_func') == 131
    assert bb.read('reply_coordinates') == {}


@pytest.mark.parametrize('tool', [1,2])
def test_pending_probe_and_alignment_run_automatically(rig, tool):
    from nest_clear.flow.calibration import CheckPosition
    ctx, root = rig
    assert ctx.config.tool_calibration.tip_tolerance_mm == 0.02
    bb, cameras = setup(rig, tool, pending=True, offset=(-.2,-.2,0))
    codes = []
    for index in range(6):
        check = CheckPosition(ctx, False); check._blackboard = bb; check.perform()
        node = frame(ctx, bb, cameras)
        assert node.start_status == Status.SUCCESS
        codes.append(bb.read('reply_func'))
        target = bb.read('reply_coordinates')[f'calibration{tool}_xyz']
        if index == 4:
            target = (target[0] - .06, target[1], target[2])
        bb.write('actual', target, 'test'); bb.write('reply_func', None, 'test')
    assert codes == [100 if tool == 1 else 110]*6
    saved = load_baseline(root / f'tool{tool}_baseline.yaml')
    assert not saved.jacobian_pending and all(v.jacobian is not None for v in saved.views)
    assert saved.jacobian_measured_at and list((root/'history').glob('*.yaml'))
    node = frame(ctx, bb, cameras)
    assert node.aligned
    assert node.start_status == Status.SUCCESS
    assert bb.read('reply_func') == (111 if tool == 1 else 121)
    assert np.max(np.abs(bb.read('tooltip_result').delta_xyz)) <= 0.04
    assert np.max(np.abs(np.asarray(bb.read('actual')) - P0 - (.2, .2, 0))) <= 0.04
    assert not any(name == 'tooltip_state' and row['phase'] in ('probe', 'confirm_move', 'in_range')
                   for name, row in ctx.events.rows)
    bb.write('tooltip_final', bb.read('actual'), 'test')
    finish = SaveCompensation(ctx); finish._blackboard = bb; finish.perform()
    assert bb.read('reply_func') == 130
    expected = np.asarray(ctx.config.tools[tool-1])
    assert load_tools(root/'tools.yaml')['tools'][f'tool{tool}']['offset_xyz'] == pytest.approx(expected)
    assert expected == pytest.approx(np.asarray((1,2,3) if tool == 1 else (4,5,6)) + np.asarray(bb.read('actual')) - P0)
    assert np.max(np.abs(expected - (np.asarray((1,2,3) if tool == 1 else (4,5,6)) + [.2,.2,0]))) < .1

def test_coarse_unfocused_and_inconsistent_frames_move_automatically(rig, monkeypatch):
    ctx, _ = rig
    bb, cameras = setup(rig, offset=(-.2, 0, 0))
    from itertools import cycle
    from nest_clear.tooltip import SilhouetteTipDetector
    from nest_clear.tooloffset.ref_tip_side import RefTipSideDetector

    def noisy_detection(detect, **quality):
        offsets = cycle((-2., -1., 0., 1., 2.))

        def measure(detector, image):
            result = detect(detector, image)
            u, v = result.point_uv
            return replace(result, point_uv=(u + next(offsets), v), focused=False, **quality)
        return measure

    monkeypatch.setattr(SilhouetteTipDetector, 'detect', noisy_detection(SilhouetteTipDetector.detect, coarse=True))
    monkeypatch.setattr(RefTipSideDetector, 'detect', noisy_detection(RefTipSideDetector.detect))
    assert capture(ctx, bb, cameras) == Status.SUCCESS
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS
    assert bb.read('reply_func') == 100
    row = bb.read('tooltip_session')['rounds'][-1]
    assert row['automatic']
    assert any('coarse' in warning for warning in row['warnings'])
    assert any('不清晰' in warning for warning in row['warnings'])
    attempt = bb.read('tooltip_session')['measurements'][-1]
    assert '标准差' in attempt['measurement']['reason']
    assert '标准差' in attempt['ref_measurement']['reason']


def test_t117_old_field_fit_reproduces_unobservable_y_column():
    baseline = load_baseline(FIELD_T117 / 'tool2_baseline.yaml')
    with (FIELD_T117 / 'auto_trace_fit_samples.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    xyz = np.array([[float(row[f'actual_{axis}']) for axis in 'xyz'] for row in rows])
    assert np.ptp(xyz, axis=0) == pytest.approx([.39715513, .0033315, .20002747], abs=1e-8)
    matrices = {}
    for view in baseline.views:
        uv = np.array([[float(row[f'{view.name}_{pixel}']) for pixel in 'uv'] for row in rows])
        fit = fit_view_jacobian(list(zip(xyz - baseline.p0, uv - view.target_uv)))
        assert fit.condition_number == pytest.approx(60.21438294)
        assert np.allclose(fit.jacobian, view.jacobian)
        matrices[view.name] = fit.jacobian
    quality = check_station_jacobians(matrices, {'front': .0127, 'side': .0135})
    assert not quality['passed']
    assert '景深方向 Y 串扰 134.2 px/mm' in quality['reason']
    assert '侧面 Y 横向响应 42.8 px/mm' in quality['reason']


def test_t117_field_baseline_starts_tool_change_probe(rig):
    ctx, root = rig
    path = root / 'tool2_baseline.yaml'
    baseline = with_chain(load_baseline(FIELD_T117 / path.name), 2)
    save_baseline(baseline, path, tool=2, source="test")
    original = path.read_bytes()
    bb = Board(request_func=110, task_id=357, mode=Mode.IDLE, actual=baseline.p0)
    start = StartCalibration(ctx)
    start._blackboard = bb
    start.perform()
    check = CheckPosition(ctx, True); check._blackboard = bb; check.perform()
    session = bb.read('tooltip_session')
    assert session['probing']
    assert all(v.jacobian is None for v in bb.read('tooltip_baseline').views)
    assert path.read_bytes() == original
    rejected = next(fields for name, fields in ctx.events.rows if name == 'tooltip_jacobian_rejected')
    assert '景深方向 Y 串扰' in rejected['reason'] == session['jacobian_rejection']
    session['images'].append({'raw': {}, 'overlay': {}})
    bb.write('tooltip_points', {v.name: v.target_uv for v in baseline.views}, 'test')
    bb.write('tooltip_ref_points', {v.name: (v.target_uv[0], v.target_uv[1] + 160) for v in baseline.views}, 'test')
    bb.write('tooltip_focus', {v.name: {'coarse': False, 'focused': True} for v in baseline.views}, 'test')
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS, bb.read('error')
    state = next(fields for name, fields in reversed(ctx.events.rows) if name == 'tooltip_state')
    assert state['phase'] == 'wait_plc'
    assert state['jacobian_rejection'] == rejected['reason']
    assert state['target'] == pytest.approx(np.asarray(baseline.p0) + [ctx.config.tool_calibration.probe_step_mm, 0, 0])

class ClickProcess:
    def join(self, timeout=None): pass
    def is_alive(self): return False
class ClickPipe:
    def __init__(self, points):
        from nest_clear.tooltip.click import ClickResult
        self.points = {k: ClickResult(v, 'manual', 1., 0.) for k,v in points.items()}
    def poll(self): return True
    def recv(self): return self.points
    def close(self): pass

@pytest.mark.parametrize('aligned_after_click', [True, False])
def test_click_recalculates_and_requires_confirmation(rig, aligned_after_click):
    ctx, _ = rig; bb, cameras = setup(rig)
    assert capture(ctx, bb, cameras) == Status.SUCCESS
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    front = (320, 242) if aligned_after_click else (350, 242)
    node.process, node.connection = ClickProcess(), ClickPipe({'front': front, 'side': (320, 242)})
    assert node.on_running() == Status.RUNNING
    if not aligned_after_click:
        assert not node.aligned
        assert node.on_running() == Status.RUNNING
        assert bb.read('reply_func') is None
        assert command(ctx, node, 'tooltip_confirm_move') == Status.SUCCESS
        actual = bb.read('reply_coordinates')['calibration1_xyz']
        bb.write('actual', actual, 'test')
        # 恢复自动识别后仍需确认下一次移动。
        for camera in cameras.values():
            camera.config['tip_offset'] = np.asarray(P0) - actual + (.15, 0, 0)
        node = frame(ctx, bb, cameras)
        assert node.start_status == Status.RUNNING
        assert not node.manual and not node.aligned
        assert ctx.events.rows[-1][1]['phase'] == 'confirm_move'
        assert node.on_running() == Status.RUNNING
        assert command(ctx, node, 'tooltip_confirm_move') == Status.SUCCESS
        assert bb.read('tooltip_session')['rounds'][-1]['automatic'] is False
        bb.write('actual', bb.read('reply_coordinates')['calibration1_xyz'], 'test')
        node = frame(ctx, bb, cameras)
        assert node.start_status == Status.RUNNING
        assert not node.manual
    assert node.aligned
    session = bb.read('tooltip_session')
    assert not session['ended']
    assert ctx.events.rows[-1][1]['phase'] == 'in_range'
    assert node.on_running() == Status.RUNNING
    assert bb.read('reply_func') != 111
    assert command(ctx,node,'tooltip_confirm_result') == Status.SUCCESS
    assert bb.read('reply_func') == 111
    assert session['rounds'][0]['click'] is True
    assert session['rounds'][-1]['click'] is aligned_after_click
    assert session['rounds'][-1]['auto_confirmed'] is False
    assert len(session['tip_clicks']) == 2

def test_probe_quality_warning_continues_without_saving_bad_fit(rig, monkeypatch):
    ctx,_ = rig; bb,cameras = setup(rig, pending=True)
    for index in range(4):
        node = frame(ctx,bb,cameras)
        assert node.start_status == Status.SUCCESS
        bb.write('actual',bb.read('reply_coordinates')['calibration1_xyz'],'test')
    from nest_clear.flow import calibration
    def fit_with_high_rms(samples):
        return replace(fit_view_jacobian(samples), rms_px=10.0)
    monkeypatch.setattr(calibration, 'fit_view_jacobian', fit_with_high_rms)
    assert frame(ctx, bb, cameras).aligned
    assert bb.read('reply_func') == 111
    assert '拟合残差' in bb.read('tooltip_session')['rounds'][-1]['warnings'][0]
    assert load_baseline(Path(ctx.config.tool_calibration.directory)/'tool1_baseline.yaml').jacobian_pending


def test_probe_detection_failure(rig):
    ctx,_ = rig; bb,cameras = setup(rig, pending=True)
    cameras['front'].config['undetectable'] = True
    assert capture(ctx, bb, cameras) == Status.FAILURE
    assert '无法识别针尖' in bb.read('error')

def test_two_corrections_and_position_validation(rig):
    from nest_clear.flow.calibration import CheckPosition
    ctx,_ = rig
    ctx.config = replace(ctx.config, tool_calibration=replace(ctx.config.tool_calibration, tip_tolerance_mm=0.03))
    bb,cameras = setup(rig, offset=(-.4,-.2,0))
    first = frame(ctx,bb,cameras)
    assert first.start_status == Status.SUCCESS
    target = bb.read('reply_coordinates')['calibration1_xyz']
    # PLC 到位超差只记录，仍从实测坐标继续修正。
    bb.write('actual', (target[0]-.2,target[1],target[2]), 'test')
    check = CheckPosition(ctx, False); check._blackboard = bb; check.perform()
    second = frame(ctx,bb,cameras)
    assert not bb.read('tooltip_session')['position_checks'][-1]['ok']
    assert not second.aligned
    assert second.start_status == Status.SUCCESS
    assert bb.read('reply_func') == 100
    bb.write('actual', bb.read('reply_coordinates')['calibration1_xyz'], 'test')
    check.perform()
    third = frame(ctx,bb,cameras)
    assert third.aligned
    assert third.start_status == Status.SUCCESS
    assert bb.read('reply_func') == 111
    assert bb.read('tooltip_session')['iterations'] == 2

@pytest.mark.parametrize('shortening,origin_dx', [(3.2, .513), (5.0, .513), (0., 3.6), (8.0, .513)])
def test_t120_long_automatic_alignment(rig, shortening, origin_dx):
    ctx, root = rig
    cfg = replace(ctx.config.tool_calibration, station_z_max_mm=0.0)
    ctx.config = replace(ctx.config, tool_calibration=cfg)
    p0 = (-11.308, 223.739, -34.425)
    if shortening == 8.0:
        p0 = (*p0[:2], -33.891)
    origin = (-10.795, 222.959, -33.891) if shortening else (p0[0] + origin_dx, *p0[1:])
    bb, cameras = setup(rig, offset=(0, 0, shortening), p0=p0, actual=origin,
                        jacobians=STATION_J, mock_target_v=680, target_v=682.49581699346,
                        ref_v=845, task_id=228)
    session = bb.read('tooltip_session')
    min_gap = ctx.config.tool_offset['align']['min_gap_mm']
    check = CheckPosition(ctx, False)
    check._blackboard = bb
    down_steps = 0
    for i in range(cfg.max_moves + 1):
        actual = np.asarray(bb.read('actual'))
        node = frame(ctx, bb, cameras)
        assert node.start_status == Status.SUCCESS
        if node.aligned:
            break
        assert bb.read('reply_func') == 100 and session['rounds'][-1]['automatic']
        assert session['moves'] == i + 1
        if np.max(np.abs(bb.read('tooltip_result').delta_xyz)) > cfg.max_step_mm:
            assert session['iterations'] == 0
        target = np.asarray(bb.read('reply_coordinates')['calibration1_xyz'])
        step = target - actual
        assert np.max(np.abs(step)) <= .5 + 1e-9
        assert cfg.change_z_min_mm <= target[2] <= cfg.station_z_max_mm
        if step[2] < 0:
            down_steps += 1
            assert step[:2] == pytest.approx([0, 0])
            assert actual[:2] == pytest.approx(p0[:2], abs=cfg.tip_tolerance_mm)
        assert session['last_clearance']['conservative_gap_mm'] >= min_gap
        bb.write('actual', tuple(target), 'test')
        bb.write('task_id', 229 + i, 'test')
        check.perform()
    else:
        pytest.fail('换针对刀未收敛')
    assert bb.read('reply_func') == 111
    assert session['iterations'] == 1 and session['moves'] > 1
    if shortening:
        assert down_steps > 0
    else:
        assert abs(bb.read('actual')[0] - origin[0]) > 3.
    assert not any(name == 'tooltip_state' and row['phase'] == 'limit' for name, row in ctx.events.rows)
    finish = SaveCompensation(ctx)
    finish._blackboard = bb
    finish.perform()
    assert bb.read('reply_func') == 130
    assert session['delta'] == pytest.approx([0, 0, -shortening], abs=.01)
    offset = load_tools(root / 'tools.yaml')['tools']['tool1']['offset_xyz']
    assert offset == pytest.approx([1, 2, 3 - shortening], abs=.01)


@pytest.mark.parametrize('z,correction', [(-33.891, -8.3), (-.1, .2)])
def test_required_z_outside_range_returns_131_without_a_move(rig, z, correction):
    ctx, _ = rig
    ctx.config = replace(ctx.config, tool_calibration=replace(ctx.config.tool_calibration, station_z_max_mm=0.0))
    bb, cameras = setup(rig, p0=(-10.795, 222.959, z), offset=(0, 0, -correction),
                        jacobians=STATION_J, mock_target_v=680, target_v=682.49581699346, ref_v=845)
    assert capture(ctx, bb, cameras) == Status.SUCCESS
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.FAILURE
    failed = CalibrationFailed(ctx); failed._blackboard = bb; failed.perform()
    assert bb.read('reply_func') == 131 and bb.read('reply_coordinates') == {}
    assert bb.read('reply_diagnostic')['what'] == '针尖安装位置导致 Z 超出换针对刀范围 -42~0，请重新安装针尖'
    assert not any(name == 'tooltip_offset' for name, _ in ctx.events.rows)


def test_address_contract_unchanged():
    from nest_clear.comm import load_contract
    contract = load_contract(ROOT/'config/plc_contract.yaml')
    assert [contract[f'calibration1_{axis}'].address for axis in 'xyz'] == [40948,40950,40952]
    assert [contract[f'calibration2_{axis}'].address for axis in 'xyz'] == [40954,40956,40958]

def test_130_drift_is_recorded_and_saves_optical_alignment(rig):
    ctx, root = rig; bb,cameras = setup(rig, offset=(-.2,0,0))
    assert frame(ctx, bb, cameras).start_status == Status.SUCCESS
    bb.write('actual',bb.read('reply_coordinates')['calibration1_xyz'],'test')
    assert frame(ctx, bb, cameras).start_status == Status.SUCCESS
    # 130 记录实时偏差，补偿仍来自图像已确认的对准位置。
    bb.write('tooltip_final',(15.,20.,30.),'test')
    exp = bb.read('actual')
    bb.write('actual',(exp[0]+0.3, exp[1], exp[2]),'test')
    finish = SaveCompensation(ctx); finish._blackboard = bb
    finish.perform()
    assert bb.read('reply_func') == 130
    assert load_tools(root/'tools.yaml')['tools']['tool1']['offset_xyz'] == pytest.approx([1.2, 2, 3], abs=.01)
    consistency = next(row for name, row in ctx.events.rows if name == 'tooltip_consistency')
    assert consistency['ok'] is False and consistency['diffs'][0] == pytest.approx(.3)

def test_fixed_side_z_disagreement_converges_and_saves_front_z(rig):
    ctx, root = rig
    ctx.config = replace(ctx.config, tool_calibration=replace(ctx.config.tool_calibration, station_z_max_mm=0.0))
    p0 = (-11.308, 223.739, -34.425)
    offset = (.20, -.30, .80)
    bb, cameras = setup(rig, p0=p0, offset=offset, jacobians=STATION_J,
                        target_v=242.49581699346, ref_v=445)
    cameras['side'].config['tip_offset'] = (*offset[:2], offset[2] + .15)
    check = CheckPosition(ctx, False)
    check._blackboard = bb
    for _ in range(10):
        node = frame(ctx, bb, cameras)
        if node.aligned:
            break
        assert node.start_status == Status.SUCCESS
        bb.write('actual', bb.read('reply_coordinates')['calibration1_xyz'], 'test')
        check.perform()
    else:
        pytest.fail('固定 Z 分歧时未收敛')

    assert bb.read('reply_func') == 111
    session = bb.read('tooltip_session')
    assert session['auto_confirmed']
    assert all(row['z_disagreement_mm'] == pytest.approx(.15, abs=.01) for row in session['rounds'])
    assert not any(name == 'tooltip_state' and row['phase'] in ('limit', 'clicking') for name, row in ctx.events.rows)
    finish = SaveCompensation(ctx)
    finish._blackboard = bb
    finish.perform()
    assert load_tools(root / 'tools.yaml')['tools']['tool1']['offset_xyz'] == pytest.approx(
        np.asarray([1., 2., 3.]) - offset, abs=.01)
    record = json.loads((ctx.events.run_directory / 'tooltip/1/session_record.json').read_text())
    assert record['rounds'][-1]['z_disagreement_mm'] == pytest.approx(.15, abs=.01)


@pytest.mark.parametrize(('run', 'name', 'task'), [
    (3, '004720_20334', 243),
    (4, '011235_22130', 257),
])
def test_t122_field_first_step(rig, run, name, task):
    from nest_clear.tooloffset.ref_tip_side import RefTipSideDetector, station_ref_config

    ctx, root = rig
    field = Path('/home/shuow/nest-clear-field')
    runs = field / f'20261201_change{run}' / 'runs'
    directory = runs / '2026-12-01' / name
    if not directory.is_dir():
        pytest.skip('现场回放数据未安装')
    baseline_file = field / '20261201_change4/config/calibration/tool2_baseline.yaml'
    save_baseline(with_chain(load_baseline(baseline_file), 2), root / baseline_file.name, tool=2, source="test")
    cfg = replace(ctx.config.tool_calibration, station_z_max_mm=0.0)
    ctx.config = replace(ctx.config, tool_calibration=cfg)
    rows = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
    events = {row['event']: row for row in rows if row.get('task_id') == task}
    observed = events['tooltip_detect']
    actual = events['tooltip_arrival']['actual']
    bb = Board(request_func=110, plc_tool_id=2, task_id=task, mode=Mode.IDLE, actual=actual)
    for node in (StartCalibration(ctx), CheckPosition(ctx, True)):
        node._blackboard = bb
        node.perform()
    session = bb.read('tooltip_session')
    session['images'].append(observed['images'])
    ref = RefTipSideDetector(station_ref_config(ctx.config))
    ref_points = {}
    for view, name in observed['images']['raw'].items():
        image = cv2.imread(str(runs / name), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        ref_points[view] = ref.detect(image).point_uv
    bb.write('tooltip_points', observed['pixels'], 'test')
    bb.write('tooltip_focus', observed['focus'], 'test')
    bb.write('tooltip_ref_points', ref_points, 'test')
    node = ConfirmCalibration(ctx)
    node._blackboard = bb
    assert node.on_start() == Status.SUCCESS, bb.read('error')
    row = session['rounds'][-1]
    assert row['residuals_mm']['side'] == pytest.approx(observed['residuals_mm']['side'], abs=.001)
    assert row['automatic']
    assert bb.read('reply_func') == 110
    assert bb.read('reply_coordinates')['calibration2_xyz'] == pytest.approx(np.asarray(actual) + [-.5, .5, 0])
    assert not any(name == 'tooltip_state' and row['phase'] == 'limit' for name, row in ctx.events.rows)
