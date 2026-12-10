from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flow_fixtures import legacy_picking_config
from nest_clear.config import load_config
from nest_clear.film_mode import write_mode
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.picking import WorkRequest
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.layout import v3_nominal_targets
from nest_clear.pickaccuracy.session import Session
from nest_clear.pickaccuracy.store import evaluate, evaluate_z, read, save
from nest_clear.tooloffset.commands import send
from nest_clear.tooloffset.detection import detect
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import Calibration
from test_hair_integration import Board, Events
from test_tooloffset_flow import Camera, PLC, pick_accuracy_rig as rig


CAL = Calibration(np.array([[2000., 0, 2000], [0, 2000., 1500], [0, 0, 1]]),
                  np.zeros(5), np.diag([1., -1., -1.]), np.zeros(3), -105.)


def make_session(**config):
    cfg = {'sheet': 'v3', **config}
    engine = Session(CAL, (130., 70., -5.), ((0, 260), (-60, 200), (-15, 0)),
                     cfg, 1, ((0, 0, 0), (0, 0, 0)), 4.)
    engine.image_size = (4000, 3000)
    engine.predicted = {i: p + [130, 70] for i, p in engine.nominal.items()}
    return engine


def test_layout_and_v2_configuration(tmp_path):
    cfg = load_config('config/nest_clear.yaml')
    assert cfg.pick_accuracy['sheet'] == 'v6'
    assert cfg.pick_accuracy['sheet_long_axis'] == 'y'
    assert cfg.pick_accuracy['use_for_pick_z'] is True
    assert cfg.pick_accuracy['calib_tool_z_mm'] == -5.
    nominal = v3_nominal_targets('x')
    assert list(nominal) == list(range(1, 73))
    grid = np.array(list(nominal.values())).reshape(6, 12, 2)
    np.testing.assert_array_equal(np.diff(grid[:, :, 0], axis=1), 20)
    np.testing.assert_array_equal(np.diff(grid[:, :, 1], axis=0), -20)
    assert nominal[1].tolist() == [-110., 50.]
    assert nominal[72].tolist() == [110., -50.]
    vertical = v3_nominal_targets()
    assert vertical[1].tolist() == [-50., -110.]
    assert vertical[72].tolist() == [50., 110.]
    np.testing.assert_array_equal(list(vertical.values()), np.column_stack((-grid[..., 1].ravel(), grid[..., 0].ravel())))
    source = Path('config/nest_clear.yaml')
    legacy_cfg = tmp_path / 'legacy.yaml'
    legacy_cfg.write_text(source.read_text().replace('sheet: v6', 'sheet: v2'), encoding='utf-8')
    v2 = make_session(**load_config(legacy_cfg).pick_accuracy)
    assert not v2.is_v3 and list(v2.nominal) == list(range(32))
    legacy_cfg.write_text(source.read_text().replace('sheet: v6', 'sheet: v3').replace('sheet_long_axis: y', 'sheet_long_axis: x'), encoding='utf-8')
    horizontal = make_session(**load_config(legacy_cfg).pick_accuracy)
    np.testing.assert_array_equal(list(horizontal.nominal.values()), list(nominal.values()))
    legacy_cfg.write_text(source.read_text().replace('sheet_long_axis: y', 'sheet_long_axis: z'), encoding='utf-8')
    with pytest.raises(GuardError, match='sheet_long_axis'):
        load_config(legacy_cfg)


@pytest.mark.parametrize('configured_axis,paper_angle', [('x', 0), ('y', np.pi / 2), ('x', np.pi / 2)])
def test_detector_registers_paper_orientation_and_predicts_unseen_targets(configured_axis, paper_angle):
    engine = make_session(sheet_long_axis=configured_axis, paper_thickness_mm=0.)
    camera = Camera(PLC())
    camera.sheet, camera.angle, camera.scale = 'v3', paper_angle, 1.
    image, _ = camera.execute({})
    detected = detect(image, sheet='v3')
    assert 2 < len(detected) < 72
    assert engine.image(detected, camera.plc.actual, (image.shape[1], image.shape[0])) == 'continue'
    rotation = np.array([[np.cos(paper_angle), -np.sin(paper_angle)],
                         [np.sin(paper_angle), np.cos(paper_angle)]])
    assert len(engine.predicted) == 72
    for i in range(1, 73):
        row, col = divmod(i - 1, 12)
        expected = [130., 70.] + rotation @ np.array([-110. + 20*col, 50. - 20*row])
        assert np.linalg.norm(engine.predicted[i] - expected) < .05


@pytest.mark.parametrize('vary_xy,vary_z', [(False, False), (True, False), (False, True), (True, True)])
def test_rounds_xy_decision_and_z_plane(vary_xy, vary_z, tmp_path):
    engine = make_session(paper_thickness_mm=.13)
    status = engine._move_next()
    checkpoints = []
    order = []
    while status == 'continue':
        progress = engine.progress()
        checkpoint = (progress['measured_count'], progress['planned_count'])
        if not checkpoints or checkpoint[1] != checkpoints[-1][1]:
            checkpoints.append(checkpoint)
        i = engine.current
        order.append(i)
        x, y = engine.predicted[i]
        engine.measured[i] = engine.predicted[i]
        engine.sent = (x, y, -5.)
        engine.phase = 'tool'
        # +Z 向上。针尖距纸面 0.1 mm 时比同间隙的玻璃基准高一个纸厚。
        # 模拟 PLC 读数为玻璃平面加纸厚，结果必须扣除 .13，而不是再加 .13。
        glass_z = .003*x - .002*y - 8.0
        if vary_z and i == 14:
            glass_z += .16
        dx = .002*x if vary_xy else .03
        status = engine.add_sample((x + dx, y - .01, glass_z + .13), z_jitter_mm=.002)
        assert engine.samples[-1]['pick_z_mm'] == pytest.approx(glass_z)
        assert engine.samples[-1]['actual_xyz_mm'][2] == pytest.approx(glass_z + .13)
    assert status == 'confirm', engine.failure
    assert order[:5] == [14, 23, 50, 59, 30]
    assert len(order) == len(set(order))
    if vary_xy or vary_z:
        assert order[5:9] == [18, 26, 35, 54]
        assert checkpoints == [(0, 5), (5, 9), (9, 15), (15, 28), (28, 72)]
        assert set(order) == set(range(1, 73))
    else:
        assert checkpoints == [(0, 5)]
    result = engine.result()
    assert result['decision']['fixed'] is not vary_xy
    assert result['type'] == ('table' if vary_xy else 'constant')
    assert evaluate(result, (130, 70)) == pytest.approx((.26 if vary_xy else .03, -.01))
    assert result['z_decision']['planar'] is not vary_z
    path = tmp_path / 'pick_compensation.yaml'
    save(path, 1, result)
    result = read(path)['tool1']
    if vary_z:
        assert result['z_type'] == 'table'
        assert result['z_decision']['max_resid_mm'] > .02
        assert result['z_decision']['loo_mm'] > .04
        assert len(result['z_nodes']) == 72
        x, y = engine.predicted[14]
        assert evaluate_z(result, (x, y)) == pytest.approx(.003*x - .002*y - 8 + .16)
        assert evaluate_z(result, (130, 70)) == pytest.approx(-7.75)
        assert evaluate_z(result, (1000, 1000)) == pytest.approx(.003*180 - .002*180 - 8)
    else:
        assert result['z_type'] == 'plane'
        assert result['z_plane'] == pytest.approx({'a': .003, 'b': -.002, 'c': -8})
        assert result['z_decision']['max_resid_mm'] < .02
        assert result['z_decision']['loo_mm'] < .04


def test_z_loo_can_reject_a_fit_below_residual_limit():
    engine = make_session(z_plane_max_resid_mm=.02, z_plane_loo_mm=.03)
    rows = [
        {'target_xy_mm': [x, y], 'pick_z_mm': -8. + (.031 if i == 0 else 0)}
        for i, (x, y) in enumerate([(-90, 30), (90, 30), (-90, -30), (90, -30), (-10, 10)])
    ]
    decision = engine._classify_v3_z(rows)['z_decision']
    assert decision['max_resid_mm'] < .02
    assert decision['loo_mm'] > .03
    assert not decision['planar']


def test_v3_reports_unreachable_required_points():
    engine = make_session()
    engine.travel = ((80, 180), (-10, 150), (-15, 0))
    engine.offsets = ((29.43, 24.16, 0), (29.94, -25.40, 0))
    assert engine._move_next() == 'failed'
    assert '目标不可达' in engine.failure
    assert {s['target'] for s in engine.skipped} == {'T14', 'T23', 'T50', 'T59'}


def test_paper_correction_respects_z_travel_without_committing_xy():
    engine = make_session()
    assert engine._move_next() == 'continue'
    point = engine.predicted[engine.current]
    engine.measured[engine.current] = point
    engine.sent = (*point, -5.)
    engine.phase = 'tool'
    with pytest.raises(GuardError, match='换算 Z'):
        engine.add_sample((*point, -14.95))
    assert engine.samples == []
    assert engine.phase == 'tool'


@pytest.mark.parametrize('rig', ['v3'], indirect=True)
def test_plc_v3_one_click_reads_stable_xyz_and_saves(rig):
    rig.plc.request = (1, 150, 1)
    state = rig.events.status.data['pickacc']
    rig.until(lambda: 1 in rig.plc.replies)
    task = 1
    rig.plc.actual = rig.plc.replies[task][1]['scan_xyz']
    for i in range(5):
        while True:
            task += 1
            code, coords = rig.request(task, 155)
            if code == 155:
                break
            assert code == 150, state
            rig.plc.actual = coords['scan_xyz']
        x, y, z = coords['pick1_xyz']
        assert z == -5.
        rig.plc.actual = (x + .02, y - .01, -8.0)
        task += 1
        rig.plc.request = (task, 156, 1)
        rig.until(lambda: state.get('phase') == 'tool_in_place')
        if i == 0:
            assert '0.05 mm 塞尺刚好塞不进去，再按【计算补偿】' in state['message']
            rig.plc.jitter_axes = (0, 1)
            rig.plc.jitter = .1
            send(rig.root, 'pickacc_calculate')
            rig.until(lambda: '三轴坐标未停稳' in state.get('message', ''))
            assert not state['samples'] and task not in rig.plc.replies
            rig.plc.jitter = 0.
        send(rig.root, 'pickacc_calculate')
        rig.until(lambda: task in rig.plc.replies or state.get('phase') == 'confirm')
        if i < 4:
            assert rig.plc.replies[task][0] == 156
            task += 1
            code, coords = rig.request(task, 150)
            assert code == 150
            rig.plc.actual = coords['scan_xyz']
    assert state['phase'] == 'confirm'
    assert state['measured_count'] == 5 and state['next_target'] is None
    send(rig.root, 'pickacc_confirm', {'accept': True})
    rig.until(lambda: task in rig.plc.replies)
    assert rig.plc.replies[task][0] == 151
    result = read(rig.root / 'calibration' / 'pick_compensation.yaml')['tool1']
    assert result['constant_xy'] == pytest.approx([.02, -.01])
    assert evaluate_z(result, (130, 70)) == pytest.approx(-8.043)
    assert all(s['actual_xyz_mm'][2] == -8 for s in result['samples'])


@pytest.mark.parametrize('film_mode', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
def test_production_z_switch_and_legacy_selection(tmp_path, enabled, film_mode, legacy):
    from calibration_fixtures import references, seed_chain, seed_pick, write_camera
    from nest_clear.guard import GuardError

    cam_path = write_camera(tmp_path / 'camera.yaml')
    ids = references(cam_path, 1)
    path = tmp_path / 'pick_compensation.yaml'
    legacy_z = -7.3
    if legacy:
        save(path, 1, {'type': 'constant', 'constant_xy': [.02, -.01], 'z_type': 'constant',
                       'z_mm': legacy_z, 'z_ref': .45, **ids})
    save(path, 1, {'type': 'constant', 'constant_xy': [.02, -.01], 'sheet': 'v3',
                   'z_type': 'plane', 'z_plane': {'a': .03, 'b': .01, 'c': -9.}, 'z_ref': .45, **ids})
    cfg = load_config('config/nest_clear.yaml')
    if not film_mode:
        cfg = legacy_picking_config(cfg)
    cfg = replace(cfg, record_directory=str(tmp_path), travel=((-100., 100.),) * 3,
                  tools=((1., 2., .5), (4., 5., -.4)),
                  pick_accuracy={**cfg.pick_accuracy, 'use_for_pick_z': enabled},
                  tool_calibration=replace(cfg.tool_calibration, directory=str(tmp_path)))
    cfg = replace(cfg, vision=replace(cfg.vision, calibration=str(cam_path)))
    seed_chain(tmp_path, cam_path, cfg.tools, pick=False)
    seed_pick(tmp_path, cam_path, 2, cfg.tools[1], z=-6.)
    write_mode(tmp_path, film_mode)
    cal = Calibration(np.eye(3), np.zeros(5), np.eye(3), np.zeros(3), 10.)
    events = Events()
    ctx = FlowContext(None, cfg, [(0., 0., 0.)], RequestTracker(0), events, cal)
    bb = Board(work_cycle=None, request_func=1, task_id=1)
    req = WorkRequest(ctx)
    req._blackboard = bb
    if not enabled and not legacy:
        with pytest.raises(GuardError, match='工具1.*下针 Z 标定'):
            req.perform()
        return
    req.perform()
    cycle = bb.read('work_cycle')
    xyz = (5., 2., 0.)
    obs = SimpleNamespace(target=SimpleNamespace(xyz=xyz), identity=xyz, status='eligible', reason=None, area=1.)
    cycle.on_coarse((0., 0., 0.), [obs])
    reply = cycle.on_fine((0., 0., 0.), FineResult('ok', target_xyz=xyz))
    assert reply.tool1_xyz[:2] == pytest.approx((6.02, 3.99))
    if enabled:
        expected = .03*5 + .01*2 - 9. + (.5 - .45)
    else:
        expected = legacy_z + (.5 - .45)
    assert reply.tool1_xyz[2].hex() == (expected - .5 + .5).hex()
    expected2 = -6. + cfg.tools[1][2]
    assert reply.tool2_xyz[2].hex() == (expected2 - cfg.tools[1][2] + cfg.tools[1][2]).hex()
