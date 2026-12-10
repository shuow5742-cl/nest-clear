"""Calibration-chain interlocks through the work, tool-change and calibration entry points."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from calibration_fixtures import seed_chain, write_camera
from nest_clear import calibration_chain
from flow_fixtures import legacy_picking_config
from nest_clear.config import load_config
from nest_clear.film_mode import write_mode
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.leaves import PrepareError
from nest_clear.flow.picking import FinishCapture, WorkRequest
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.store import evaluate, evaluate_z, read, save
from nest_clear.tooltip.store import load_baseline, load_tools, save_baseline, save_tools
from nest_clear.tooloffset.store import _read, save_confirmed
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import load_calibration
from test_hair_integration import Board, Events
from test_tooloffset_flow import rig as offset_rig
from test_baseline_ui_session import rig as manual_rig, cmd
from test_auto_baseline import plc_loop, run_plc_search


TARGET = (130., 70., 0.)


@pytest.fixture
def chain(offset_rig):
    directory = offset_rig.root / 'calibration'
    seed_chain(directory, directory / 'camera.yaml', offset_rig.cfg.tools)
    return SimpleNamespace(rig=offset_rig, dir=directory, camera=directory / 'camera.yaml',
                           tools=directory / 'tools.yaml', offsets=directory / 'tool_offset.yaml',
                           picks=directory / 'pick_compensation.yaml', cfg=offset_rig.cfg)


def state(chain, tool=1):
    return calibration_chain.inspect(chain.cfg, chain.camera)[tool]


def reply(node, board, events):
    node._blackboard = board
    if node.on_start().name == 'FAILURE':
        failure = PrepareError(events)
        failure._blackboard = board
        failure.perform()
    return board.read('reply_func'), board.read('reply_diagnostic')


def work(chain, film=False):
    cfg = replace(chain.cfg, record_directory=str(chain.rig.root))
    if not film:
        cfg = legacy_picking_config(cfg)
    write_mode(chain.rig.root, film)
    events = Events()
    ctx = FlowContext(None, cfg, [(130., 70., -5.)], RequestTracker(0), events, load_calibration(chain.camera))
    board = Board(work_cycle=None, request_func=1, task_id=1, next_index=0, raw_path=None)
    code, diag = reply(WorkRequest(ctx), board, events)
    return code, diag, board.read('work_cycle'), events


def calibrate_offset(chain, tool, xy):
    result = dict(offset_xy_mm=list(xy), camera_calibration_sha256=calibration_chain.camera_digest(chain.camera))
    return save_confirmed(chain.offsets, chain.tools, tool, result,
                          tool_change_tol_mm=chain.cfg.calibration_chain.tool_change_tol_mm)


def save_pick(chain, tool):
    current = state(chain, tool)
    save(chain.picks, tool, dict(type='constant', constant_xy=[.1, -.2],
                                z_type='constant', z_mm=-8., z_ref=current.offset_xyz[2], **current.references))


def test_valid_chain_opens_and_preserves_old_coordinate_formula(chain):
    save_pick(chain, 1)
    save_tools(chain.tools, 1, (.25, -.125, .5), source='换针对刀')
    code, _, cycle, _ = work(chain)
    assert code == 1
    expected = []
    for tool in (1, 2):
        offset = state(chain, tool).offset_xyz
        result = read(chain.picks)[f'tool{tool}']
        dx, dy = evaluate(result, TARGET[:2])
        z = evaluate_z(result, TARGET[:2]) + (offset[2] - result['z_ref'])
        expected.append((TARGET[0] + offset[0] + dx, TARGET[1] + offset[1] + dy,
                         (z - offset[2]) + offset[2]))
    assert cycle._pick_coords(TARGET) == tuple(expected)


def test_camera_change_blocks_150_and_tray_until_both_pick_calibrations_redone(chain):
    chain.camera.write_bytes(chain.camera.read_bytes() + b'\n# new camera calibration\n')
    assert work(chain)[0] == 999
    assert '相机标定已更新，需重做工具偏移标定' in work(chain)[1]['what']
    assert chain.rig.request(1, 150)[0] == 999
    assert '重做工具偏移标定' in chain.rig.plc.diagnostic['what']
    for tool in (1, 2):
        before = state(chain, tool)
        assert before.baseline_reason is None
        calibrate_offset(chain, tool, (.02, 0.))
        after = state(chain, tool)
        assert after.offset_reason is None
        assert after.baseline.baseline_chain_id == before.baseline.baseline_chain_id
        assert after.pick_reason
    assert work(chain)[0] == 999
    for tool in (1, 2):
        save_pick(chain, tool)
    assert work(chain)[0] == 1


def test_small_recheck_preserves_tools_bytes_and_downstream(chain):
    old = state(chain)
    original = chain.tools.read_bytes()
    _, backup, _ = calibrate_offset(chain, 1, (.03, .04))
    assert backup is None and chain.tools.read_bytes() == original
    entry = _read(chain.offsets)['tool1']
    assert entry['lineage_id'] == old.offset_lineage
    assert entry['verification']['difference_mm'] == .05
    assert entry['verification']['measured_offset_xy_mm'] == [.03, .04]
    assert state(chain).baseline.baseline_chain_id == old.baseline.baseline_chain_id
    assert state(chain).first_issue is None
    assert list((chain.dir / 'history').glob('tool_offset_*.yaml'))


def test_large_recheck_blocks_tool_change_and_old_baseline_cannot_overwrite_xy(chain):
    old = state(chain)
    _, backup, xyz = calibrate_offset(chain, 1, (.04, .04))
    assert backup and xyz == (.04, .04, 0.)
    after = state(chain)
    assert after.offset_lineage != old.offset_lineage and after.baseline_reason and after.pick_reason
    before_change = chain.tools.read_bytes()
    assert chain.rig.request(1, 100, 2)[0] == 999
    assert '需重做对刀基准' in chain.rig.plc.diagnostic['what']
    assert chain.tools.read_bytes() == before_change
    assert work(chain)[0] == 999
    offset, lineage, new_chain = calibration_chain.prepare_baseline(chain.cfg, chain.camera, 1, (0., 0., 0.))
    assert new_chain != old.baseline.baseline_chain_id
    baseline = replace(old.baseline, offset_xyz=offset, tool_offset_lineage_id=lineage, baseline_chain_id=new_chain)
    save_baseline(baseline, chain.dir / 'tool1_baseline.yaml', tool=1, source='test')
    assert work(chain)[0] == 999
    save_pick(chain, 1)
    assert work(chain)[0] == 1


def test_manual_baseline_inherits_chain_after_compensation_and_refuses_uncompensated_needle(manual_rig):
    session, _, plc, directory, events = manual_rig
    cmd(session, 'baseline_measure', 'success')
    cmd(session, 'baseline_save', 'confirm')
    cmd(session, 'baseline_confirm', 'saved', {'accept': True})
    path = directory / 'tool1_baseline.yaml'
    original = load_baseline(path)
    ids = calibration_chain.inspect(session.config, session.calibration_path)[1].references
    save(directory / 'pick_compensation.yaml', 1, dict(
        type='constant', constant_xy=[0., 0.], z_type='constant', z_mm=-5., z_ref=3., **ids))
    new_p0 = (1., 2., 3.2)
    save_tools(directory / 'tools.yaml', 1, (1., 2., 3.2), source='换针对刀')
    session.candidate['p0'] = new_p0
    session._save()
    assert load_baseline(path).baseline_chain_id == original.baseline_chain_id
    assert calibration_chain.inspect(session.config, session.calibration_path)[1].pick_reason is None
    before = path.read_bytes()
    session.candidate['p0'] = (1., 2., 3.4)
    session.phase = 'success'
    cmd(session, 'baseline_save', 'confirm')
    cmd(session, 'baseline_confirm', 'fail', {'accept': True})
    assert '检测到换针后未做换针对刀' in session.message
    assert any(name == 'baseline_error' for name, _ in events.rows)
    assert path.read_bytes() == before


def test_auto_baseline_self_check_replies_999(plc_loop):
    request, _, _, _, events, config = plc_loop
    point = run_plc_search(plc_loop, 1)
    assert request(130, point) == 130
    path = config.tool_calibration.directory
    baseline_path = Path(path) / 'tool1_baseline.yaml'
    before = baseline_path.read_bytes()
    save_tools(Path(path) / 'tools.yaml', 1, (0., 0., .2), source='模拟针位置与当前补偿不一致')
    point = run_plc_search(plc_loop, 1)
    assert request(130, point) == 999
    assert '检测到换针后未做换针对刀' in events.status.data['auto_baseline']['message']
    assert baseline_path.read_bytes() == before


@pytest.mark.parametrize('film', [False, True])
def test_missing_z_refuses_open_and_direct_coordinates(chain, film):
    assert (opened := work(chain, film))[0] == 1
    result = read(chain.picks)['tool2']
    save(chain.picks, 2, {k: v for k, v in result.items() if k != 'z_type'})
    code, diag, cycle, events = work(chain, film)
    assert code == 999 and cycle is None
    assert '工具2' in diag['what'] and '下针 Z 标定' in diag['what']
    assert any(name == 'warning' and '工具2' in fields['reason'] for name, fields in events.rows)
    with pytest.raises(GuardError, match='下针 Z 标定'):
        opened[2]._pick_coords(TARGET)


@pytest.mark.parametrize('film', [False, True])
def test_runtime_tools_damage_refuses_coordinates(chain, film):
    code, _, cycle, events = work(chain, film)
    assert code == 1
    pose = (*TARGET[:2], -5.)
    observation = SimpleNamespace(target=SimpleNamespace(xyz=TARGET), identity=TARGET,
                                  area=1., status='eligible', reason=None, film_label='T02')
    cycle.on_coarse(pose, [observation])
    chain.tools.write_text('tools: [')
    with pytest.raises(GuardError, match='tools.yaml'):
        cycle._pick_coords(TARGET)
    ctx = FlowContext(None, chain.cfg, [], RequestTracker(0), events, load_calibration(chain.camera))
    board = Board(work_cycle=cycle, work_action='fine', request_func=20, task_id=2, next_index=1,
                  actual=pose, raw_path=None, detection={'fine_result': FineResult('ok', target_xyz=TARGET)})
    code, diag = reply(FinishCapture(ctx), board, events)
    assert code == 999 and 'tools.yaml' in diag['what']
    assert board.read('reply_coordinates') == {}


def test_old_files_are_invalid(chain):
    results = _read(chain.offsets)
    results['tool1'].pop('lineage_id')
    chain.offsets.write_text(yaml.safe_dump(results))
    assert state(chain).offset_reason
    assert state(chain).baseline_reason
    assert state(chain).pick_reason
    assert work(chain)[0] == 999


@pytest.mark.parametrize(('tolerance', 'changed'), [(.02, True), (.1, False)])
def test_configured_tolerance_controls_recheck(chain, tolerance, changed, tmp_path):
    source = Path('config/nest_clear.yaml').read_text().replace('tool_change_tol_mm: 0.05', f'tool_change_tol_mm: {tolerance}')
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(source)
    chain.cfg = replace(chain.cfg, calibration_chain=load_config(config_path, require_tools=False).calibration_chain)
    before = state(chain)
    new_p0 = (.06, 0., 0.)
    if changed:
        with pytest.raises(GuardError, match='检测到换针'):
            calibration_chain.prepare_baseline(chain.cfg, chain.camera, 1, new_p0)
    else:
        _, _, new_chain = calibration_chain.prepare_baseline(chain.cfg, chain.camera, 1, new_p0)
        assert new_chain == before.baseline.baseline_chain_id
    old = state(chain).offset_lineage
    calibrate_offset(chain, 1, (.06, 0.))
    assert (state(chain).offset_lineage != old) == changed



def test_identical_camera_recalibration_changes_digest(chain):
    from nest_clear.camcal import CalibResult, save_calibration

    result = CalibResult(load_calibration(chain.camera), {})
    save_calibration(result, chain.camera, chain.dir / 'history')
    for tool in (1, 2):
        calibrate_offset(chain, tool, (0., 0.))
        save_pick(chain, tool)
    before = calibration_chain.camera_digest(chain.camera)
    assert work(chain)[0] == 1
    save_calibration(result, chain.camera, chain.dir / 'history')
    assert calibration_chain.camera_digest(chain.camera) != before
    assert work(chain)[0] == 999


def test_interrupted_xy_publication_leaves_90_invalid(chain, monkeypatch):
    import nest_clear.tooloffset.store as store

    save_result = store.save_result

    def fail_publication(path, tool, result):
        if not result.get('pending_tools_write'):
            raise OSError('模拟 XY 已写、谱系尚未发布时中断')
        return save_result(path, tool, result)

    with monkeypatch.context() as patch:
        patch.setattr(store, 'save_result', fail_publication)
        with pytest.raises(OSError):
            calibrate_offset(chain, 1, (.1, 0.))
    assert load_tools(chain.tools)['tools']['tool1']['offset_xyz'][:2] == [.1, 0.]
    assert state(chain).offset_lineage is None
    assert work(chain)[0] == 999
    calibrate_offset(chain, 1, (.1, 0.))
    assert state(chain).offset_reason is None
    assert state(chain).baseline_reason is not None


def test_legacy_z_is_not_reused_after_camera_recalibration(chain):
    old = read(chain.picks)['tool1']
    chain.camera.write_bytes(chain.camera.read_bytes() + b'\n# new geometry\n')
    for tool in (1, 2):
        calibrate_offset(chain, tool, (0., 0.))
    new = {**old, **state(chain).references, 'sheet': 'v3', 'z_type': 'plane',
           'z_plane': {'a': 0., 'b': 0., 'c': -8.}}
    save(chain.picks, 1, new)
    save_pick(chain, 2)
    assert 'legacy_pick_z' not in read(chain.picks)['tool1']
    assert work(chain)[0] == 1
    chain.cfg = replace(chain.cfg, pick_accuracy={**chain.cfg.pick_accuracy, 'use_for_pick_z': False})
    assert work(chain)[0] == 999
    assert '下针 Z 标定' in work(chain)[1]['what']
