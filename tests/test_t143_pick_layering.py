from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from nest_clear.film_mode import write_mode
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.pick_accuracy import existing, offset_digest
from nest_clear.flow.picking import WorkRequest
from nest_clear.pickaccuracy.store import evaluate, evaluate_z, read, save
from nest_clear.tooloffset.commands import send
from nest_clear.tooloffset.store import save_result
from nest_clear.tooltip.store import save_tools
from nest_clear.vision.fine import FineResult
from test_hair_integration import Board, Events
from test_t126_pick_accuracy_v3 import CAL
from test_tooloffset_flow import rig


OFFSET = (29.35, 24.03, -2.56)
DELTA = (0.2, -0.15, 1.0)
NEW_OFFSET = tuple(value + change for value, change in zip(OFFSET, DELTA))
COMP = (0.125, -0.0625)
TARGET = (130., 70., 0.)
PAPER_Z = -8.


def start_calibration(rig, task=1, tool=1):
    state = rig.events.status.data['pickacc']
    rig.plc.request = (task, 150, tool)
    rig.until(lambda: state.get('phase') == 'select')
    send(rig.root, 'pickacc_start')
    rig.until(lambda: task in rig.plc.replies)
    code, coords = rig.plc.replies[task]
    assert code == 150
    rig.plc.actual = coords['scan_xyz']
    return state


def move_to_sample(rig, task):
    while True:
        task += 1
        code, coords = rig.request(task, 155)
        if code == 155:
            return task, coords['calibration1_xyz']
        assert code == 150
        rig.plc.actual = coords['scan_xyz']


def calibrate(rig, offset):
    state = start_calibration(rig)
    task = 1
    engine = rig.batch.blackboard.read('pickaccuracy_session')['engine']
    assert engine.offsets[0] == offset
    for point in range(5):
        task, sent = move_to_sample(rig, task)
        target = engine.measured[engine.current]
        predicted = (target[0] + offset[0], target[1] + offset[1])
        assert sent[:2] == predicted
        rig.plc.actual = (predicted[0] + COMP[0], predicted[1] + COMP[1], PAPER_Z)
        task += 1
        rig.plc.request = (task, 156, 1)
        rig.until(lambda: state.get('phase') == 'tool_in_place')
        send(rig.root, 'pickacc_calculate')
        rig.until(lambda: task in rig.plc.replies or state.get('phase') == 'confirm')
        if point < 4:
            assert rig.plc.replies[task][0] == 156
            task += 1
            code, coords = rig.request(task, 150)
            assert code == 150
            rig.plc.actual = coords['scan_xyz']
    assert state['phase'] == 'confirm'
    assert state['candidate']['offset_ref_xyz'] == list(offset)
    assert state['candidate']['z_ref'] == offset[2]
    send(rig.root, 'pickacc_confirm', {'accept': True})
    rig.until(lambda: task in rig.plc.replies)
    assert rig.plc.replies[task][0] == 151
    return read(rig.root / 'calibration' / 'pick_compensation.yaml')['tool1']


def work_cycle(rig, film_mode):
    cfg = replace(rig.cfg, record_directory=str(rig.root))
    write_mode(rig.root, film_mode)
    request = WorkRequest(FlowContext(None, cfg, [TARGET], RequestTracker(0), Events(), CAL))
    board = Board(work_cycle=None, request_func=1, task_id=1)
    request._blackboard = board
    request.perform()
    cycle = board.read('work_cycle')
    assert cycle.film_mode is film_mode
    return cycle


def pick_reply(cycle):
    observation = SimpleNamespace(target=SimpleNamespace(xyz=TARGET), identity=TARGET,
                                  status='eligible', reason=None, area=1.)
    pose = (*TARGET[:2], -5.)
    cycle.on_coarse(pose, [observation])
    reply = cycle.on_fine(pose, FineResult('ok', target_xyz=TARGET))
    assert reply.func_code == 3
    return reply.tool1_xyz


@pytest.mark.parametrize('rig', ['v3'], indirect=True)
def test_measured_xyz_layers_with_replacement_in_production_and_film(rig):
    tools_path = rig.root / 'calibration' / 'tools.yaml'
    save_tools(tools_path, 1, OFFSET, source='工具偏移标定')
    result = calibrate(rig, OFFSET)
    comp = evaluate(result, TARGET[:2])
    calibrated_z = evaluate_z(result, TARGET[:2])
    assert comp == pytest.approx(COMP, abs=1e-12)
    assert calibrated_z == pytest.approx(PAPER_Z - rig.cfg.pick_accuracy['paper_thickness_mm'])
    cycles = [work_cycle(rig, film_mode) for film_mode in (False, True)]

    save_tools(tools_path, 1, NEW_OFFSET, source='换针对刀')
    expected = (TARGET[0] + (OFFSET[0] + DELTA[0]) + comp[0],
                TARGET[1] + (OFFSET[1] + DELTA[1]) + comp[1],
                calibrated_z + DELTA[2])
    for cycle in cycles:
        assert tuple(value.hex() for value in pick_reply(cycle)) == tuple(value.hex() for value in expected)


@pytest.mark.parametrize('rig', ['v3'], indirect=True)
def test_calibration_uses_live_offsets_even_with_old_config(rig):
    object.__setattr__(rig.cfg, 'tools', (OFFSET, rig.cfg.tools[1]))
    save_tools(rig.root / 'calibration' / 'tools.yaml', 1, NEW_OFFSET, source='换针对刀')

    result = calibrate(rig, NEW_OFFSET)
    assert rig.cfg.tools[0] == OFFSET
    assert result['offset_ref_xyz'] == list(NEW_OFFSET)
    assert result['z_ref'] == NEW_OFFSET[2]
    assert result['constant_xy'] == pytest.approx(COMP, abs=1e-12)
    assert all(sample['residual_xy_mm'] == pytest.approx(COMP, abs=1e-12) for sample in result['samples'])


@pytest.mark.parametrize('rig', ['v3'], indirect=True)
@pytest.mark.parametrize('during_request', [False, True])
def test_calibration_requires_restart_after_tools_file_changes(rig, during_request):
    state = start_calibration(rig)
    task = 1
    if during_request:
        task, _ = move_to_sample(rig, task)
        task += 1
        rig.plc.request = (task, 156, 1)
        rig.until(lambda: state.get('phase') == 'tool_in_place')

    path = rig.root / 'calibration'
    save_tools(path / 'tools.yaml', 1, NEW_OFFSET, source='换针对刀')
    if not during_request:
        task += 1
        rig.plc.request = (task, 155, 1)
    rig.until(lambda: task in rig.plc.replies)

    assert rig.plc.replies[task][0] == (152 if during_request else 999)
    assert state['phase'] == 'failed'
    assert 'tools.yaml 已变更' in state['message']
    assert '重新开始工具1的挑取精度标定' in state['message']
    assert rig.batch.blackboard.read('pickaccuracy_session') is None
    assert not (path / 'pick_compensation.yaml').exists()


def test_needle_change_keeps_prior_but_recalibration_invalidates_it(rig):
    rig.cfg.pick_accuracy['sheet'] = 'v2'
    ctx = SimpleNamespace(config=rig.cfg)
    path = rig.root / 'calibration'
    offset_path = path / 'tool_offset.yaml'
    comp_path = path / 'pick_compensation.yaml'
    camera_digest = hashlib.sha256((path / 'camera.yaml').read_bytes()).hexdigest()
    offset_result = {'offset_xy_mm': list(OFFSET[:2]), 'saved_at': '90-first', 'baseline_stale': True}
    save_result(offset_path, 1, offset_result)
    result = {'type': 'constant', 'constant_xy': list(COMP),
              'tool_offset_xy': list(OFFSET[:2]), 'offset_ref_xyz': list(OFFSET),
              'tool_offset_result_sha256': offset_digest(ctx, 1),
              'camera_calibration_sha256': camera_digest}
    save(comp_path, 1, result)

    save_tools(path / 'tools.yaml', 1, NEW_OFFSET, source='换针对刀')
    object.__setattr__(rig.cfg, 'tools', (NEW_OFFSET, rig.cfg.tools[1]))
    assert existing(ctx, comp_path, camera_digest)['tool1']['stale'] is False
    assert existing(ctx, comp_path, 'camera-recalibrated')['tool1']['stale'] is True

    save_result(offset_path, 1, {**offset_result, 'baseline_stale': False})
    assert existing(ctx, comp_path, camera_digest)['tool1']['stale'] is False
    old_digest = hashlib.sha256(json.dumps(offset_result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    save(comp_path, 1, {**result, 'tool_offset_result_sha256': old_digest})
    assert existing(ctx, comp_path, camera_digest)['tool1']['stale'] is False
    start_calibration(rig, tool=2)
    assert rig.batch.blackboard.read('pickaccuracy_session')['engine'].simple
    send(rig.root, 'abort')
    rig.until(lambda: rig.batch.blackboard.read('pickaccuracy_session') is None)

    save_result(offset_path, 1, {**offset_result, 'saved_at': '90-second'})
    assert existing(ctx, comp_path, camera_digest)['tool1']['stale'] is True
    start_calibration(rig, task=2, tool=2)
    assert not rig.batch.blackboard.read('pickaccuracy_session')['engine'].simple


def test_legacy_xy_fallback_uses_reference_when_available(tmp_path):
    ctx = SimpleNamespace(config=SimpleNamespace(tools=(NEW_OFFSET, OFFSET)))
    path = tmp_path / 'pick_compensation.yaml'
    result = {'type': 'constant', 'constant_xy': list(COMP),
              'tool_offset_xy': list(OFFSET[:2]), 'camera_calibration_sha256': 'camera'}
    save(path, 1, result)
    assert existing(ctx, path, 'camera')['tool1']['stale'] is True
    save(path, 1, {**result, 'offset_ref_xyz': list(OFFSET)})
    assert existing(ctx, path, 'camera')['tool1']['stale'] is False
