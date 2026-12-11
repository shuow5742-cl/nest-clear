from dataclasses import replace
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from calibration_fixtures import references, seed_chain, seed_pick, write_camera
from flow_fixtures import legacy_picking_config
from nest_clear.calibration_chain import selected_pick_z
from nest_clear.config import load_config
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.picking import WorkRequest
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy import store as pick_store
from nest_clear.tooltip import store as tool_store
from nest_clear.vision.fine import FineResult, fine_camera_xy
from nest_clear.vision.geometry import Calibration
from test_hair_integration import Board, Events


POSE = (50., 50., -3.)
TARGET = (80., 50., 0.)


@pytest.fixture
def work(tmp_path):
    cfg = legacy_picking_config(load_config('config/nest_clear.yaml'))
    calibration = Calibration(np.eye(3), np.zeros(5), np.eye(3), np.zeros(3), 1)
    camera = write_camera(tmp_path / 'camera.yaml', calibration)
    cfg = replace(cfg, record_directory=str(tmp_path), travel=((0., 100.), (0., 100.), (-10., 0.)),
                  tools=((1., 2., 0.), (2., -2., 0.)),
                  vision=replace(cfg.vision, calibration=str(camera)),
                  tool_calibration=replace(cfg.tool_calibration, directory=str(tmp_path)))
    seed_chain(tmp_path, camera, cfg.tools)
    ctx = FlowContext(None, cfg, [POSE], RequestTracker(0), Events(), calibration)
    board = Board(work_cycle=None, request_func=1, task_id=1)
    request = WorkRequest(ctx)
    request._blackboard = board
    request.perform()
    return cfg, calibration, board.read('work_cycle')


def observation(xyz):
    return SimpleNamespace(target=SimpleNamespace(xyz=xyz), identity=xyz, status='eligible', reason=None, area=1.)


def replace_file(path, content):
    temporary = path.with_suffix('.new')
    temporary.write_text(content, encoding='utf-8')
    temporary.replace(path)


def count_parses(monkeypatch):
    comp = Mock(wraps=yaml.safe_load)
    tools = Mock(wraps=tool_store.load_tools)
    monkeypatch.setattr(yaml, 'safe_load', comp)
    monkeypatch.setattr(tool_store, 'load_tools', tools)
    return comp, tools


def test_coarse_parses_each_file_once_and_fine_pick_reads_again(work, monkeypatch):
    _, _, cycle = work
    comp, tools = count_parses(monkeypatch)
    observations = [observation((20. + i / 4, 50., 0.)) for i in range(200)]
    cycle.on_coarse(POSE, observations)
    assert all(obs.status == 'eligible' for obs in observations)
    assert (comp.call_count, tools.call_count) == (1, 1)

    target = cycle.current_target().target.xyz
    reply = cycle.on_fine(POSE, FineResult('ok', target_xyz=target))
    assert reply.func_code == 3
    assert (comp.call_count, tools.call_count) == (2, 2)


def test_atomic_replacement_of_either_file_refreshes_reachability(work, tmp_path):
    cfg, _, cycle = work
    cycle.on_coarse(POSE, [observation(TARGET)])
    assert cycle.can_reach(TARGET)

    camera = tmp_path / 'camera.yaml'
    seed_pick(tmp_path, camera, 1, cfg.tools[0], constant_xy=[30., 0.])
    assert not cycle.can_reach(TARGET)
    seed_pick(tmp_path, camera, 1, cfg.tools[0])
    assert cycle.can_reach(TARGET)

    tools_path = tmp_path / 'tools.yaml'
    tool_store.save_tools(tools_path, 2, (32., -2., 0.), source='测试换针')
    assert not cycle.can_reach(TARGET)
    tool_store.save_tools(tools_path, 2, cfg.tools[1], source='测试换针')
    assert cycle.can_reach(TARGET)


def test_replacement_during_read_is_seen_on_next_check(work, tmp_path, monkeypatch):
    _, _, cycle = work
    comp_path = tmp_path / 'pick_compensation.yaml'
    data = pick_store.read(comp_path)
    data['tool1']['constant_xy'] = [30., 0.]
    replacement = yaml.safe_dump(data)
    load = yaml.safe_load

    def load_and_replace(stream):
        parsed = load(stream)
        replace_file(comp_path, replacement)
        return parsed

    with monkeypatch.context() as patch:
        patch.setattr(yaml, 'safe_load', load_and_replace)
        cycle.on_coarse(POSE, [observation(TARGET)])
        assert cycle.current_target().target.xyz == TARGET
    assert not cycle.can_reach(TARGET)


def uncached_reachable(cfg, calibration, directory, target):
    def inside(xyz):
        return all(math.isfinite(value) and low + margin <= value <= high - margin
                   for value, (low, high), margin in zip(xyz, cfg.travel, (0.2, 0.2, 0.0)))

    if not inside(fine_camera_xy(target, POSE, calibration)):
        return False
    data = pick_store.read(directory / 'pick_compensation.yaml')
    for tool, offset in enumerate(tool_store.current_tools_offsets(cfg), 1):
        entry = data.get(f'tool{tool}')
        z_entry = selected_pick_z(entry, references(directory / 'camera.yaml', tool), cfg.pick_accuracy.get('use_for_pick_z', False))
        if z_entry is None:
            raise GuardError('PICK-Z-CALIBRATION', f'工具{tool}缺少当前标定链的下针 Z 标定',
                             '挑取坐标守卫', '请做挑取精度标定。')
        z = pick_store.resolve_pick_z(z_entry, target[:2], offset[2])
        dx, dy = pick_store.evaluate(entry, target[:2])
        if not inside((target[0] + offset[0] + dx, target[1] + offset[1] + dy, z)):
            return False
    return True


@pytest.mark.parametrize(('filename', 'bad_content', 'error'), [
    ('pick_compensation.yaml', '[broken', yaml.YAMLError),
    ('pick_compensation.yaml', '[1]', ValueError),
    ('pick_compensation.yaml', '{}', GuardError),
    ('pick_compensation.yaml', None, GuardError),
    ('tools.yaml', '[broken', GuardError),
    ('tools.yaml', '{}', GuardError),
    ('tools.yaml', None, GuardError),
])
def test_failures_match_uncached_read_and_recover(work, tmp_path, monkeypatch, filename, bad_content, error):
    cfg, calibration, cycle = work
    cycle.on_coarse(POSE, [observation(TARGET)])
    path = tmp_path / filename
    original = path.read_text(encoding='utf-8')
    if bad_content is None:
        path.unlink()
    else:
        replace_file(path, bad_content)

    with pytest.raises(error) as uncached:
        uncached_reachable(cfg, calibration, tmp_path, TARGET)
    comp, tools = count_parses(monkeypatch)
    for _ in range(2):
        with pytest.raises(type(uncached.value)) as cached:
            cycle.can_reach(TARGET)
        assert str(cached.value) == str(uncached.value)
    assert comp.call_count == (0 if filename == 'pick_compensation.yaml' and bad_content is None else 2)
    assert tools.call_count == (0 if error in (yaml.YAMLError, ValueError) else 2)

    replace_file(path, original)
    assert cycle.can_reach(TARGET)


def test_cached_and_uncached_results_agree(work, tmp_path):
    cfg, calibration, cycle = work
    seed_pick(tmp_path, tmp_path / 'camera.yaml', 1, cfg.tools[0], constant_xy=[3., 0.])
    tool_store.save_tools(tmp_path / 'tools.yaml', 2, (2., -2., 1.), source='测试换针')
    targets = [TARGET, (0.1, 50., 0.), (0.2, 50., 0.), (95.8, 50., 0.), (95.81, 50., 0.), (50., 1., 0.)]
    cycle.on_coarse(POSE, [observation(TARGET)])
    expected = [uncached_reachable(cfg, calibration, tmp_path, target) for target in targets]
    assert expected == [True, False, True, True, False, False]
    assert [cycle.can_reach(target) for target in targets] == expected
