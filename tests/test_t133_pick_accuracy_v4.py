"""T133：料盘专用标定纸 V4（44 点）布局、三者可达性、5→9→15→28→44 轮次仿真及不可达点跳过。"""
from pathlib import Path

import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.layout import (
    V4_C1_XY_MM,
    V4_CENTER_XY_MM,
    V4_GLOBAL_TRAVEL,
    V4_PICK_ZONE_X,
    V4_PICK_ZONE_Y,
    V4_ROUNDS,
    V4_TOOL_OFFSETS_XY,
    v4_module_to_paper,
    v4_nominal_targets,
    v4_paper_targets,
    v4_paper_to_module,
)
from nest_clear.pickaccuracy.session import Session
from nest_clear.pickaccuracy.store import evaluate, evaluate_z, read, save
from nest_clear.tooloffset.commands import send
from nest_clear.tooloffset.detection import detect
from nest_clear.vision.geometry import Calibration
from test_tooloffset_flow import Camera, PLC, rig  # noqa: F401


CAL = Calibration(
    np.array([[2000.0, 0.0, 2000.0], [0.0, 2000.0, 1500.0], [0.0, 0.0, 1.0]]),
    np.zeros(5),
    np.diag([1.0, -1.0, -1.0]),
    np.zeros(3),
    -105.0,
)
FIELD_OFFSETS = (
    (V4_TOOL_OFFSETS_XY[0][0], V4_TOOL_OFFSETS_XY[0][1], 0.0),
    (V4_TOOL_OFFSETS_XY[1][0], V4_TOOL_OFFSETS_XY[1][1], 0.0),
)


def make_v4_session(travel=V4_GLOBAL_TRAVEL, offsets=FIELD_OFFSETS, tool=1, **config):
    cfg = {'sheet': 'v4', **config}
    engine = Session(
        CAL,
        (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -3.0),
        travel,
        cfg,
        tool,
        offsets,
        4.0,
    )
    engine.image_size = (4000, 3000)
    engine.predicted = {i: p.copy() for i, p in engine.nominal.items()}
    return engine


def test_v4_default_config_and_backward_compatibility(tmp_path):
    cfg = load_config('config/nest_clear.yaml')
    assert cfg.pick_accuracy['sheet'] == 'v4'
    assert cfg.pick_accuracy['use_for_pick_z'] is False
    assert cfg.travel == V4_GLOBAL_TRAVEL

    source = Path('config/nest_clear.yaml').read_text(encoding='utf-8')
    for sheet in ('v2', 'v3', 'v4'):
        p = tmp_path / f'{sheet}.yaml'
        p.write_text(source.replace('sheet: v4', f'sheet: {sheet}'), encoding='utf-8')
        assert load_config(p).pick_accuracy['sheet'] == sheet

    bad = tmp_path / 'bad.yaml'
    bad.write_text(source.replace('sheet: v4', 'sheet: v5'), encoding='utf-8')
    with pytest.raises(GuardError, match='pick_accuracy.sheet'):
        load_config(bad)


def test_v4_44_nominal_targets_inside_pick_zone_and_all_reachable():
    nominal = v4_nominal_targets()
    assert list(nominal) == list(range(44))

    xs = sorted({round(float(p[0]), 6) for p in nominal.values()})
    ys = sorted({round(float(p[1]), 6) for p in nominal.values()})
    assert xs == pytest.approx([77.825, 97.825, 117.825, 137.825])
    assert ys == pytest.approx([91.74 + 20.0 * k for k in range(-5, 6)])
    assert np.mean(list(nominal.values()), axis=0) == pytest.approx(V4_CENTER_XY_MM)

    (gx0, gx1), (gy0, gy1), _ = V4_GLOBAL_TRAVEL
    (t1x, t1y), (t2x, t2y) = V4_TOOL_OFFSETS_XY
    for i, (x, y) in nominal.items():
        # 全部落在挑取区内
        assert V4_PICK_ZONE_X[0] <= x <= V4_PICK_ZONE_X[1], f'T{i:02d} X={x}'
        assert V4_PICK_ZONE_Y[0] <= y <= V4_PICK_ZONE_Y[1], f'T{i:02d} Y={y}'
        # 相机、工具1、工具2 三者均在全局行程内
        assert gx0 <= x <= gx1 and gy0 <= y <= gy1
        assert gx0 <= x + t1x <= gx1 and gy0 <= y + t1y <= gy1
        assert gx0 <= x + t2x <= gx1 and gy0 <= y + t2y <= gy1

    # 纸面 <-> 模组坐标往返一致且 C1 为原点
    assert v4_module_to_paper(*V4_C1_XY_MM) == pytest.approx((0.0, 0.0))
    for i, uv in v4_paper_targets().items():
        assert v4_paper_to_module(*uv) == pytest.approx(nominal[i])

    # 在 Session 中验证两把工具对 44 点全部可达
    for tool in (1, 2):
        engine = make_v4_session(tool=tool)
        for i in range(44):
            assert engine._reachable(i, 'round5', record=False) is not None, f'tool{tool} T{i:02d} 不可达'


def test_v4_rounds_are_nested_5_9_15_28_44():
    assert [len(r) for r in V4_ROUNDS] == [5, 9, 15, 28, 44]
    for prev, nxt in zip(V4_ROUNDS, V4_ROUNDS[1:]):
        assert len(set(prev)) == len(prev)
        assert set(prev).issubset(set(nxt))
        assert nxt[:len(prev)] == prev
    assert set(V4_ROUNDS[-1]) == set(range(44))


@pytest.mark.parametrize('vary_xy,vary_z', [(False, False), (True, False), (False, True), (True, True)])
def test_v4_simulation_rounds_5_to_44(vary_xy, vary_z, tmp_path):
    engine = make_v4_session(paper_thickness_mm=0.10)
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
        engine.sent = (x, y, -5.0)
        engine.phase = 'tool'
        glass_z = 0.002 * x - 0.001 * y - 8.2
        if vary_z and i == 0:
            glass_z += 0.16
        dx = 0.002 * x if vary_xy else 0.02
        status = engine.add_sample((x + dx, y - 0.01, glass_z + 0.10), z_jitter_mm=0.002)
        assert engine.samples[-1]['pick_z_mm'] == pytest.approx(glass_z)
    assert status == 'confirm', engine.failure
    assert order[:5] == list(V4_ROUNDS[0])
    assert len(order) == len(set(order))
    if vary_xy or vary_z:
        assert checkpoints == [(0, 5), (5, 9), (9, 15), (15, 28), (28, 44)]
        assert set(order) == set(range(44))
    else:
        assert checkpoints == [(0, 5)]

    result = engine.result()
    assert result['sheet'] == 'v4'
    assert result['decision']['fixed'] is not vary_xy
    assert result['type'] == ('table' if vary_xy else 'constant')
    assert result['z_decision']['planar'] is not vary_z
    path = tmp_path / 'pick_compensation.yaml'
    save(path, 1, result)
    saved = read(path)['tool1']
    assert evaluate(saved, V4_CENTER_XY_MM) == pytest.approx(
        (0.002 * V4_CENTER_XY_MM[0] if vary_xy else 0.02, -0.01)
    )
    if vary_z:
        assert saved['z_type'] == 'table'
        assert len(saved['z_nodes']) == 44
    else:
        assert saved['z_type'] == 'plane'
        assert evaluate_z(saved, V4_CENTER_XY_MM) == pytest.approx(
            0.002 * V4_CENTER_XY_MM[0] - 0.001 * V4_CENTER_XY_MM[1] - 8.2
        )


def test_v4_skips_unreachable_points_without_dispatching():
    # 收紧 X 上限使最底排 r=3（X=137.825 + 29.349 = 167.174 > 160）对工具1不可达
    tight_travel = ((75.65, 160.0), (-39.2, 221.0), (-13.0, 0.0))
    engine = make_v4_session(travel=tight_travel, tool=1)
    status = engine._move_next()
    dispatched = []
    while status == 'continue':
        i = engine.current
        dispatched.append(i)
        x, y = engine.predicted[i]
        # 确保被下发的点绝不是 r=3（T33–T43）
        assert i < 33
        engine.measured[i] = engine.predicted[i]
        engine.sent = (x, y, -5.0)
        engine.phase = 'tool'
        status = engine.add_sample((x + 0.01, y - 0.01, -8.0), z_jitter_mm=0.002)
    assert status == 'confirm', engine.failure
    # 首轮中 T33、T43 不可达被跳过，仅测量首轮可达的 3 点后（共面不秩满则进入下轮，最终完成）
    skipped_labels = {s['target'] for s in engine.skipped}
    assert 'T33' in skipped_labels and 'T43' in skipped_labels
    assert all(i < 33 for i in dispatched)
    assert all(s['reason'] == '工具不可达' for s in engine.skipped)


def test_v4_detector_registers_and_predicts_44_targets():
    engine = make_v4_session(paper_thickness_mm=0.0)
    plc = PLC()
    plc.actual = (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0)
    camera = Camera(plc)
    camera.sheet, camera.angle, camera.scale = 'v4', 0.02, 1.0
    image, _ = camera.execute({})
    detected = detect(image, sheet='v4')
    assert 2 < len(detected) < 44
    assert engine.image(detected, plc.actual, (image.shape[1], image.shape[0])) == 'continue'
    assert len(engine.predicted) == 44
    rot = np.array([[np.cos(0.02), -np.sin(0.02)], [np.sin(0.02), np.cos(0.02)]])
    center = np.asarray(V4_CENTER_XY_MM)
    for i, nom in v4_nominal_targets().items():
        expected = center + rot @ (nom - center)
        assert np.linalg.norm(engine.predicted[i] - expected) < 0.05


@pytest.mark.parametrize('rig', ['v4'], indirect=True)
def test_plc_v4_one_click_flow(rig):
    rig.plc.actual = (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0)
    rig.plc.request = (1, 150, 1)
    state = rig.events.status.data['pickacc']
    rig.until(lambda: state.get('phase') == 'select')
    send(rig.root, 'pickacc_start')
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
        x, y, z = coords['calibration1_xyz']
        assert z == -5.0
        rig.plc.actual = (x + 0.02, y - 0.01, -8.0)
        task += 1
        rig.plc.request = (task, 156, 1)
        rig.until(lambda: state.get('phase') == 'tool_in_place')
        send(rig.root, 'pickacc_calculate')
        rig.until(lambda: task in rig.plc.replies or state.get('phase') == 'confirm')
        if i < 4:
            assert rig.plc.replies[task][0] == 156
            task += 1
            code, coords = rig.request(task, 150)
            assert code == 150
            rig.plc.actual = coords['scan_xyz']
    assert state['phase'] == 'confirm'
    assert state['sheet'] == 'v4'
    assert state['measured_count'] == 5
    send(rig.root, 'pickacc_confirm', {'accept': True})
    rig.until(lambda: task in rig.plc.replies)
    assert rig.plc.replies[task][0] == 151
    result = read(rig.root / 'calibration' / 'pick_compensation.yaml')['tool1']
    assert result['sheet'] == 'v4'
    assert result['constant_xy'] == pytest.approx([0.02, -0.01])
    assert evaluate_z(result, V4_CENTER_XY_MM) == pytest.approx(-8.1)
