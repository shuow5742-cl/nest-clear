"""T133：料盘专用标定纸 V4（55 点，257x127 内腔 / 255x125 裁切）布局、相机斜视、5→9→15→28→55 轮次仿真及不可达点跳过。"""
from pathlib import Path

import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.layout import (
    V4_C1_XY_MM,
    V4_CAMERA_X_MIN_MM,
    V4_CENTER_XY_MM,
    V4_GLOBAL_TRAVEL,
    V4_OBLIQUE_EDGE_MARGIN_PX,
    V4_PAPER_LENGTH_MM,
    V4_PAPER_WIDTH_MM,
    V4_PICK_ZONE_X,
    V4_PICK_ZONE_Y,
    V4_ROUNDS,
    V4_TOOL_OFFSETS_XY,
    V4_TRAY_LENGTH_MM,
    V4_TRAY_WIDTH_MM,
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
        (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0),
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


def test_v4_55_nominal_targets_inside_paper_and_tools_reachable():
    assert (V4_TRAY_LENGTH_MM, V4_TRAY_WIDTH_MM) == (257.0, 127.0)
    assert (V4_PAPER_LENGTH_MM, V4_PAPER_WIDTH_MM) == (255.0, 125.0)
    assert V4_PICK_ZONE_X == pytest.approx((45.78, 137.78))
    assert V4_PICK_ZONE_Y == pytest.approx((-11.67, 195.33))

    nominal = v4_nominal_targets()
    assert list(nominal) == list(range(55))

    xs = sorted({round(float(p[0]), 6) for p in nominal.values()})
    ys = sorted({round(float(p[1]), 6) for p in nominal.values()})
    assert xs == pytest.approx([51.78, 71.78, 91.78, 111.78, 131.78])
    assert ys == pytest.approx([91.83 + 20.0 * k for k in range(-5, 6)])
    assert np.mean(list(nominal.values()), axis=0) == pytest.approx(V4_CENTER_XY_MM)

    (gx0, gx1), (gy0, gy1), _ = V4_GLOBAL_TRAVEL
    (t1x, t1y), (t2x, t2y) = V4_TOOL_OFFSETS_XY
    paper_targets = v4_paper_targets()
    assert v4_module_to_paper(*V4_C1_XY_MM) == pytest.approx((0.0, 0.0))

    for i, (x, y) in nominal.items():
        # 全部落在手动实测双工具可达区内
        assert V4_PICK_ZONE_X[0] <= x <= V4_PICK_ZONE_X[1], f'T{i:02d} X={x}'
        assert V4_PICK_ZONE_Y[0] <= y <= V4_PICK_ZONE_Y[1], f'T{i:02d} Y={y}'
        # 全部落在 255x125 纸面内且离纸边 >= 3 mm
        u, v = paper_targets[i]
        assert 3.0 <= u <= V4_PAPER_LENGTH_MM - 3.0, f'T{i:02d} u={u}'
        assert 3.0 <= v <= V4_PAPER_WIDTH_MM - 3.0, f'T{i:02d} v={v}'
        assert v4_paper_to_module(u, v) == pytest.approx((x, y))
        # 两把工具坐标（目标 + 偏移）全部在全局 travel 内
        assert gx0 <= x + t1x <= gx1 and gy0 <= y + t1y <= gy1, f'tool1 T{i:02d}'
        assert gx0 <= x + t2x <= gx1 and gy0 <= y + t2y <= gy1, f'tool2 T{i:02d}'

    # 在 Session 中验证两把工具对 55 点全部可达（其中 X<75.65 两列通过相机夹紧斜视可达）
    for tool in (1, 2):
        engine = make_v4_session(tool=tool)
        for i in range(55):
            res = engine._reachable(i, 'round5', record=False)
            assert res is not None, f'tool{tool} T{i:02d} 不可达'
            pose, uv, clamped = res
            assert (nominal[i][0] < V4_CAMERA_X_MIN_MM) == clamped
            if clamped:
                assert pose[0] == pytest.approx(V4_CAMERA_X_MIN_MM)
                assert V4_OBLIQUE_EDGE_MARGIN_PX <= uv[0] <= 4000 - V4_OBLIQUE_EDGE_MARGIN_PX
                assert V4_OBLIQUE_EDGE_MARGIN_PX <= uv[1] <= 3000 - V4_OBLIQUE_EDGE_MARGIN_PX


def test_v4_rounds_are_nested_5_9_15_28_55():
    assert [len(r) for r in V4_ROUNDS] == [5, 9, 15, 28, 55]
    for prev, nxt in zip(V4_ROUNDS, V4_ROUNDS[1:]):
        assert len(set(prev)) == len(prev)
        assert set(prev).issubset(set(nxt))
        assert nxt[:len(prev)] == prev
    assert set(V4_ROUNDS[-1]) == set(range(55))


@pytest.mark.parametrize('vary_xy,vary_z', [(False, False), (True, False), (False, True), (True, True)])
def test_v4_simulation_rounds_5_to_55(vary_xy, vary_z, tmp_path):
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
        assert checkpoints == [(0, 5), (5, 9), (9, 15), (15, 28), (28, 55)]
        assert set(order) == set(range(55))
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
        assert len(saved['z_nodes']) == 55
    else:
        assert saved['z_type'] == 'plane'
        assert evaluate_z(saved, V4_CENTER_XY_MM) == pytest.approx(
            0.002 * V4_CENTER_XY_MM[0] - 0.001 * V4_CENTER_XY_MM[1] - 8.2
        )


def test_v4_oblique_columns_recognized_and_calibrated_in_simulation():
    """X<75.65 的两列（51.78、71.78）相机夹紧到 X=75.65 斜视识别并完成标定，工具坐标在全局 travel 内。"""
    engine = make_v4_session(paper_thickness_mm=0.0)
    plc = PLC()
    camera = Camera(plc)
    camera.sheet, camera.angle, camera.scale = 'v4', 0.0, 1.0

    # 先从中心总览配准
    plc.actual = (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0)
    overview, _ = camera.execute({})
    detected = detect(overview, sheet='v4')
    assert engine.image(detected, plc.actual, (overview.shape[1], overview.shape[0])) == 'continue'

    # 强制测完包含 X=51.78（r=0）与 X=71.78（r=1）在内的两列代表点
    oblique_targets = [0, 5, 10, 11, 16, 21]  # r=0 (X=51.78) 与 r=1 (X=71.78)
    engine.queue = [(i, 'round1', None) for i in oblique_targets]
    status = engine._move_next()
    measured_oblique = []
    (gx0, gx1), (gy0, gy1), _ = V4_GLOBAL_TRAVEL
    (t1x, t1y), _ = V4_TOOL_OFFSETS_XY

    for _ in range(len(oblique_targets)):
        assert status == 'continue'
        idx = engine.current
        assert engine.camera_clamped is True
        assert engine.target_pose[0] == pytest.approx(V4_CAMERA_X_MIN_MM)
        plc.actual = engine.target_pose
        img, _ = camera.execute({})
        det = detect(img, sheet='v4')
        res = engine.image(det, plc.actual, (img.shape[1], img.shape[0]))
        assert res == 'tool', f'斜视识别 T{idx:02d} 失败：{engine.failure}'
        mx, my = engine.measured[idx]
        # 验证识别位置准确且工具坐标在全局 travel 内
        assert np.linalg.norm(engine.measured[idx] - engine.nominal[idx]) < 0.05
        assert gx0 <= mx + t1x <= gx1 and gy0 <= my + t1y <= gy1
        engine.sent = (mx + t1x, my + t1y, -5.0)
        status = engine.add_sample((mx + t1x + 0.02, my + t1y - 0.01, -8.0), z_jitter_mm=0.002)
        measured_oblique.append(idx)

    assert measured_oblique == oblique_targets
    assert all(s['camera_clamped'] for s in engine.samples)
    assert status == 'confirm'


def test_v4_skips_unreachable_and_edge_margin_oblique_points():
    # 1) 工具不可达：收紧 X 上限使 r=4（X=131.78 + 29.349 = 161.129 > 155）对工具1不可达
    tight_travel = ((75.65, 155.0), (-39.2, 221.0), (-13.0, 0.0))
    engine = make_v4_session(travel=tight_travel, tool=1)
    status = engine._move_next()
    dispatched = []
    while status == 'continue':
        i = engine.current
        dispatched.append(i)
        assert i < 44  # r=4（T44–T54）绝不被下发
        x, y = engine.predicted[i]
        engine.measured[i] = engine.predicted[i]
        engine.sent = (x, y, -5.0)
        engine.phase = 'tool'
        status = engine.add_sample((x + 0.01, y - 0.01, -8.0), z_jitter_mm=0.002)
    assert status == 'confirm', engine.failure
    skipped_labels = {s['target'] for s in engine.skipped}
    assert 'T44' in skipped_labels and 'T54' in skipped_labels
    assert all(s['reason'] == '工具不可达' for s in engine.skipped)

    # 2) 斜视超出 300px 边缘余量：提高相机 X 下限到 145，使 X=51.78 投影到 u = 2000 - (145-51.78)*20 = 135.6 < 300
    oblique_tight = ((145.0, 170.0), (-39.2, 221.0), (-13.0, 0.0))
    engine2 = make_v4_session(travel=oblique_tight, offsets=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tool=1)
    assert engine2._reachable(0, 'round1') is None
    assert any(s['target'] == 'T00' and s['reason'] == '相机不可达' for s in engine2.skipped)


def test_v4_detector_registers_and_predicts_55_targets():
    engine = make_v4_session(paper_thickness_mm=0.0)
    plc = PLC()
    plc.actual = (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0)
    camera = Camera(plc)
    camera.sheet, camera.angle, camera.scale = 'v4', 0.02, 1.0
    image, _ = camera.execute({})
    detected = detect(image, sheet='v4')
    assert 2 < len(detected) < 55
    assert engine.image(detected, plc.actual, (image.shape[1], image.shape[0])) == 'continue'
    assert len(engine.predicted) == 55
    rot = np.array([[np.cos(0.02), -np.sin(0.02)], [np.sin(0.02), np.cos(0.02)]])
    center = np.asarray(V4_CENTER_XY_MM)
    for i, nom in v4_nominal_targets().items():
        expected = center + rot @ (nom - center)
        assert np.linalg.norm(engine.predicted[i] - expected) < 0.05


@pytest.mark.parametrize('rig', ['v4'], indirect=True)
def test_plc_v4_one_click_flow_with_oblique_corners(rig):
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
    # 首轮 T00、T10（X=51.78）均通过相机夹紧斜视完成
    assert sum(1 for s in state['samples'] if s.get('camera_clamped')) == 2
    send(rig.root, 'pickacc_confirm', {'accept': True})
    rig.until(lambda: task in rig.plc.replies)
    assert rig.plc.replies[task][0] == 151
    result = read(rig.root / 'calibration' / 'pick_compensation.yaml')['tool1']
    assert result['sheet'] == 'v4'
    assert result['constant_xy'] == pytest.approx([0.02, -0.01])
    assert evaluate_z(result, V4_CENTER_XY_MM) == pytest.approx(-8.1)
