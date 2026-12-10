"""T140c/T142：料盘专用标定纸 V5（255x125 直角，相对 257x127 内腔内缩 1 mm、目标区距内腔边 15/25/25/25、44 点）测试。"""
from pathlib import Path

import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.layout import (
    V4_ROUNDS,
    V5_C1_XY_MM,
    V5_GLOBAL_TRAVEL,
    V5_PAPER_LENGTH_MM,
    V5_PAPER_OFFSET_MM,
    V5_PAPER_US,
    V5_PAPER_VS,
    V5_PAPER_WIDTH_MM,
    V5_ROUNDS,
    V5_SPACING_U_MM,
    V5_SPACING_V_MM,
    V5_TARGET_ZONE_UV,
    V5_TOOL_OFFSETS_XY,
    v5_module_to_paper,
    v5_nominal_targets,
    v5_paper_targets,
    v5_paper_to_module,
    v5_reachability_report,
)
from nest_clear.pickaccuracy.session import Session
from nest_clear.pickaccuracy.store import evaluate, evaluate_z, read, save, uses_v3_z
from nest_clear.ui.model import pickacc_z_summary_text
from nest_clear.vision.geometry import Calibration


CAL = Calibration(
    np.array([[2000.0, 0.0, 2000.0], [0.0, 2000.0, 1500.0], [0.0, 0.0, 1.0]]),
    np.zeros(5),
    np.diag([1.0, -1.0, -1.0]),
    np.zeros(3),
    -105.0,
)
FIELD_OFFSETS = (
    (V5_TOOL_OFFSETS_XY[0][0], V5_TOOL_OFFSETS_XY[0][1], 0.0),
    (V5_TOOL_OFFSETS_XY[1][0], V5_TOOL_OFFSETS_XY[1][1], 0.0),
)


def make_v5_session(travel=V5_GLOBAL_TRAVEL, offsets=FIELD_OFFSETS, tool=1, **config):
    cfg = {'sheet': 'v5', **config}
    engine = Session(
        CAL,
        (92.651, 88.445, -3.0),
        travel,
        cfg,
        tool,
        offsets,
        4.0,
    )
    engine.image_size = (4000, 3000)
    engine.predicted = {i: p.copy() for i, p in engine.nominal.items()}
    return engine


def test_tray_sheet_config_and_travel_y_lower_bound(tmp_path):
    cfg = load_config('config/nest_clear.yaml', require_tools=False)
    assert cfg.pick_accuracy['sheet'] == 'v6'
    assert cfg.travel == ((45.0, 170.0), (-42.0, 221.0), (-13.0, 0.0))
    assert V5_GLOBAL_TRAVEL == ((75.65, 170.0), (-39.23, 221.0), (-13.0, 0.0))
    # 其它独立行程保持不变
    assert cfg.camera_calibration['travel'] == ((80.0, 180.0), (-10.0, 150.0), (-15.0, 0.0))
    assert cfg.depth_calibration['travel'] == ((32.0, 158.6), (-15.0, 201.0), (-12.0, 0.0))

    (tmp_path / 'film_frame_layout.yaml').write_bytes(Path('config/film_frame_layout.yaml').read_bytes())
    source = Path('config/nest_clear.yaml').read_text(encoding='utf-8')
    for sheet in ('v2', 'v3', 'v4', 'v5', 'v6'):
        p = tmp_path / f'{sheet}.yaml'
        p.write_text(source.replace('sheet: v6', f'sheet: {sheet}'), encoding='utf-8')
        assert load_config(p, require_tools=False).pick_accuracy['sheet'] == sheet

    bad = tmp_path / 'bad.yaml'
    bad.write_text(source.replace('sheet: v6', 'sheet: v99'), encoding='utf-8')
    with pytest.raises(GuardError, match='pick_accuracy.sheet'):
        load_config(bad, require_tools=False)


def test_v5_44_targets_geometry_target_zone_margin_and_ids():
    assert (V5_PAPER_LENGTH_MM, V5_PAPER_WIDTH_MM) == (255.0, 125.0)
    assert V5_PAPER_OFFSET_MM == 1.0
    assert V5_TARGET_ZONE_UV == (25.0, 232.0, 25.0, 112.0)
    assert v5_module_to_paper(*V5_C1_XY_MM) == pytest.approx((0.0, 0.0))

    # 间距取整到 0.5 mm 且等间距
    assert len(V5_PAPER_US) == 11
    assert len(V5_PAPER_VS) == 4
    assert all(round(u * 2) == u * 2 for u in V5_PAPER_US)
    assert all(round(v * 2) == v * 2 for v in V5_PAPER_VS)
    assert np.allclose(np.diff(V5_PAPER_US), V5_SPACING_U_MM)
    assert np.allclose(np.diff(V5_PAPER_VS), -V5_SPACING_V_MM)

    paper = v5_paper_targets()
    nominal = v5_nominal_targets()
    assert list(paper) == list(range(44))
    assert list(nominal) == list(range(44))

    # T142 外形改 255x125 后，44 个模组名义坐标与改前逐位一致
    expected_nominal = {
        0: (56.28, -5.17), 1: (56.28, 13.83), 2: (56.28, 32.83), 3: (56.28, 51.83),
        4: (56.28, 70.83), 5: (56.28, 89.83), 6: (56.28, 108.83), 7: (56.28, 127.83),
        8: (56.28, 146.83), 9: (56.28, 165.83), 10: (56.28, 184.83),
        11: (79.78, -5.17), 12: (79.78, 13.83), 13: (79.78, 32.83), 14: (79.78, 51.83),
        15: (79.78, 70.83), 16: (79.78, 89.83), 17: (79.78, 108.83), 18: (79.78, 127.83),
        19: (79.78, 146.83), 20: (79.78, 165.83), 21: (79.78, 184.83),
        22: (103.28, -5.17), 23: (103.28, 13.83), 24: (103.28, 32.83), 25: (103.28, 51.83),
        26: (103.28, 70.83), 27: (103.28, 89.83), 28: (103.28, 108.83), 29: (103.28, 127.83),
        30: (103.28, 146.83), 31: (103.28, 165.83), 32: (103.28, 184.83),
        33: (126.78, -5.17), 34: (126.78, 13.83), 35: (126.78, 32.83), 36: (126.78, 51.83),
        37: (126.78, 70.83), 38: (126.78, 89.83), 39: (126.78, 108.83), 40: (126.78, 127.83),
        41: (126.78, 146.83), 42: (126.78, 165.83), 43: (126.78, 184.83),
    }
    assert {i: (float(xy[0]), float(xy[1])) for i, xy in nominal.items()} == expected_nominal

    u_min, u_max, v_min, v_max = V5_TARGET_ZONE_UV
    paper_u_min, paper_u_max = V5_PAPER_OFFSET_MM, V5_PAPER_OFFSET_MM + V5_PAPER_LENGTH_MM
    paper_v_min, paper_v_max = V5_PAPER_OFFSET_MM, V5_PAPER_OFFSET_MM + V5_PAPER_WIDTH_MM
    for i in range(44):
        r, c = divmod(i, 11)
        u, v = paper[i]
        x, y = nominal[i]
        assert (u, v) == pytest.approx((V5_PAPER_US[c], V5_PAPER_VS[r]))
        assert v5_paper_to_module(u, v) == pytest.approx((x, y))
        assert v5_module_to_paper(x, y) == pytest.approx((u, v))
        # 整张靶卡（十字 ±5mm、圆环、右上方 ArUco +9mm）完整落在目标区内且余量 >= 1mm，且距纸边 >= 2mm
        assert (u - 5.0) - u_min >= 1.0 - 1e-9, f'T{i:02d} u- margin'
        assert u_max - (u + 9.0) >= 1.0 - 1e-9, f'T{i:02d} u+ margin'
        assert (v - 5.0) - v_min >= 1.0 - 1e-9, f'T{i:02d} v- margin'
        assert v_max - (v + 9.0) >= 1.0 - 1e-9, f'T{i:02d} v+ margin'
        assert (u - 5.0) - paper_u_min >= 2.0 - 1e-9, f'T{i:02d} paper u- margin'
        assert paper_u_max - (u + 9.0) >= 2.0 - 1e-9, f'T{i:02d} paper u+ margin'
        assert (v - 5.0) - paper_v_min >= 2.0 - 1e-9, f'T{i:02d} paper v- margin'
        assert paper_v_max - (v + 9.0) >= 2.0 - 1e-9, f'T{i:02d} paper v+ margin'

    # 模组 X 按排递增，模组 Y 按列递增
    row_xs = [nominal[r * 11][0] for r in range(4)]
    col_ys = [nominal[c][1] for c in range(11)]
    assert row_xs == sorted(row_xs)
    assert col_ys == sorted(col_ys)


def test_v5_rounds_reuse_v4_nested_structure():
    assert V5_ROUNDS == V4_ROUNDS
    assert [len(r) for r in V5_ROUNDS] == [5, 9, 15, 28, 44]
    for prev, nxt in zip(V5_ROUNDS, V5_ROUNDS[1:]):
        assert len(set(prev)) == len(prev)
        assert set(prev).issubset(set(nxt))
        assert nxt[:len(prev)] == prev
    assert set(V5_ROUNDS[-1]) == set(range(44))


def test_v5_reachability_report_generation():
    report = v5_reachability_report()
    assert len(report['points']) == 44
    assert [p['index'] for p in report['points']] == list(range(44))
    assert [p['label'] for p in report['points']] == [f'T{i:02d}' for i in range(44)]
    # 不断言全部 44 点可达：验证报告结构与统计一致性
    assert report['camera_reachable_count'] == sum(p['camera_reachable'] for p in report['points'])
    assert report['tool1_reachable_count'] == sum(p['tool1_reachable'] for p in report['points'])
    assert report['tool2_reachable_count'] == sum(p['tool2_reachable'] for p in report['points'])
    assert 0 < report['tool1_reachable_count'] <= 44
    assert 0 < report['tool2_reachable_count'] <= 44
    # 验证视野内检查点四 corner 报告字段
    for key in ('tool1', 'tool2'):
        assert report['infield'][key]['target'] is not None
        assert report['infield'][key]['all_4_reachable'] is True


@pytest.mark.parametrize('vary_xy,vary_z', [(False, False), (True, True)])
@pytest.mark.parametrize('tool', [1, 2])
def test_v5_session_skips_camera_unreachable_and_completes(vary_xy, vary_z, tool, tmp_path):
    engine = make_v5_session(tool=tool, paper_thickness_mm=0.10)
    status = engine._move_next()
    dispatched = []
    while status == 'continue':
        assert engine.camera_clamped is False
        assert engine.target_pose[0] >= V5_GLOBAL_TRAVEL[0][0]
        i = engine.current
        dispatched.append(i)
        assert i >= 11  # r=0（T00–T10, X=56.28 < 75.65）绝不下发运动
        x, y = engine.predicted[i]
        engine.measured[i] = engine.predicted[i]
        engine.sent = (x, y, -5.0)
        engine.phase = 'tool'
        glass_z = 0.002 * x - 0.001 * y - 8.2
        if vary_z and i == 11:
            glass_z += 0.16
        dx = 0.004 * x if vary_xy else 0.02
        status = engine.add_sample((x + dx, y - 0.01, glass_z + 0.10), z_jitter_mm=0.002)
        assert engine.samples[-1]['camera_clamped'] is False

    assert status == 'confirm', engine.failure
    assert len(dispatched) == len(set(dispatched))
    skipped_cam = {s['target'] for s in engine.skipped if s['reason'] == '相机不可达'}
    assert 'T00' in skipped_cam and 'T10' in skipped_cam

    result = engine.result()
    assert result['sheet'] == 'v5'
    assert uses_v3_z(result) is True
    assert result['type'] == ('table' if vary_xy else 'constant')
    if vary_xy:
        assert len(result['nodes']) == 33
    path = tmp_path / 'pick_compensation.yaml'
    save(path, tool, result)
    saved = read(path)[f'tool{tool}']
    query_xy = (103.28, 89.83)
    assert evaluate(saved, query_xy) == pytest.approx(
        (0.004 * query_xy[0] if vary_xy else 0.02, -0.01)
    )
    if not vary_z:
        assert saved['z_type'] == 'plane'
        assert evaluate_z(saved, query_xy) == pytest.approx(
            0.002 * query_xy[0] - 0.001 * query_xy[1] - 8.2
        )

    # UI 摘要按 V3/V4/V5 口径渲染平面/表状态
    summary = pickacc_z_summary_text({'sheet': 'v5', 'candidate': result, 'z_points': []})
    assert '平面' in summary or 'Z 表' in summary
