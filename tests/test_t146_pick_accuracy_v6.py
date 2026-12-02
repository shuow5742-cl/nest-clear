"""V6 标定纸排布、行程余量及防混用。"""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from nest_clear.pickaccuracy.layout import (
    TRAY_TARGET_CROSS_HALF_MM,
    TRAY_TARGET_MARKER_MM,
    V4_ROUNDS,
    V5_GLOBAL_TRAVEL,
    V5_PAPER_LENGTH_MM,
    V5_PAPER_OFFSET_MM,
    V5_PAPER_US,
    V5_PAPER_WIDTH_MM,
    V5_TOOL_OFFSETS_XY,
    V6_ROUNDS,
    v5_nominal_targets,
    v5_paper_to_module,
    v6_nominal_targets,
    v6_paper_targets,
    v6_reachability_report,
)
from nest_clear.pickaccuracy.store import uses_v3_z
from nest_clear.tooloffset.session import fit_similarity
from test_t140_pick_accuracy_v5 import make_v5_session


def test_v6_card_geometry():
    paper = v6_paper_targets()
    nominal = v6_nominal_targets()
    assert list(paper) == list(nominal) == list(range(44))
    assert V6_ROUNDS == V4_ROUNDS
    assert V6_ROUNDS[0] == (0, 10, 33, 43, 16)
    paper_lo = V5_PAPER_OFFSET_MM
    paper_hi = paper_lo + np.array([V5_PAPER_LENGTH_MM, V5_PAPER_WIDTH_MM])
    half = TRAY_TARGET_CROSS_HALF_MM
    boxes = {}
    for index, uv in paper.items():
        r, c = divmod(index, 11)
        assert uv == pytest.approx((V5_PAPER_US[c], 80 - 20 * r))
        assert nominal[index] == pytest.approx((77.78 + 20 * r, -5.17 + 19 * c))
        assert nominal[index] == pytest.approx(v5_paper_to_module(*uv))
        lo, hi = uv - half, uv + half + TRAY_TARGET_MARKER_MM
        assert np.all(lo - paper_lo >= 1)
        assert np.all(paper_hi - hi >= 1)
        boxes[index] = lo, hi
    for (lo_a, hi_a), (lo_b, hi_b) in combinations(boxes.values(), 2):
        assert np.any(hi_a < lo_b) or np.any(hi_b < lo_a)


def test_v6_all_targets_have_travel_margin():
    report = v6_reachability_report(travel=V5_GLOBAL_TRAVEL, tool_offsets_xy=V5_TOOL_OFFSETS_XY)
    for name in ('camera', 'tool1', 'tool2'):
        assert report[f'{name}_reachable_count'] == 44
        assert all(min(point[f'{name}_margin_xyz_mm']) >= 2 for point in report['points'])


@pytest.mark.parametrize('configured', ['v5', 'v6'])
@pytest.mark.parametrize('printed', ['v5', 'v6'])
def test_v5_v6_overview_registration(configured, printed):
    engine = make_v5_session(sheet=configured)
    layout = v5_nominal_targets() if printed == 'v5' else v6_nominal_targets()
    ids = V6_ROUNDS[0]
    angle = .01
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    measured = [rotation @ layout[i] + (.5, -.4) for i in ids]
    targets = [SimpleNamespace(index=i, ring_uv=engine._project(xy, engine.start)) for i, xy in zip(ids, measured)]
    # 横向跨度远大于排距，两种错配都能通过原来的全局比例检查。
    assert abs(fit_similarity([engine.nominal[i] for i in ids], measured)[2] - 1) < .03
    result = engine.image(targets, engine.start, (4000, 3000))
    if configured != printed:
        assert result == 'failed'
        assert '纸型不符' in engine.failure
    else:
        assert result == 'continue'
        if configured == 'v6':
            assert engine.plans['round1'] == ['T00', 'T10', 'T33', 'T43', 'T16']


@pytest.mark.parametrize('sheet', ['v5', 'v6'])
def test_overview_rejects_shared_single_row(sheet):
    engine = make_v5_session(sheet=sheet)
    targets = [SimpleNamespace(index=i, ring_uv=engine._project(engine.nominal[i], engine.start)) for i in (14, 15, 16)]
    assert engine.image(targets, engine.start, (4000, 3000)) == 'failed'
    assert '无法确认纸型' in engine.failure


def test_v6_result_uses_paper_z():
    assert uses_v3_z({'sheet': 'v6', 'z_type': 'table'})
