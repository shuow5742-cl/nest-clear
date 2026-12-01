"""V3 标定纸坐标与逐轮测点，坐标原点位于纸面中央。"""
import numpy as np

V3_COLUMNS = 12
V3_ROWS = 6
V3_SPACING_MM = 20


def v3_nominal_targets(long_axis='y'):
    """V3 靶点在模组 XY 中的名义坐标，编号始终按纸面行列。"""
    paper_xy = {
        row * V3_COLUMNS + col + 1: np.array([
            (col - (V3_COLUMNS - 1) / 2) * V3_SPACING_MM,
            ((V3_ROWS - 1) / 2 - row) * V3_SPACING_MM,
        ])
        for row in range(V3_ROWS) for col in range(V3_COLUMNS)
    }
    if long_axis == 'x':
        return paper_xy
    if long_axis == 'y':
        # 纸面向右对应模组 +Y，向上对应模组 -X。保留手性，供相似变换配准。
        return {i: np.array([-y, x]) for i, (x, y) in paper_xy.items()}
    raise ValueError('V3 标定纸长边轴须为 x 或 y')


def _grid(columns, rows):
    return tuple((row - 1) * V3_COLUMNS + col for row in rows for col in columns)


# 行列从 1 开始。两个方向均取靠左/靠上的中心点；加密网格保留上一轮所有点。
_BASE_GRID = _grid((2, 6, 11), (2, 3, 5))
_FIRST = (*_grid((2, 11), (2, 5)), *_grid((6,), (3,)))
V3_ROUNDS = (
    _FIRST,
    _FIRST + tuple(i for i in _BASE_GRID if i not in _FIRST),
    _grid((2, 4, 6, 8, 11), (2, 3, 5)),
    _grid((1, 2, 4, 6, 8, 10, 11), (2, 3, 5, 6)),
    _grid(range(1, V3_COLUMNS + 1), range(1, V3_ROWS + 1)),
)
