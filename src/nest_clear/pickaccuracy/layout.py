"""V3/V4 标定纸坐标与逐轮测点。"""
import numpy as np

V3_COLUMNS = 12
V3_ROWS = 6
V3_SPACING_MM = 20

# V4 料盘专用标定纸（2026-12-01 实测料盘内腔 257x127、标定纸 255x125、生产可挑区 44 点）
V4_TRAY_LENGTH_MM = 257.0   # 料盘内腔长边（沿模组 Y）
V4_TRAY_WIDTH_MM = 127.0    # 料盘内腔短边（沿模组 X）
V4_PAPER_LENGTH_MM = 255.0  # 标定纸裁切长边（沿模组 Y / 纸面 u，比内腔小约 2 mm）
V4_PAPER_WIDTH_MM = 125.0   # 标定纸裁切短边（沿模组 X / 纸面 v，比内腔小约 2 mm）
V4_C1_XY_MM = (157.78, -36.67)  # 实测 C1 内角（高 X、低 Y），纸面原点
V4_TRAY_CORNER_RADIUS_MM = 3.19  # 实测内腔圆角半径（标称 R3.0 mm）
V4_PAPER_CORNER_RADIUS_MM = 3.7  # 标定纸裁切圆角半径（实测半径 + 约 0.5 mm 余量）
V4_GLOBAL_TRAVEL = ((75.65, 170.0), (-39.2, 221.0), (-13.0, 0.0))
V4_TOOL_OFFSETS_XY = ((29.349, 24.027), (29.996, -25.712))
V4_CAMERA_X_MIN_MM = 75.65  # 相机可到正上方 X 下限（X<75.65 不可挑）
# 手动实测两把工具均可去范围（距内腔边 X- 15, X+ 20, Y- 25, Y+ 25 mm，已含余量）
V4_TOOL_ZONE_X = (45.78, 137.78)
V4_TOOL_ZONE_Y = (-11.67, 195.33)
# 生产可挑区 = 手测两工具可去范围 ∩ 相机可到正上方
V4_PICK_ZONE_X = (75.65, 137.78)
V4_PICK_ZONE_Y = (-11.67, 195.33)
V4_CENTER_XY_MM = (106.715, 91.83)
V4_COLS_X = 4
V4_ROWS_Y = 11
V4_SPACING_MM = 20.0
V4_DATE = '2026-12-01'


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


def v4_module_to_paper(x_mm, y_mm):
    """模组 XY 转 V4 纸面坐标 (u, v)：C1 为原点，u 沿模组 +Y，v 沿模组 -X。"""
    return (float(y_mm) - V4_C1_XY_MM[1], V4_C1_XY_MM[0] - float(x_mm))


def v4_paper_to_module(u_mm, v_mm):
    """V4 纸面坐标 (u, v) 转模组 XY：保留手性（det=+1）。"""
    return (V4_C1_XY_MM[0] - float(v_mm), V4_C1_XY_MM[1] + float(u_mm))


def v4_nominal_targets():
    """V4 44 个靶点在模组 XY 中的名义坐标（T00–T43）。

    编号规则：按模组 X 由小到大分 4 排（r=0..3，对应 X=76.715/96.715/116.715/136.715，
    在横向打印纸上从上到下），每排按模组 Y 由小到大分 11 列（c=0..10，对应
    Y=91.83+20*(c-5)，在横向打印纸上从左到右），编号 index = r * 11 + c（0..43）。
    """
    cx, cy = V4_CENTER_XY_MM
    xs = [round(cx + (r - (V4_COLS_X - 1) / 2) * V4_SPACING_MM, 6) for r in range(V4_COLS_X)]
    ys = [round(cy + (c - (V4_ROWS_Y - 1) / 2) * V4_SPACING_MM, 6) for c in range(V4_ROWS_Y)]
    return {
        r * V4_ROWS_Y + c: np.array([xs[r], ys[c]], dtype=float)
        for r in range(V4_COLS_X) for c in range(V4_ROWS_Y)
    }


def v4_paper_targets():
    """V4 44 个靶点在纸面 (u, v) 坐标系中的名义坐标（mm，原点在 C1）。"""
    return {
        i: np.array(v4_module_to_paper(xy[0], xy[1]), dtype=float)
        for i, xy in v4_nominal_targets().items()
    }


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


def _v4_pt(r, c):
    return r * V4_ROWS_Y + c


def _extend(base, additions):
    return base + tuple(i for i in additions if i not in base)


# V4 加密轮次：5 → 9 → 15 → 28 → 44，严格嵌套复用已测点。
_V4_R1 = (_v4_pt(0, 0), _v4_pt(0, 10), _v4_pt(3, 0), _v4_pt(3, 10), _v4_pt(1, 5))
_V4_R2 = _extend(_V4_R1, (_v4_pt(0, 5), _v4_pt(3, 5), _v4_pt(2, 0), _v4_pt(2, 10)))
_V4_R3 = _extend(_V4_R2, (_v4_pt(0, 2), _v4_pt(1, 2), _v4_pt(3, 2), _v4_pt(0, 8), _v4_pt(2, 8), _v4_pt(3, 8)))
_V4_R4 = _extend(_V4_R3, tuple(_v4_pt(r, c) for r in range(V4_COLS_X) for c in (0, 2, 3, 5, 7, 8, 10)))
_V4_R5 = _extend(_V4_R4, tuple(_v4_pt(r, c) for r in range(V4_COLS_X) for c in range(V4_ROWS_Y)))
V4_ROUNDS = (_V4_R1, _V4_R2, _V4_R3, _V4_R4, _V4_R5)
