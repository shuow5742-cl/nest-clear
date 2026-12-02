"""V3–V6 标定纸坐标与逐轮测点。"""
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


# V5 料盘专用标定纸（2026-12-01 T140c/T142：料盘内腔 257x127，纸张每边相对内腔内缩 1.0 mm 为 255x125 直角无倒角，
# 居中放入；纸面坐标系原点仍为料盘内腔 C1 内角，裁切外框为 u 1..256、v 1..126；
# 目标区距内腔边 X- 15、X+ 25、Y- 25、Y+ 25 mm（即距纸边 14/24/24/24 mm），整张靶卡含十字 ±5 / ArUco +9 落在目标区内且余量 >=1 mm）
V5_PAPER_LENGTH_MM = 255.0   # 标定纸裁切长边（比 257 mm 料盘内腔小 2 mm，沿模组 +Y / 纸面 u 1..256）
V5_PAPER_WIDTH_MM = 125.0    # 标定纸裁切短边（比 127 mm 料盘内腔小 2 mm，沿模组 -X / 纸面 v 1..126）
V5_PAPER_OFFSET_MM = 1.0     # 纸边相对料盘内腔边的单边内缩量（居中放，裁切框 u=1..256、v=1..126）
V5_C1_XY_MM = V4_C1_XY_MM    # (157.78, -36.67)，料盘内腔 C1 内角，纸面坐标系原点（位于纸角外 1 mm 处）
V5_GLOBAL_TRAVEL = ((75.65, 170.0), (-39.23, 221.0), (-13.0, 0.0))  # 12-01 用户更正 Y 下限 -39.23
V5_TOOL_OFFSETS_XY = V4_TOOL_OFFSETS_XY  # ((29.349, 24.027), (29.996, -25.712))
V5_TARGET_ZONE_UV = (25.0, 232.0, 25.0, 112.0)  # (u_min, u_max, v_min, v_max)，v=0 是 X+ 边
V5_COLS_X = 4
V5_ROWS_Y = 11
V5_SPACING_U_MM = 19.0       # 11 列等间距（取整到 0.5 mm），左右余量各 1.5 mm
V5_SPACING_V_MM = 23.5       # 4 排等间距（取整到 0.5 mm），X+ 余量 1.0 mm / X- 余量 1.5 mm
V5_PAPER_US = (31.5, 50.5, 69.5, 88.5, 107.5, 126.5, 145.5, 164.5, 183.5, 202.5, 221.5)
V5_PAPER_VS = (101.5, 78.0, 54.5, 31.0)  # r=0..3 按模组 X 由小到大（对应纸面 v 由大到小）
V5_DATE = '2026-12-01'
# V5/V6 靶卡十字半长与右上角 ArUco 边长。文字和圆环均在两者的包围框内。
TRAY_TARGET_CROSS_HALF_MM = 5.0
TRAY_TARGET_MARKER_MM = 4.0
# V5 与 V4 同样为 4 排 × 11 列索引（index = r * 11 + c，0..43），5 → 9 → 15 → 28 → 44 结构相同，直接复用。
V5_ROUNDS = V4_ROUNDS

# V6 保留 V5 的纸张、C1、列坐标和编号，移动四排以给相机和双工具留行程余量。
V6_PAPER_VS = (80.0, 60.0, 40.0, 20.0)
V6_DATE = '2026-12-02'
V6_ROUNDS = V4_ROUNDS


def v5_module_to_paper(x_mm, y_mm):
    """模组 XY 转 V5 纸面坐标 (u, v)：C1 为原点，u 沿模组 +Y，v 沿模组 -X。"""
    return (float(y_mm) - V5_C1_XY_MM[1], V5_C1_XY_MM[0] - float(x_mm))


def v5_paper_to_module(u_mm, v_mm):
    """V5 纸面坐标 (u, v) 转模组 XY：保留手性（det=+1）。"""
    return (V5_C1_XY_MM[0] - float(v_mm), V5_C1_XY_MM[1] + float(u_mm))


def v5_paper_targets():
    """V5 44 个靶点在纸面 (u, v) 坐标系中的名义坐标（mm，原点在 C1）。"""
    return _tray_paper_targets(V5_PAPER_VS)


def v6_paper_targets():
    """V6 44 个靶点的纸面坐标（mm，原点在 C1）。"""
    return _tray_paper_targets(V6_PAPER_VS)


def _tray_paper_targets(rows_v):
    return {
        r * V5_ROWS_Y + c: np.array([u, v], dtype=float)
        for r, v in enumerate(rows_v) for c, u in enumerate(V5_PAPER_US)
    }


def v5_nominal_targets():
    """V5 44 个靶点在模组 XY 中的名义坐标（T00–T43）。

    编号规则同 V4：按模组 X 由小到大分 4 排（r=0..3，对应 v=101.5/78.0/54.5/31.0，
    X=56.28/79.78/103.28/126.78），每排按模组 Y 由小到大分 11 列（c=0..10，
    u=31.5+19.0*c，Y=-5.17+19.0*c），编号 index = r * 11 + c（0..43）。
    """
    return _tray_nominal_targets(v5_paper_targets())


def v6_nominal_targets():
    """V6 44 个靶点的模组坐标（mm，X=77.78/97.78/117.78/137.78）。"""
    return _tray_nominal_targets(v6_paper_targets())


def _tray_nominal_targets(paper):
    return {
        i: np.round(v5_paper_to_module(u, v), 6)
        for i, (u, v) in paper.items()
    }


def v5_reachability_report(
    travel=V5_GLOBAL_TRAVEL,
    tool_offsets_xy=V5_TOOL_OFFSETS_XY,
    calibration=None,
    start=(92.651, 88.445, -3.0),
    fine_half=4.0,
):
    """用 Session._reachable 逐点核算 V5 44 点的相机、工具1、工具2 可达性与视野内检查角点可达性。"""
    return _tray_reachability_report('v5', v5_nominal_targets(), v5_paper_targets(),
                                     travel, tool_offsets_xy, calibration, start, fine_half)


def v6_reachability_report(
    travel=V5_GLOBAL_TRAVEL,
    tool_offsets_xy=V5_TOOL_OFFSETS_XY,
    calibration=None,
    start=(92.651, 88.445, -3.0),
    fine_half=4.0,
):
    """用 Session._reachable 核算 V6 的可达性及相机与双工具的行程余量。"""
    return _tray_reachability_report('v6', v6_nominal_targets(), v6_paper_targets(),
                                     travel, tool_offsets_xy, calibration, start, fine_half)


def _tray_reachability_report(sheet, nominal, paper, travel, tool_offsets_xy, calibration, start, fine_half):
    from nest_clear.vision.geometry import Calibration
    from .session import Session

    if calibration is None:
        calibration = Calibration(
            np.array([[2000.0, 0.0, 2000.0], [0.0, 2000.0, 1500.0], [0.0, 0.0, 1.0]]),
            np.zeros(5),
            np.diag([1.0, -1.0, -1.0]),
            np.zeros(3),
            -105.0,
        )
    offsets = tuple((float(o[0]), float(o[1]), 0.0) for o in tool_offsets_xy)
    def _make_session(tool):
        sess = Session(calibration, start, travel, {'sheet': sheet}, tool, offsets, fine_half)
        sess.image_size = (4000, 3000)
        sess.predicted = {i: p.copy() for i, p in nominal.items()}
        return sess

    s1, s2 = _make_session(1), _make_session(2)
    principal = (float(s1.cal.K[0, 2]), float(s1.cal.K[1, 2]))

    def margins(xyz):
        return tuple(float(min(value - lo, hi - value)) for value, (lo, hi) in zip(xyz, travel))

    points = []
    for i in range(V5_COLS_X * V5_ROWS_Y):
        r, c = divmod(i, V5_ROWS_Y)
        u, v = paper[i]
        x, y = nominal[i]
        cam_pose = s1._pose_for((x, y), principal)
        cam_ok = bool(s1._within(cam_pose) and s1._in_image(s1._project((x, y), cam_pose)))
        tool1_pose = (x + offsets[0][0], y + offsets[0][1], s1.cfg['calib_tool_z_mm'])
        tool2_pose = (x + offsets[1][0], y + offsets[1][1], s2.cfg['calib_tool_z_mm'])
        t1_only = bool(s1._within(tool1_pose))
        t2_only = bool(s2._within(tool2_pose))
        t1_ok = s1._reachable(i, 'round5', record=False) is not None
        t2_ok = s2._reachable(i, 'round5', record=False) is not None
        points.append({
            'index': i,
            'label': f'T{i:02d}',
            'row': r,
            'col': c,
            'u_mm': float(u),
            'v_mm': float(v),
            'x_mm': float(x),
            'y_mm': float(y),
            'camera_reachable': cam_ok,
            'tool1_only_reachable': t1_only,
            'tool2_only_reachable': t2_only,
            'tool1_reachable': t1_ok,
            'tool2_reachable': t2_ok,
            'camera_margin_xyz_mm': margins(cam_pose),
            'tool1_margin_xyz_mm': margins(tool1_pose),
            'tool2_margin_xyz_mm': margins(tool2_pose),
        })

    infield = {}
    for tool_id, sess in ((1, s1), (2, s2)):
        key = f'tool{tool_id}'
        reach_ids = [p['index'] for p in points if p[f'{key}_reachable']]
        if reach_ids:
            centroid = np.mean([nominal[i] for i in reach_ids], axis=0)
            target_idx = min(reach_ids, key=lambda i: np.linalg.norm(nominal[i] - centroid))
            corners = [
                corner for corner in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                if sess._reachable(target_idx, 'infield', corner, record=False) is not None
            ]
            infield[key] = {'target': f'T{target_idx:02d}', 'reachable_corners': corners, 'all_4_reachable': len(corners) == 4}
        else:
            infield[key] = {'target': None, 'reachable_corners': [], 'all_4_reachable': False}

    return {
        'points': points,
        'camera_reachable_count': sum(p['camera_reachable'] for p in points),
        'tool1_only_reachable_count': sum(p['tool1_only_reachable'] for p in points),
        'tool2_only_reachable_count': sum(p['tool2_only_reachable'] for p in points),
        'tool1_reachable_count': sum(p['tool1_reachable'] for p in points),
        'tool2_reachable_count': sum(p['tool2_reachable'] for p in points),
        'infield': infield,
    }
