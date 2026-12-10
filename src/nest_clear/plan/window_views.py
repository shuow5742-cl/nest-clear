"""从本盘菲林内框和相机标定规划粗拍视野。"""

from dataclasses import dataclass
import math

import numpy as np

from nest_clear.guard import GuardError
from nest_clear.vision.geometry import Calibration, pixel_to_module


@dataclass(frozen=True)
class WindowViews:
    """保存蛇形拍照坐标、有效视野尺寸和相邻视野的实际重叠。"""

    views: tuple[tuple[float, float, float], ...]
    fov_mm: tuple[float, float]
    overlap_mm: tuple[tuple[float, ...], tuple[float, ...]]


def _coverage_error(what):
    """构造覆盖或行程不足的诊断。"""
    return GuardError("FILM-WINDOW-COVERAGE", what, "标定框粗拍规划", "检查料盘位置、相机标定和模组行程。")


def _inward_normals(polygon):
    """计算顺时针或逆时针凸多边形的单位内法线。"""
    edges = np.roll(polygon, -1, axis=0) - polygon
    sign = np.sign(np.linalg.det(np.stack((edges[0], edges[1]))))
    normals = sign * np.column_stack((-edges[:, 1], edges[:, 0]))
    return normals / np.linalg.norm(edges, axis=1)[:, None]


def inset_polygon(corners, margin_mm: float) -> tuple[tuple[float, float], ...]:
    """将模组 XY 上的内框各边平移固定物理距离，求新的交点。"""
    polygon = np.asarray(corners, dtype=float)
    normals = _inward_normals(polygon)
    offsets = np.einsum("ij,ij->i", normals, polygon) + margin_mm
    inset = np.array([
        np.linalg.solve(normals[[i - 1, i]], offsets[[i - 1, i]]) for i in range(len(polygon))
    ])
    if np.any(inset @ normals.T < offsets - 1e-8):
        raise _coverage_error("内框短边不足以容纳设定的缩边")
    return tuple(tuple(map(float, point)) for point in inset)


def in_polygon(point, polygon) -> bool:
    """以边的叉积检查点是否在凸四边形内，包含边界。"""
    x, y = point[:2]
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    crosses = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
               for a, b in zip(polygon, (*polygon[1:], polygon[0]))]
    return min(crosses) >= -1e-8 or max(crosses) <= 1e-8


def _field_offsets(calibration: Calibration, z: float, image_shape):
    """投影实际画幅四边，取主点周围可用于覆盖的轴对齐视野。"""
    height, width = image_shape[:2]
    pose = (0., 0., z)
    center = np.asarray(pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)[:2])
    pixels = np.array([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    corners = np.array([pixel_to_module(*p, pose, calibration)[:2] for p in pixels]) - center
    half = np.minimum(corners.max(axis=0), -corners.min(axis=0))

    # 用投影边界到主点的约束，把可能斜切或受畸变影响的边从视野中扣除。
    boundary = np.concatenate([
        [pixel_to_module(*uv, pose, calibration)[:2] for uv in np.linspace(a, b, 33, endpoint=False)]
        for a, b in zip(pixels, np.roll(pixels, -1, axis=0))
    ]) - center
    edges = np.roll(boundary, -1, axis=0) - boundary
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    distances = np.einsum("ij,ij->i", normals, boundary)
    normals[distances < 0] *= -1
    support = np.abs(normals) @ half
    if min(half) <= 0 or np.any(support <= 0):
        raise _coverage_error("相机主点在有效画幅外")
    half *= min(1., float(np.min(np.abs(distances) / support)))
    fov = 2 * (half - 2.)
    if min(fov) <= 0:
        raise _coverage_error("画幅扣除每侧 2 mm 余量后没有有效视野")
    return center, fov


def _axis_views(low, high, fov, overlap, offset, travel, axis):
    """均分一轴、夹紧相机坐标，再复核覆盖端点和相邻重叠。"""
    length = high - low
    if length <= fov:
        count = 1
    elif fov <= overlap:
        raise _coverage_error(f"{axis} 轴有效视野 {fov:.2f} mm 不足以保留 {overlap:.2f} mm 重叠")
    else:
        count = max(1, math.ceil((length - overlap) / (fov - overlap)))
        while length / count > fov - overlap + 1e-9:
            count += 1

    min_camera, max_camera = travel[0] + .2, travel[1] - .2
    if min_camera > max_camera:
        raise _coverage_error(f"{axis} 轴行程不足以保留每侧 0.20 mm 余量")
    centers = low + (np.arange(count) + .5) * (length / count)
    cameras = np.unique(np.clip(centers - offset, min_camera, max_camera))
    actual = cameras + offset
    gaps = (actual[0] - fov / 2 - low, high - actual[-1] - fov / 2)
    missing = [f"{axis}{side}侧缺 {gap:.2f} mm" for side, gap in zip(("小值", "大值"), gaps) if gap > 1e-8]
    adjacent = fov - np.diff(actual)
    if np.any(adjacent < overlap - 1e-8):
        missing.append(f"{axis} 轴相邻视野重叠不足 {overlap - min(adjacent):.2f} mm")
    return tuple(map(float, cameras)), tuple(map(float, adjacent)), missing


def plan_window_views(corners_xy, calibration: Calibration, z: float, image_shape, min_overlap_mm: float,
                      travel, last_locate_xy=None) -> WindowViews:
    """用笛卡尔网格覆盖内框四边形，并沿 Y 蛇形向 X 小值扫描。"""
    corners = np.asarray(corners_xy, dtype=float)
    if not travel[2][0] <= z <= travel[2][1]:
        raise _coverage_error(f"拍照 Z={z:g} mm 超出行程")
    offset, fov = _field_offsets(calibration, z, image_shape)
    x, y = [
        _axis_views(low, high, field, min_overlap_mm, delta, bounds, axis)
        for low, high, field, delta, bounds, axis in zip(
            corners.min(axis=0), corners.max(axis=0), fov, offset, travel, ("X", "Y"))
    ]
    missing = x[2] + y[2]
    if missing:
        raise _coverage_error("；".join(missing))
    ys = y[0]
    if last_locate_xy is not None and abs(last_locate_xy[1] - ys[-1]) < abs(last_locate_xy[1] - ys[0]):
        ys = ys[::-1]
    views = tuple((xi, yi, z) for row, xi in enumerate(reversed(x[0]))
                  for yi in (ys if row % 2 == 0 else reversed(ys)))
    return WindowViews(views, tuple(map(float, fov)), (x[1], y[1]))
