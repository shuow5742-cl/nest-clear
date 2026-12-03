"""挑取补偿计算及确认后的原子持久化。"""
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from nest_clear.guard import GuardError


def evaluate(result, xy):
    """凸包内分段线性插值，凸包外使用最近节点。"""
    if not result:
        return (0., 0.)
    if result['type'] == 'constant':
        value = np.asarray(result['constant_xy'], dtype=float)
    elif result['type'] == 'table':
        nodes = result['nodes']
        points = np.asarray([[n['x'], n['y']] for n in nodes], dtype=float)
        values = np.asarray([[n['dx'], n['dy']] for n in nodes], dtype=float)
        point = np.asarray(xy, dtype=float)
        value = np.asarray(LinearNDInterpolator(points, values)(point)).reshape(2)
        if not np.isfinite(value).all():
            value = values[np.argmin(np.linalg.norm(points - point, axis=1))]
    else:
        raise ValueError('未知挑取补偿类型')
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError('挑取补偿值无效')
    return tuple(float(v) for v in value)


def has_calibrated_z(result):
    """检查该工具是否已完成挑取下针深度 Z 标定。"""
    return isinstance(result, dict) and result.get('z_type') in ('constant', 'table', 'plane')


def uses_v3_z(result):
    return isinstance(result, dict) and (result.get('sheet') in ('v3', 'v4', 'v5', 'v6') or result.get('z_type') == 'plane')


def pick_z_entry(result, use_for_pick_z=False):
    """生产与测试模式开启开关时优先使用新标定 Z，否则沿用旧标定。"""
    if uses_v3_z(result) and (not use_for_pick_z or not has_calibrated_z(result)):
        return result.get('legacy_pick_z')
    return result


def evaluate_z(result, xy):
    """计算标定状态下的下针深度 Z（未含换针后的 offset Z 变化）。

    未标定（缺失或无 z_type）返回 None；
    constant 返回全盘最大值；
    plane 在挑取点 XY 处求平面 Z；
    table 在凸包内分段线性插值，凸包外或降维点集取最近节点（并列取最大即最高最安全）。
    """
    if not has_calibrated_z(result):
        return None
    z_type = result['z_type']
    if z_type == 'constant':
        value = result.get('z_mm')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('挑取下针 Z 值无效')
        return float(value)
    if z_type == 'plane':
        plane = result.get('z_plane')
        if not isinstance(plane, dict):
            raise ValueError('挑取下针 Z 平面缺少系数')
        coeff = [plane.get(k) for k in ('a', 'b', 'c')]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in coeff):
            raise ValueError('挑取下针 Z 平面系数无效')
        point = np.asarray(xy, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('查询 XY 坐标无效')
        a, b, c = coeff
        value = float(a * point[0] + b * point[1] + c)
        if not math.isfinite(value):
            raise ValueError('挑取下针 Z 平面结果超出数值范围')
        return value
    if z_type == 'table':
        nodes = result.get('z_nodes')
        if not isinstance(nodes, list) or not nodes:
            raise ValueError('挑取下针 Z 表节点为空')
        try:
            points = np.asarray([[float(n['x']), float(n['y'])] for n in nodes], dtype=float)
            values = np.asarray([float(n['z']) for n in nodes], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('挑取下针 Z 表节点格式无效') from exc
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or not np.isfinite(values).all():
            raise ValueError('挑取下针 Z 表节点数值无效')
        point = np.asarray(xy, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('查询 XY 坐标无效')
        if len(points) == 1:
            return float(values[0])
        try:
            interp = float(np.asarray(LinearNDInterpolator(points, values)(point)).reshape(-1)[0])
        except QhullError:
            interp = float('nan')
        if not math.isfinite(interp):
            # 凸包外或共线点集使用最近节点；若距离并列，取 Z 最大值（最高=最安全）。
            dists = np.linalg.norm(points - point, axis=1)
            dmin = float(dists.min())
            interp = float(np.max(values[dists - dmin <= 1e-9]))
        return interp
    raise ValueError('未知挑取下针 Z 类型')


def resolve_pick_z(result, xy, current_offset_z):
    """下针目标 = 标定时的模组 Z + 换针后的 Z 偏移变化量。"""
    try:
        z_calib = evaluate_z(result, xy)
        if z_calib is None:
            raise ValueError('未做有效的挑取精度下针 Z 标定')
        z_ref = result.get('z_ref')
        if type(z_ref) not in (int, float) or not math.isfinite(z_ref):
            raise ValueError('挑取下针 Z 结果缺少有效的 z_ref')
        value = float(z_calib) + (float(current_offset_z) - float(z_ref))
        if not math.isfinite(value):
            raise ValueError('挑取下针 Z 结果超出数值范围')
        return value
    except (ValueError, TypeError, OverflowError) as exc:
        raise GuardError('PICK-Z-CALIBRATION', str(exc), '挑取下针 Z', '请做挑取精度标定。') from exc


def read(path):
    path = Path(path)
    if not path.exists(): return {}
    data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(data, dict): raise ValueError('挑取补偿文件格式无效')
    return data


def save(path, tool, result):
    if tool not in (1, 2): raise ValueError('工具号无效')
    path = Path(path)
    # 先校验，避免不完整结果覆盖已有标定。
    evaluate(result, (0., 0.))
    if has_calibrated_z(result):
        evaluate_z(result, (0., 0.))
        if 'z_ref' in result:
            z_ref = result['z_ref']
            if isinstance(z_ref, bool) or not isinstance(z_ref, (int, float)) or not math.isfinite(z_ref):
                raise ValueError('挑取下针 Z 参考值 z_ref 无效')
    data = read(path)
    key = f'tool{tool}'
    if uses_v3_z(result):
        from nest_clear.calibration_chain import PICK_REFERENCES
        old = data.get(key)
        legacy = pick_z_entry(old)
        # 旧 Z 只随同一标定链保存，避免重标后把过期 Z 贴上新的谱系。
        if has_calibrated_z(legacy) and all(legacy.get(k) == result.get(k) for k in PICK_REFERENCES):
            result = dict(result, legacy_pick_z={
                k: legacy[k] for k in ('z_type', 'z_mm', 'z_nodes', 'z_ref', *PICK_REFERENCES) if k in legacy
            })
    data[key] = result
    from nest_clear.tooloffset.store import save_mapping
    return save_mapping(path, data, 'pick_compensation')
