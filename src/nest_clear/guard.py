"""定义统一守卫错误，供配置、通信及后续流程报告可定位的问题。"""

import math
from typing import Sequence


class GuardError(Exception):
    """保存错误码、现象、位置和排查建议，供调用方记录和展示。"""

    def __init__(self, code: str, what: str, where: str, hint: str) -> None:
        """保存四项诊断信息，便于日志和人工排查使用。"""
        self.code = code
        self.what = what
        self.where = where
        self.hint = hint
        super().__init__(code, what, where, hint)

    def __str__(self) -> str:
        """用中文分行展示诊断信息，便于现场人员直接阅读。"""
        return (
            f"错误码：{self.code}\n发生了什么：{self.what}\n"
            f"位置：{self.where}\n排查建议：{self.hint}"
        )


def diagnostic(error, *, code="INTERNAL-ERROR", where="算法流程", hint="检查相关设备和程序日志后重试。"):
    """将 GuardError 或工作线程传回的错误文本转为可序列化诊断。"""
    if isinstance(error, GuardError):
        return {"reason_code": error.code, "what": error.what, "where": error.where, "hint": error.hint}
    value = str(error or "未知错误")
    parsed = {}
    for line in value.splitlines():
        for prefix, field in (("错误码：", "reason_code"), ("发生了什么：", "what"), ("位置：", "where"), ("排查建议：", "hint")):
            if line.startswith(prefix):
                parsed[field] = line[len(prefix):].strip()
    return {"reason_code": parsed.get("reason_code") or code, "what": parsed.get("what") or value,
            "where": parsed.get("where") or where, "hint": parsed.get("hint") or hint}


def format_pose(pose):
    """Format coordinates for human-readable diagnostics without changing their values."""
    try:
        return '(' + ', '.join(f'{float(value):.3f}' for value in pose) + ')'
    except (TypeError, ValueError, OverflowError):
        return str(pose)


def station_travel(
    origin_xyz: Sequence[float],
    xy_half: float = 3.0,
    z_max: float = 0.0,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """构造对刀站允许范围：X0±xy_half、Y0±xy_half、(-inf, z_max]；Z 下限交由防撞守卫。"""
    if len(origin_xyz) != 3 or not all(math.isfinite(float(v)) for v in origin_xyz):
        raise GuardError(
            "POSITION-TRAVEL",
            f"对刀站起点坐标 {format_pose(origin_xyz)} 无效或不是有限数",
            "对刀站允许范围",
            "检查 PLC 实时坐标读取是否正常。",
        )
    xy_half = float(xy_half)
    z_max = float(z_max)
    if z_max == 0.0:
        z_max = 0.0
    if not math.isfinite(xy_half) or xy_half <= 0 or not math.isfinite(z_max):
        raise GuardError(
            "CONFIG-INVALID",
            f"对刀站范围参数无效：xy_half={xy_half}, z_max={z_max}",
            "tool_calibration",
            "检查 station_xy_half_mm 与 station_z_max_mm 配置。",
        )
    x0, y0, _ = (float(v) for v in origin_xyz)
    return ((x0 - xy_half, x0 + xy_half), (y0 - xy_half, y0 + xy_half), (-math.inf, z_max))


def guard_station_travel(
    position: Sequence[float],
    travel: tuple[tuple[float, ...], ...],
    where: str,
) -> None:
    """检查坐标是否在 station_travel 返回的对刀站范围内，并报告越界轴与数值。"""
    if len(position) != 3 or len(travel) != 3:
        raise GuardError(
            "POSITION-TRAVEL",
            f"坐标 {format_pose(position)} 超出对刀站允许范围",
            where,
            "检查对刀站起点与目标坐标。",
        )
    xy_half = 0.5 * (float(travel[0][1]) - float(travel[0][0]))
    z_max = float(travel[2][1])
    if z_max == 0.0:
        z_max = 0.0
    bad: list[str] = []
    for axis, value, (lo, hi) in zip(("X", "Y", "Z"), position, travel):
        if not math.isfinite(value):
            bad.append(f"{axis}={value}")
        elif not lo <= value <= hi:
            if lo == -math.inf:
                bad.append(f"{axis}={value:.3f} (允许 ≤ {hi:g})")
            else:
                bad.append(f"{axis}={value:.3f} (允许 [{lo:.3f}, {hi:.3f}])")
    if bad:
        raise GuardError(
            "POSITION-TRAVEL",
            f"坐标 {format_pose(position)} 超出对刀站允许范围（起点 X0±{xy_half:g}/Y0±{xy_half:g}，Z≤{z_max:g}）：{', '.join(bad)}",
            where,
            "请确认模组位于对刀站起点允许范围内且 Z 不超过上限。",
        )

