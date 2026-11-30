"""Signed Z clearance between the tool tip and a fixed reference cone."""

from dataclasses import dataclass
import math

import numpy as np

from .ref_cone import RefConeDetector, RefConeResult
from .trident import TridentResult, TridentTipDetector


JACOBIAN_MODE = '雅可比模式'
SCALE_MODE = '比例尺模式'
LATERAL_COLUMN = {'front': 0, 'side': 1}
DEFAULT_JOINT_RESIDUAL_PX = 3.0


def solve_joint_delta(tool_points, ref_points, jacobians):
    """Solve tip minus cone in module XYZ and return the four-component pixel RMS."""
    matrices, offsets = [], []
    for view in LATERAL_COLUMN:
        j = np.asarray(jacobians[view], dtype=float)
        tip = np.asarray(tool_points[view], dtype=float)
        ref = np.asarray(ref_points[view], dtype=float)
        if j.shape != (2, 3) or not np.isfinite(j).all():
            raise ValueError('标准尖雅可比必须为有限 2×3 矩阵')
        if tip.shape != (2,) or ref.shape != (2,) or not (np.isfinite(tip).all() and np.isfinite(ref).all()):
            raise ValueError('针尖与标准尖像素坐标必须为有限二维坐标')
        matrices.append(j)
        offsets.append(tip - ref)
    matrix, offset = np.vstack(matrices), np.concatenate(offsets)
    delta, _, rank, _ = np.linalg.lstsq(matrix, offset, rcond=None)
    if rank < 3:
        raise ValueError('两路标准尖雅可比无法解算三个模组轴')
    rms = float(np.linalg.norm(matrix @ delta - offset) / 2)
    if not np.isfinite(delta).all() or not math.isfinite(rms):
        raise ValueError('两路标准尖联合间隙无效')
    return delta, rms


def check_joint_residual(rms_px, tolerance_px):
    if rms_px > tolerance_px:
        raise ValueError(f'两路间隙不一致（联合像素残差 RMS {rms_px:.3f}px，允许 {tolerance_px:g}px）')


@dataclass(frozen=True)
class RefConeGap:
    axis_gap_px: float | None = None
    axis_gap_mm: float | None = None
    gap_z_mm: float | None = None
    diagnostic: str = ''
    mode: str = SCALE_MODE

    @property
    def ok(self):
        return self.gap_z_mm is not None


@dataclass(frozen=True)
class RefConeGapPair:
    front: RefConeGap
    side: RefConeGap

    @property
    def difference_mm(self):
        """Signed front minus side, or None if either view was rejected."""
        if not (self.front.ok and self.side.ok):
            return None
        return self.front.gap_z_mm - self.side.gap_z_mm

    def agrees(self, tolerance_mm: float):
        if not math.isfinite(tolerance_mm) or tolerance_mm < 0:
            raise ValueError('双路间隙容差必须为有限非负数')
        delta = self.difference_mm
        return delta is not None and abs(delta) <= tolerance_mm


def vertical_scale_from_dv_dz(dv_dz: float) -> float:
    """Convert the calibrated vertical Jacobian entry (px/mm) to mm/px."""
    if not math.isfinite(dv_dz) or dv_dz == 0:
        raise ValueError('dv/dZ 必须为有限非零数')
    return 1 / abs(dv_dz)


def observable_jacobian(matrix, view):
    """Select X/Z or Y/Z and reject a numerically unusable calibration."""
    j = np.asarray(matrix, dtype=float)
    if j.shape != (2, 3) or not np.all(np.isfinite(j)):
        raise ValueError('标准尖雅可比必须为有限 2×3 矩阵')
    block = j[:, (LATERAL_COLUMN[view], 2)]
    if np.linalg.cond(block) > 20:
        raise ValueError('标准尖雅可比可观测子块病态')
    return block


def measure_gap_uv(tip_uv, cone: RefConeResult, mm_per_px: float, *, view=None, jacobian=None):
    """Use the camera's observable Jacobian, or image v with a calibrated scale."""
    mode = SCALE_MODE if jacobian is None else JACOBIAN_MODE
    if not cone.ok or not cone.gap_resolvable:
        return RefConeGap(diagnostic=cone.diagnostic, mode=mode)
    if tip_uv is None or not all(map(math.isfinite, tip_uv)):
        return RefConeGap(diagnostic='未识别到可靠针尖', mode=mode)
    if not math.isfinite(mm_per_px) or mm_per_px <= 0:
        raise ValueError('竖直比例必须为有限正数（mm/px）')
    duv = np.subtract(tip_uv, cone.point_uv)
    axis_px = float(duv @ cone.axis_direction)
    if jacobian is None:
        gap_z = -duv[1] * mm_per_px
    else:
        try:
            _, gap_z = np.linalg.solve(observable_jacobian(jacobian, view), duv)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return RefConeGap(axis_px, axis_px * mm_per_px, diagnostic=str(exc), mode=mode)
    if not math.isfinite(gap_z):
        return RefConeGap(axis_px, axis_px * mm_per_px, diagnostic='Z 间隙无效', mode=mode)
    return RefConeGap(axis_px, axis_px * mm_per_px, float(gap_z), '间隙测量成功', mode)


def measure_gap(tip: TridentResult, cone: RefConeResult, mm_per_px: float, *, view=None, jacobian=None):
    result = measure_gap_uv(tip.point_uv if tip.focused else None, cone, mm_per_px,
                            view=view, jacobian=jacobian)
    if cone.ok and cone.gap_resolvable and (not tip.focused or tip.point_uv is None):
        return RefConeGap(diagnostic=tip.diagnostic, mode=result.mode)
    return result


class RefConeGapDetector:
    def __init__(self, mm_per_px: float, *, view=None, jacobian=None, tip=None, cone=None):
        self.mm_per_px = mm_per_px
        self.view = view
        self.jacobian = jacobian
        self.tip = TridentTipDetector() if tip is None else tip
        self.cone = RefConeDetector() if cone is None else cone

    def detect(self, gray) -> RefConeGap:
        return measure_gap(self.tip.detect(gray), self.cone.detect(gray), self.mm_per_px,
                           view=self.view, jacobian=self.jacobian)
