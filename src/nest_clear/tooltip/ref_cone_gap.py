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
DEFAULT_GROSS_RESIDUAL_PX = 15.0
DEFAULT_GROSS_GAP_DIFF_MM = 0.5
DEFAULT_GROSS_GAP_DIFF_RATIO = 0.15
DEFAULT_BASE_MARGIN_MM = 0.05
DEFAULT_SCALE_MARGIN_MM = 0.15
DEFAULT_SCALE_MARGIN_RATIO = 0.03


class ClearanceRecognitionError(ValueError):
    """Raised when dual-view readings show a gross recognition discrepancy."""


@dataclass(frozen=True)
class ClearanceEvaluation:
    mode: str
    front_gap_mm: float | None
    side_gap_mm: float | None
    joint_gap_mm: float | None = None
    joint_residual_rms_px: float | None = None
    gap_difference_mm: float | None = None
    raw_min_gap_mm: float | None = None
    uncertainty_margin_mm: float | None = None
    conservative_gap_mm: float | None = None
    avg_mm_per_px: float | None = None
    diff_limit_mm: float | None = None
    residual_limit_px: float | None = None
    gross_error: bool = False
    gross_error_reason: str = ''

    def to_dict(self) -> dict:
        return {
            'mode': self.mode,
            'front_gap_mm': self.front_gap_mm,
            'side_gap_mm': self.side_gap_mm,
            'joint_gap_mm': self.joint_gap_mm,
            'joint_residual_rms_px': self.joint_residual_rms_px,
            'gap_difference_mm': self.gap_difference_mm,
            'raw_min_gap_mm': self.raw_min_gap_mm,
            'uncertainty_margin_mm': self.uncertainty_margin_mm,
            'conservative_gap_mm': self.conservative_gap_mm,
            'avg_mm_per_px': self.avg_mm_per_px,
            'diff_limit_mm': self.diff_limit_mm,
            'residual_limit_px': self.residual_limit_px,
            'gross_error': self.gross_error,
            'gross_error_reason': self.gross_error_reason,
        }


def avg_vertical_scale_from_jacobians(jacobians) -> float:
    """Return average vertical mm/px across front and side 2x3 Jacobians."""
    scales = []
    for view in LATERAL_COLUMN:
        j = np.asarray(jacobians[view], dtype=float)
        if j.shape != (2, 3) or not np.isfinite(j).all():
            raise ValueError('标准尖雅可比必须为有限 2×3 矩阵')
        scales.append(vertical_scale_from_dv_dz(float(j[1, 2])))
    return float(sum(scales) / len(scales))


def evaluate_dual_clearance(
    front_gap_mm: float | None,
    side_gap_mm: float | None,
    mode: str,
    *,
    joint_gap_mm: float | None = None,
    joint_residual_rms_px: float | None = None,
    avg_mm_per_px: float | None = None,
    gross_residual_px: float = DEFAULT_GROSS_RESIDUAL_PX,
    gross_gap_diff_mm: float = DEFAULT_GROSS_GAP_DIFF_MM,
    gross_gap_diff_ratio: float = DEFAULT_GROSS_GAP_DIFF_RATIO,
    base_margin_mm: float = DEFAULT_BASE_MARGIN_MM,
    scale_margin_mm: float = DEFAULT_SCALE_MARGIN_MM,
    scale_margin_ratio: float = DEFAULT_SCALE_MARGIN_RATIO,
    raise_on_gross_error: bool = True,
) -> ClearanceEvaluation:
    """Compute conservative clearance and check only for gross recognition errors."""
    if front_gap_mm is None or side_gap_mm is None or not (
        math.isfinite(front_gap_mm) and math.isfinite(side_gap_mm)
    ):
        raise ValueError('缺少有效的双路标准尖间隙')
    front_val = float(front_gap_mm)
    side_val = float(side_gap_mm)
    gap_diff = abs(front_val - side_val)
    single_min = min(front_val, side_val)
    diff_limit = max(float(gross_gap_diff_mm), float(gross_gap_diff_ratio) * max(0.0, single_min))

    res_bad = False
    diff_bad = gap_diff > diff_limit + 1e-9
    residual_limit = None
    joint_val = None
    rms_val = None
    scale_val = None

    if mode == JACOBIAN_MODE:
        if joint_gap_mm is None or joint_residual_rms_px is None or not (
            math.isfinite(joint_gap_mm) and math.isfinite(joint_residual_rms_px)
        ):
            raise ValueError('缺少两路标准尖联合间隙')
        if avg_mm_per_px is None or not math.isfinite(avg_mm_per_px) or avg_mm_per_px <= 0:
            raise ValueError('缺少有效的双路平均竖直比例（mm/px）')
        joint_val = float(joint_gap_mm)
        rms_val = float(joint_residual_rms_px)
        scale_val = float(avg_mm_per_px)
        residual_limit = float(gross_residual_px)
        res_bad = rms_val > residual_limit + 1e-9
        raw_min = min(front_val, side_val, joint_val)
        margin = float(base_margin_mm) + rms_val * scale_val
    else:
        raw_min = single_min
        margin = float(scale_margin_mm) + float(scale_margin_ratio) * max(0.0, raw_min)

    conservative = raw_min - margin
    gross_error = res_bad or diff_bad
    reason = ''
    if res_bad and diff_bad:
        reason = (
            f'疑似识别错误（联合像素残差 RMS {rms_val:.2f}px > {residual_limit:g}px，'
            f'且两路单路间隙相差 {gap_diff:.3f}mm > {diff_limit:.3f}mm）'
        )
    elif res_bad:
        reason = f'疑似识别错误（联合像素残差 RMS {rms_val:.2f}px > {residual_limit:g}px）'
    elif diff_bad:
        reason = f'疑似识别错误（两路单路间隙相差 {gap_diff:.3f}mm > {diff_limit:.3f}mm）'

    evaluation = ClearanceEvaluation(
        mode=mode,
        front_gap_mm=front_val,
        side_gap_mm=side_val,
        joint_gap_mm=joint_val,
        joint_residual_rms_px=rms_val,
        gap_difference_mm=gap_diff,
        raw_min_gap_mm=raw_min,
        uncertainty_margin_mm=margin,
        conservative_gap_mm=conservative,
        avg_mm_per_px=scale_val,
        diff_limit_mm=diff_limit,
        residual_limit_px=residual_limit,
        gross_error=gross_error,
        gross_error_reason=reason,
    )
    if gross_error and raise_on_gross_error:
        raise ClearanceRecognitionError(reason)
    return evaluation


class OnlineJacobianEstimator:
    """Prior-regularized recursive least squares updater for both 2x3 view Jacobians."""

    def __init__(
        self,
        *,
        prior_weight: float = 0.01,
        innovation_gate_px: float = DEFAULT_GROSS_RESIDUAL_PX,
    ) -> None:
        self.prior_weight = float(prior_weight)
        self.innovation_gate_px = float(innovation_gate_px)
        self._prior: dict[str, np.ndarray] = {}
        self._current: dict[str, np.ndarray] = {}
        self._theta: dict[str, np.ndarray] = {}
        self._H: dict[str, np.ndarray] = {}
        self._g: dict[str, np.ndarray] = {}
        self._p0: np.ndarray | None = None
        self._uv0: dict[str, np.ndarray] = {}
        self._history: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
        self._last_key: tuple | None = None
        self._absorbed_count: int = 0

    @property
    def initialized(self) -> bool:
        return bool(self._current)

    @property
    def jacobians(self) -> dict[str, np.ndarray]:
        return {view: self._current[view].copy() for view in self._current}

    def _sample_key(self, xyz, tip_uvs) -> tuple:
        return (
            tuple(float(v) for v in xyz),
            tuple(float(v) for v in tip_uvs['front']),
            tuple(float(v) for v in tip_uvs['side']),
        )

    def _valid_sample(self, xyz, tip_uvs) -> bool:
        if xyz is None or len(xyz) != 3 or not all(math.isfinite(float(v)) for v in xyz):
            return False
        for view in LATERAL_COLUMN:
            uv = tip_uvs.get(view) if isinstance(tip_uvs, dict) else None
            if uv is None or len(uv) != 2 or not all(math.isfinite(float(v)) for v in uv):
                return False
        return True

    def _solve_view(self, view: str, H: np.ndarray, g: np.ndarray) -> np.ndarray:
        reg = np.diag([self.prior_weight, self.prior_weight, self.prior_weight, 0.0])
        theta_prior = np.vstack([self._prior[view].T, np.zeros((1, 2))])
        return np.linalg.solve(H + reg, g + reg @ theta_prior)

    def _absorb(self, xyz: np.ndarray, tip_uvs: dict[str, np.ndarray], weight: float, *, gate: bool) -> bool:
        if self._p0 is None:
            self._p0 = xyz.copy()
            self._uv0 = {view: tip_uvs[view].copy() for view in LATERAL_COLUMN}
        x = np.append(xyz - self._p0, 1.0)
        updated = False
        for view in LATERAL_COLUMN:
            y = tip_uvs[view] - self._uv0[view]
            if gate and self._absorbed_count >= 1:
                pred = self._theta[view].T @ x
                if float(np.linalg.norm(y - pred)) > self.innovation_gate_px:
                    continue
            H_new = self._H[view] + weight * np.outer(x, x)
            g_new = self._g[view] + weight * np.outer(x, y)
            try:
                theta_new = self._solve_view(view, H_new, g_new)
                jac_new = theta_new[:3, :].T
                observable_jacobian(jac_new, view)
            except (ValueError, np.linalg.LinAlgError):
                continue
            self._H[view] = H_new
            self._g[view] = g_new
            self._theta[view] = theta_new
            self._current[view] = jac_new
            updated = True
        if updated:
            self._absorbed_count += 1
        return updated

    def set_prior(self, matrices: dict[str, np.ndarray], samples=()) -> dict[str, np.ndarray]:
        validated = {}
        for view in LATERAL_COLUMN:
            m = np.asarray(matrices[view], dtype=float)
            observable_jacobian(m, view)
            validated[view] = m.copy()
        self._prior = validated
        self._current = {view: m.copy() for view, m in validated.items()}
        self._theta = {view: np.vstack([m.T, np.zeros((1, 2))]) for view, m in validated.items()}
        self._H = {view: np.zeros((4, 4), dtype=float) for view in LATERAL_COLUMN}
        self._g = {view: np.zeros((4, 2), dtype=float) for view in LATERAL_COLUMN}
        self._p0 = None
        self._uv0 = {}
        self._absorbed_count = 0
        self._last_key = None

        seed_samples = []
        if samples:
            for xyz, tip_uvs in samples:
                if self._valid_sample(xyz, tip_uvs):
                    seed_samples.append((
                        np.asarray(xyz, dtype=float),
                        {view: np.asarray(tip_uvs[view], dtype=float) for view in LATERAL_COLUMN},
                    ))
        elif self._history:
            seed_samples = list(self._history)

        for xyz_arr, uv_map in seed_samples:
            self._absorb(xyz_arr, uv_map, 1.0, gate=False)
            self._last_key = self._sample_key(xyz_arr, uv_map)
        return self.jacobians

    def update(self, xyz, tip_uvs, *, weight: float = 1.0) -> bool:
        if not self._valid_sample(xyz, tip_uvs):
            return False
        key = self._sample_key(xyz, tip_uvs)
        if key == self._last_key:
            return False
        xyz_arr = np.asarray(xyz, dtype=float)
        uv_map = {view: np.asarray(tip_uvs[view], dtype=float) for view in LATERAL_COLUMN}
        self._last_key = key
        self._history.append((xyz_arr, uv_map))
        if not self._current:
            return False
        return self._absorb(xyz_arr, uv_map, float(weight), gate=True)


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
