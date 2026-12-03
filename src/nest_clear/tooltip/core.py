"""双相机针尖对准的局部线性求解与模组坐标补偿。"""

from dataclasses import dataclass, replace
from collections.abc import Mapping, Sequence
import math
from typing import Any
import numpy as np

from nest_clear.guard import GuardError

CAMERA_DRIFT_WARN_PX = 10.0
LARGE_CAMERA_DRIFT_WARNING = "相机漂移较大，建议检查相机固定并重建基准"
MISSING_REF_CONE_WARNING = "基准缺标定尖参考，建议重建对刀基准以启用相机漂移补偿"


def _error(message: str, values: dict) -> GuardError:
    """附上实际输入与排查建议，供现场定位标定问题。"""
    actual = {k: repr(v)[:300] for k, v in values.items() if k != "exc"}
    return GuardError("TOOLTIP-INPUT", f"针尖标定参数或数据不符合要求：{message}；实际值：{actual}", "tooltip.core", "检查针尖标定数据、相机视图和参数的形状及单位")


def _array(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    """处理针尖标定数据，供对刀流程调用。
       Validate and convert a finite numeric array of the requested shape."""
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise _error(f"{name} must contain numbers", locals())
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise _error(f"{name} must contain numbers", locals()) from exc
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise _error(f"{name} must be finite with shape {shape}", locals())
    return a


def _tuple(value: object, shape: tuple[int, ...], name: str) -> tuple:
    """处理针尖标定数据，供对刀流程调用。
       Validate and freeze a vector or matrix as tuples."""
    a = _array(value, shape, name)
    return tuple(map(tuple, a.tolist())) if len(shape) == 2 else tuple(a.tolist())


@dataclass(frozen=True)
class ViewCalib:
    """Fixed camera name, target pixel and local 2×3 J in pixels/mm.

    J maps platform-frame xyz displacement to image-frame uv displacement.
    Invalid names, shapes or nonfinite values raise GuardError.
    """

    name: str  # camera identifier
    target_uv: tuple[float, float]  # image coordinates, pixels
    jacobian: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None  # pixels/mm

    width_px: float | None = None
    click: dict | bool | None = None
    manual_override: bool = False
    axis_rms_px: float | None = None
    edge_width_px: float | None = None
    override_note: str | None = None
    focus_percent: float | None = None
    focus_peak: float | None = None
    peak_confirmed: bool | None = None

    def __post_init__(self) -> None:
        """校验并冻结基准数据，供求解与 YAML 共用。"""
        if self.width_px is not None and (not np.isfinite(self.width_px) or self.width_px <= 0):
            raise _error("width_px must be positive", locals())
        if type(self.manual_override) is not bool:
            raise _error("manual_override must be a boolean", locals())
        if self.peak_confirmed is not None and type(self.peak_confirmed) is not bool:
            raise _error("peak_confirmed must be a boolean", locals())
        for attr in ("axis_rms_px", "edge_width_px", "focus_percent", "focus_peak"):
            val = getattr(self, attr)
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val) or val < 0):
                raise _error(f"{attr} must be non-negative and finite", locals())
        if self.override_note is not None and not isinstance(self.override_note, str):
            raise _error("override_note must be a string", locals())
        if not isinstance(self.name, str) or not self.name.strip():
            raise _error("view name must be a non-empty string", locals())
        object.__setattr__(self, "target_uv", _tuple(self.target_uv, (2,), "target_uv"))
        if self.jacobian is not None:
            object.__setattr__(self, "jacobian", _tuple(self.jacobian, (2, 3), "jacobian"))


@dataclass(frozen=True)
class ToolTipBaseline:
    """Baseline coordinates and views; malformed fields raise GuardError."""

    tool_name: str  # tool identifier
    p0: tuple[float, float, float]  # platform-frame xyz, mm
    views: tuple[ViewCalib, ...]  # fixed-camera calibrations
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)  # platform-frame mm
    timestamp: str = ""  # caller-defined timestamp
    note: str = ""  # caller-defined note
    jacobian_pending: bool = False
    jacobian_measured_at: str = ""
    jacobian_session: str = ""
    detector: dict[str, dict[str, str]] | None = None
    manual_override: bool = False
    baseline_rule: str | None = None
    focus_criteria: dict[str, Any] | None = None
    jacobian_quality: dict[str, Any] | None = None
    ref_cone_uv: dict[str, tuple[float, float]] | None = None
    ref_cone_frames: dict[str, Any] | None = None
    tool_offset_lineage_id: str | None = None
    baseline_chain_id: str | None = None

    def __post_init__(self) -> None:
        """校验并冻结基准数据，供求解与 YAML 共用。"""
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise _error("tool_name must be a non-empty string", locals())
        object.__setattr__(self, "p0", _tuple(self.p0, (3,), "p0"))
        object.__setattr__(self, "offset_xyz", _tuple(self.offset_xyz, (3,), "offset_xyz"))
        try:
            views = tuple(self.views)
        except TypeError as exc:
            raise _error("views 必须是相机标定序列", locals()) from exc
        if not views or any(not isinstance(v, ViewCalib) for v in views):
            raise _error("views must contain at least one ViewCalib", locals())
        if len({v.name for v in views}) != len(views):
            raise _error("duplicate view name", locals())
        object.__setattr__(self, "views", views)
        if not isinstance(self.timestamp, str) or not isinstance(self.note, str):
            raise _error("timestamp and note must be strings", locals())
        if type(self.jacobian_pending) is not bool:
            raise _error("jacobian_pending must be a boolean", locals())
        if type(self.manual_override) is not bool:
            raise _error("manual_override must be a boolean", locals())
        if not isinstance(self.jacobian_measured_at, str) or not isinstance(self.jacobian_session, str):
            raise _error("jacobian measurement metadata must be strings", locals())
        if self.baseline_rule is not None and not isinstance(self.baseline_rule, str):
            raise _error("baseline_rule must be a string", locals())
        if self.focus_criteria is not None and not isinstance(self.focus_criteria, Mapping):
            raise _error("focus_criteria must be a mapping", locals())
        if self.jacobian_quality is not None and not isinstance(self.jacobian_quality, Mapping):
            raise _error("jacobian_quality must be a mapping", locals())
        if self.ref_cone_uv is not None:
            if not isinstance(self.ref_cone_uv, Mapping) or set(self.ref_cone_uv) != {"front", "side"}:
                raise _error("ref_cone_uv must contain front and side", locals())
            object.__setattr__(self, "ref_cone_uv", {
                name: _tuple(uv, (2,), f"ref_cone_uv.{name}") for name, uv in self.ref_cone_uv.items()
            })
        for name in ("tool_offset_lineage_id", "baseline_chain_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise _error(f"{name} must be a non-empty string", locals())
        if self.ref_cone_frames is not None and not isinstance(self.ref_cone_frames, Mapping):
            raise _error("ref_cone_frames must be a mapping", locals())


@dataclass(frozen=True)
class JacobianFit:
    """Fit matrix, per-sample pixel residuals, component RMS and input condition number."""

    jacobian: np.ndarray  # pixels/mm, shape (2, 3)
    residuals_uv: np.ndarray  # measured minus fitted uv, pixels
    rms_px: float  # RMS over all residual components, pixels
    condition_number: float  # dimensionless condition number of sample matrix


def fit_view_jacobian(samples: Sequence) -> JacobianFit:
    """处理针尖标定数据，供对刀流程调用。
       Fit J from (platform xyz mm, image uv pixels) displacement pairs.

    Return a JacobianFit for uv = J @ xyz; insufficient or rank-deficient
    samples and invalid coordinates raise GuardError.
    """
    try:
        samples = list(samples)
    except TypeError as exc:
        raise _error("samples 必须是位移样本序列", locals()) from exc
    if len(samples) < 3:
        raise _error("at least three independent displacement samples are required", locals())
    try:
        if any(len(s) != 2 for s in samples):
            raise _error("each sample must be a pair (xyz, uv)", locals())
        x = np.array([_array(s[0], (3,), "sample xyz") for s in samples])
        y = np.array([_array(s[1], (2,), "sample uv") for s in samples])
    except (IndexError, TypeError) as exc:
        raise _error("each sample must be a pair (xyz, uv)", locals()) from exc
    if np.linalg.matrix_rank(x) < 3:
        raise _error("sample displacements are rank deficient; span all three axes", locals())
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coef
    return JacobianFit(
        coef.T, residual, float(np.sqrt(np.mean(residual**2))), float(np.linalg.cond(x))
    )


@dataclass(frozen=True)
class CorrectionResult:
    """Joint correction and per-view residuals and conditional axis diagnostics."""

    delta_xyz: np.ndarray  # platform-frame correction, mm
    residuals_uv: dict[str, np.ndarray]  # predicted minus requested uv, pixels
    residuals_mm: dict[str, np.ndarray]  # pseudoinverse-projected residual, mm
    condition_number: float  # weighted stacked matrix condition number
    axis_estimates: dict[str, dict[str, float]]  # conditional estimates, mm
    axis_disagreement: dict[str, float]  # max minus min per axis, mm


def solve_correction(
    observed: Mapping[str, Sequence[float]],
    baseline: ToolTipBaseline | Sequence[ViewCalib],
    *,
    weights: Mapping[str, float] | None = None,
    primary_view: str | None = None,
) -> CorrectionResult:
    """处理针尖标定数据，供对刀流程调用。
       Solve target - observed = J @ delta for platform-frame delta in mm.

    Observations are uv pixels keyed by view. Positive per-view weights and an
    optional primary view (double weight) affect the least-squares objective.
    Return residuals, condition number and conditional axis estimates. Missing
    views, invalid weights or a rank-deficient system raise GuardError.
    """
    try:
        views = baseline.views if isinstance(baseline, ToolTipBaseline) else tuple(baseline)
    except TypeError as exc:
        raise _error("baseline 必须包含相机标定序列", locals()) from exc
    if (
        not views
        or any(not isinstance(v, ViewCalib) for v in views)
        or len({v.name for v in views}) != len(views)
    ):
        raise _error("views must be nonempty and have unique names", locals())
    names = {v.name for v in views}
    if set(observed) != names:
        raise _error(
            f"observed view mismatch: missing {sorted(names - set(observed))}, "
            f"unknown {sorted(set(observed) - names)}"
        , locals())
    if weights is not None and set(weights) - names:
        raise _error("weights contain unknown views", locals())
    if primary_view is not None and primary_view not in names:
        raise _error("unknown primary_view", locals())
    matrices, targets, scales = [], [], []
    for v in views:
        if v.jacobian is None:
            raise _error("对刀基准缺少点动测量数据（雅可比），待换针对刀方案确定", locals())
        try:
            w = float((weights or {}).get(v.name, 1.0))
        except (TypeError, ValueError) as exc:
            raise _error(f"weight for {v.name} must be numeric", locals()) from exc
        if not np.isfinite(w) or w <= 0:
            raise _error(f"weight for {v.name} must be positive and finite", locals())
        # 主视图权重加倍；设备正面相机可作为主视图。
        if v.name == primary_view:
            w *= 2
        matrices.append(np.asarray(v.jacobian))
        targets.append(
            np.asarray(v.target_uv) - _array(observed[v.name], (2,), f"observed {v.name}")
        )
        scales.append(np.sqrt(w))
    a = np.vstack([j * w for j, w in zip(matrices, scales)])
    b = np.concatenate([t * w for t, w in zip(targets, scales)])
    if np.linalg.matrix_rank(a) < 3:
        raise _error(
            "view system is underdetermined or rank deficient; three axes must be observable"
        , locals())
    delta = np.linalg.lstsq(a, b, rcond=None)[0]
    residuals = {v.name: j @ delta - t for v, j, t in zip(views, matrices, targets)}
    mm = {v.name: np.linalg.pinv(j) @ residuals[v.name] for v, j in zip(views, matrices)}
    estimates, disagreements = {}, {}
    for axis, label in enumerate("xyz"):
        per_view = {}
        for v, j, t in zip(views, matrices, targets):
            col = j[:, axis]
            if np.linalg.norm(col) > np.linalg.norm(j) * 1e-10:
                # 固定另外两轴的联合解，比较两台相机对 Z 的估计。
                rem = t - j @ delta + col * delta[axis]
                per_view[v.name] = float(col @ rem / (col @ col))
        estimates[label] = per_view
        if len(per_view) >= 2:
            disagreements[label] = max(per_view.values()) - min(per_view.values())
    return CorrectionResult(
        delta, residuals, mm, float(np.linalg.cond(a)), estimates, disagreements
    )


def is_aligned(result: CorrectionResult, tol_mm: float) -> bool:
    """处理针尖标定数据，供对刀流程调用。
       Return whether max(abs(delta_xyz)) <= tol_mm; reject invalid tolerances.

    Per-axis tolerance matches independent platform axis limits; a vector norm
    would reject a correction with each individual axis within that limit.
    Residual consistency is assessed separately by check_quality.
    """
    if not np.isfinite(tol_mm) or tol_mm < 0:
        raise _error("tol_mm must be finite and non-negative", locals())
    return bool(np.max(np.abs(result.delta_xyz)) <= tol_mm)


@dataclass(frozen=True)
class QualityResult:
    """Independent model consistency and conditioning checks."""

    residuals_mm: dict[str, float]  # Euclidean norm of projected residual by view, mm
    condition_number: float  # weighted stacked matrix condition number
    residual_ok: bool  # all view norms are within the requested limit
    condition_ok: bool  # condition number is within the requested limit

    @property
    def ok(self) -> bool:
        """处理针尖标定数据，供对刀流程调用。
           Return whether both quality checks pass."""
        return self.residual_ok and self.condition_ok


def check_quality(
    result: CorrectionResult, max_residual_mm: float, max_condition: float
) -> QualityResult:
    """处理针尖标定数据，供对刀流程调用。
       Check projected residual norms (mm) and condition number independently.

    Return diagnostics without imposing an application policy. Limits must be
    finite and nonnegative, and max_condition must be at least one.
    """
    if not np.isfinite(max_residual_mm) or max_residual_mm < 0:
        raise _error("max_residual_mm must be finite and non-negative", locals())
    if not np.isfinite(max_condition) or max_condition < 1:
        raise _error("max_condition must be finite and at least one", locals())
    residuals = {name: float(np.linalg.norm(value)) for name, value in result.residuals_mm.items()}
    return QualityResult(
        residuals,
        result.condition_number,
        all(value <= max_residual_mm for value in residuals.values()),
        result.condition_number <= max_condition,
    )


@dataclass(frozen=True)
class CompensationResult:
    """Platform displacement and resulting compensation in the platform frame, mm."""

    delta_xyz: np.ndarray  # p_final - p0, mm
    offset_xyz: np.ndarray  # new compensation, mm


def compute_compensation(
    baseline: ToolTipBaseline,
    p_final: Sequence[float],
    *,
    convention: str = "target_plus_compensation",
) -> CompensationResult:
    """处理针尖标定数据，供对刀流程调用。
       Return delta and new offset in mm for the declared command convention.

    For target_plus_compensation add delta; for target_minus_compensation
    subtract delta. Invalid convention or p_final shape/values raise GuardError.
    """
    delta = _array(p_final, (3,), "p_final") - baseline.p0
    # §8：挑取坐标 = 目标 + 补偿，故新补偿 = 基准补偿 + Δ。
    # Δ = 最终模组坐标 - 基准 P0；反号约定仅为兼容原 API。
    # 相机漂移补偿（target_live = target_uv + cone_live - ref_cone_uv）只改变“对准像素”，
    # 使新针仍对准同一机架物理空间点；到位后的 p_final 仍为 PLC 实时坐标，补偿公式不变。
    if convention == "target_plus_compensation":
        sign = 1
    elif convention == "target_minus_compensation":
        sign = -1
    else:
        raise _error("convention must be target_plus_compensation or target_minus_compensation", locals())
    return CompensationResult(delta, np.asarray(baseline.offset_xyz) + sign * delta)


def apply_camera_drift(
    baseline: ToolTipBaseline,
    cone_live: Mapping[str, Sequence[float]] | None,
    scales_mm_per_px: Mapping[str, float] | None = None,
    *,
    warn_px: float = CAMERA_DRIFT_WARN_PX,
) -> tuple[ToolTipBaseline, dict[str, Any] | None]:
    """用本轮标定尖多帧中位数平移基准 target_uv，抵消对刀相机相对机架的像面漂移。

    有效目标 target_live[view] = target_uv[view] + (cone_live[view] − ref_cone_uv[view])。
    基准缺少 ref_cone_uv（旧基准）时不平移，返回 enabled=False 及提示原因。
    """
    ref_cone_map = getattr(baseline, "ref_cone_uv", None)
    if ref_cone_map is None:
        return baseline, {"enabled": False, "reason": MISSING_REF_CONE_WARNING}
    view_names = [v.name for v in baseline.views]
    if not cone_live or any(cone_live.get(name) is None for name in view_names):
        return baseline, None
    drift_px: dict[str, list[float]] = {}
    drift_mm: dict[str, list[float]] = {}
    norm_px: dict[str, float] = {}
    target_base_uv: dict[str, list[float]] = {}
    target_live_uv: dict[str, tuple[float, float]] = {}
    ref_cone_uv: dict[str, list[float]] = {}
    cone_live_uv: dict[str, list[float]] = {}
    new_views = []
    for view in baseline.views:
        name = view.name
        ref_uv = _array(baseline.ref_cone_uv[name], (2,), f"ref_cone_uv.{name}")
        live_uv = _array(cone_live[name], (2,), f"cone_live.{name}")
        du, dv = float(live_uv[0] - ref_uv[0]), float(live_uv[1] - ref_uv[1])
        drift_px[name] = [du, dv]
        norm_px[name] = float(math.hypot(du, dv))
        if scales_mm_per_px and name in scales_mm_per_px:
            scale = float(scales_mm_per_px[name])
            drift_mm[name] = [du * scale, dv * scale]
        base_uv = view.target_uv
        live_target = (float(base_uv[0] + du), float(base_uv[1] + dv))
        ref_cone_uv[name] = [float(ref_uv[0]), float(ref_uv[1])]
        cone_live_uv[name] = [float(live_uv[0]), float(live_uv[1])]
        target_base_uv[name] = [float(base_uv[0]), float(base_uv[1])]
        target_live_uv[name] = live_target
        new_views.append(replace(view, target_uv=live_target))
    max_drift_px = max(norm_px.values()) if norm_px else 0.0
    large_drift = bool(max_drift_px > warn_px)
    info: dict[str, Any] = {
        "enabled": True,
        "ref_cone_uv": ref_cone_uv,
        "cone_live_uv": cone_live_uv,
        "drift_px": drift_px,
        **({"drift_mm": drift_mm} if drift_mm else {}),
        "norm_px": norm_px,
        "max_drift_px": max_drift_px,
        "large_drift": large_drift,
        "target_base_uv": target_base_uv,
        "target_live_uv": {k: list(v) for k, v in target_live_uv.items()},
    }
    if large_drift:
        info["warning"] = LARGE_CAMERA_DRIFT_WARNING
    return replace(baseline, views=tuple(new_views)), info
