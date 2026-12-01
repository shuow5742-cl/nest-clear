"""默认值与对刀基准自动建立参数校验。"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import math

from .focus_rules import FOCUS_DEFAULTS
from nest_clear.tooltip.ref_cone_gap import (
    DEFAULT_GROSS_GAP_DIFF_MM,
    DEFAULT_GROSS_GAP_DIFF_RATIO,
    DEFAULT_GROSS_RESIDUAL_PX,
)

DEFAULT_FOCUS_AXIS = {'front': 'y', 'side': 'x'}


def _parse_focus_axis(value):
    if not isinstance(value, Mapping):
        raise ValueError('focus_axis 须为包含 front/side 的映射（取值 x 或 y）')
    unknown = set(value) - set(DEFAULT_FOCUS_AXIS)
    if unknown:
        raise ValueError(f'focus_axis 包含未知相机：{sorted(unknown)}')
    merged = dict(DEFAULT_FOCUS_AXIS)
    for cam, axis in value.items():
        if not isinstance(axis, str) or axis.lower() not in ('x', 'y'):
            raise ValueError(f'focus_axis.{cam} 须为 x 或 y')
        merged[cam] = axis.lower()
    if merged['front'] == merged['side']:
        raise ValueError('focus_axis 中正面与侧面的景深方向不能相同')
    return merged


@dataclass(frozen=True)
class AutoBaselineConfig:
    edge_margin_px: float = FOCUS_DEFAULTS['edge_margin_px']
    focus_max_px: float = FOCUS_DEFAULTS['focus_max_px']
    frames_per_view: int = 5
    scan_frames_per_view: int = 3
    focus_roi_px: int = 160
    min_focus_contrast: float = 40.0
    z_probe_mm: float = 0.2
    xy_probe_mm: float = 0.5
    z_center_tol_px: float = 15.0
    z_center_iterations: int = 4
    z_limit_mm: float = 8.0
    first_half_mm: float = 1.5
    first_step_mm: float = 0.2
    next_half_mm: float = 0.4
    next_step_mm: float = 0.05
    focus_axis: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_FOCUS_AXIS))
    line_separation_mm: float = 0.2
    extension_mm: float = 1.0
    xy_limit_mm: float = 2.0
    xy_hard_limit_mm: float = 3.0
    # off only bypasses the reference cone for simulations and tests. Production must use required.
    ref_cone_guard: str = 'required'
    min_clearance_mm: float = 0.5
    dual_gap_tolerance_mm: float = 0.15
    scale_mode_relative_tol: float = 0.03
    joint_residual_tolerance_px: float = 3.0
    gross_residual_px: float = DEFAULT_GROSS_RESIDUAL_PX
    gross_gap_diff_mm: float = DEFAULT_GROSS_GAP_DIFF_MM
    gross_gap_diff_ratio: float = DEFAULT_GROSS_GAP_DIFF_RATIO
    safety_margin_fallback_mm: float = 0.15
    approach_mm: float = 0.3
    convergence_mm: float = 0.02
    max_rounds: int = 4
    max_moves: int = 250
    max_scan_loss: float = 0.30
    retry_range_factor: float = 0.5
    fit_points: int = 5
    pass_ratio: float = 0.90
    fallback_ratio: float = 0.85
    jacobian_radius_mm: float = 0.3
    jacobian_probe_mm: float = 0.3
    jacobian_min_excitation_mm: float = 0.2
    confirm_tol_px: float = 2.0
    final_check_tol_mm: float = 0.10
    arrival_tol_mm: float = 0.01
    arrival_window_s: float = 0.10
    arrival_samples: int = 3
    arrival_jitter_mm: float = 0.01
    arrival_timeout_s: float = 2.0

    @classmethod
    def parse(cls, values):
        defaults = cls()
        # Accept the T99-B key on existing deployments.
        if isinstance(values, dict) and 'cone_agreement_mm' in values:
            if 'dual_gap_tolerance_mm' in values:
                raise ValueError('dual_gap_tolerance_mm 与旧 cone_agreement_mm 只能配置一项')
            values = {**values}
            values['dual_gap_tolerance_mm'] = values.pop('cone_agreement_mm')
        if not isinstance(values, dict) or values.keys() - {item.name for item in fields(cls)}:
            raise ValueError('须为 auto_baseline 参数映射，且仅包含已知字段')
        parsed = dict(values)
        for key, value in values.items():
            if key == 'ref_cone_guard':
                if value not in ('required', 'off'):
                    raise ValueError('ref_cone_guard 须为 required 或 off（仅仿真/测试）')
                continue
            if key == 'focus_axis':
                parsed[key] = _parse_focus_axis(value)
                continue
            default = getattr(defaults, key)
            valid = (type(value) is int if type(default) is int else type(value) in (int, float))
            if key == 'scale_mode_relative_tol' and valid and value == 0:
                continue
            if not valid or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} 须为有限正数，计数须为整数')
        cfg = cls(**parsed)
        if not 0 < cfg.fallback_ratio <= cfg.pass_ratio <= 1:
            raise ValueError('须满足 0 < fallback_ratio ≤ pass_ratio ≤ 1')
        if cfg.scale_mode_relative_tol >= 1:
            raise ValueError('scale_mode_relative_tol 须小于 1')
        if cfg.gross_gap_diff_ratio >= 1:
            raise ValueError('gross_gap_diff_ratio 须小于 1')
        if not (cfg.max_scan_loss < 1 and cfg.retry_range_factor < 1):
            raise ValueError('max_scan_loss 和 retry_range_factor 须小于 1')
        if cfg.fit_points < 3 or cfg.arrival_samples < 2 or cfg.arrival_window_s > cfg.arrival_timeout_s:
            raise ValueError('拟合至少需 3 点，到位窗口至少需 2 点且不得超过超时')
        if cfg.focus_roi_px < 100 or cfg.frames_per_view < 5 or cfg.scan_frames_per_view < 3:
            raise ValueError('ROI 须至少 100px，验证/复测每路须至少 5 帧，扫描点每路须至少 3 帧')
        if cfg.first_step_mm > cfg.first_half_mm or cfg.next_step_mm > cfg.next_half_mm:
            raise ValueError('扫描步长不得大于半宽')
        return cfg
