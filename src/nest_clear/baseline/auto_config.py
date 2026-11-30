"""默认值与对刀基准自动建立参数校验。"""

from dataclasses import dataclass, fields
import math

from .focus_rules import FOCUS_DEFAULTS


@dataclass(frozen=True)
class AutoBaselineConfig:
    edge_margin_px: float = FOCUS_DEFAULTS['edge_margin_px']
    focus_max_px: float = FOCUS_DEFAULTS['focus_max_px']
    frames_per_view: int = 5
    focus_roi_px: int = 160
    min_focus_contrast: float = 40.0
    z_probe_mm: float = 0.2
    z_center_tol_px: float = 15.0
    z_center_iterations: int = 4
    z_limit_mm: float = 8.0
    first_half_mm: float = 1.5
    first_step_mm: float = 0.1
    next_half_mm: float = 0.6
    next_step_mm: float = 0.05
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
    confirm_tol_px: float = 2.0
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
        for key, value in values.items():
            if key == 'ref_cone_guard':
                if value not in ('required', 'off'):
                    raise ValueError('ref_cone_guard 须为 required 或 off（仅仿真/测试）')
                continue
            default = getattr(defaults, key)
            valid = (type(value) is int if type(default) is int else type(value) in (int, float))
            if key == 'scale_mode_relative_tol' and valid and value == 0:
                continue
            if not valid or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} 须为有限正数，计数须为整数')
        cfg = cls(**values)
        if not 0 < cfg.fallback_ratio <= cfg.pass_ratio <= 1:
            raise ValueError('须满足 0 < fallback_ratio ≤ pass_ratio ≤ 1')
        if cfg.scale_mode_relative_tol >= 1:
            raise ValueError('scale_mode_relative_tol 须小于 1')
        if not (cfg.max_scan_loss < 1 and cfg.retry_range_factor < 1):
            raise ValueError('max_scan_loss 和 retry_range_factor 须小于 1')
        if cfg.fit_points < 3 or cfg.arrival_samples < 2 or cfg.arrival_window_s > cfg.arrival_timeout_s:
            raise ValueError('拟合至少需 3 点，到位窗口至少需 2 点且不得超过超时')
        if cfg.focus_roi_px < 100 or cfg.frames_per_view < 5:
            raise ValueError('ROI 须至少 100px，每路须至少采集 5 帧')
        if cfg.first_step_mm > cfg.first_half_mm or cfg.next_step_mm > cfg.next_half_mm:
            raise ValueError('扫描步长不得大于半宽')
        return cfg
