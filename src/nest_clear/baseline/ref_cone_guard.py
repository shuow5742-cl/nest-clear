"""Measure both cameras on the same capture used for each PLC move decision."""

from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from nest_clear.tooltip.ref_cone import RefConeDetector, RefConeResult
from nest_clear.tooltip.ref_cone_gap import (
    ClearanceEvaluation,
    DEFAULT_BASE_MARGIN_MM,
    DEFAULT_GROSS_GAP_DIFF_MM,
    DEFAULT_GROSS_GAP_DIFF_RATIO,
    DEFAULT_GROSS_RESIDUAL_PX,
    DEFAULT_JOINT_RESIDUAL_PX,
    DEFAULT_SCALE_MARGIN_MM,
    DEFAULT_SCALE_MARGIN_RATIO,
    JACOBIAN_MODE,
    SCALE_MODE,
    avg_vertical_scale_from_jacobians,
    evaluate_dual_clearance,
    measure_gap_uv,
    solve_joint_delta,
    vertical_scale_from_dv_dz,
)


@dataclass(frozen=True)
class ConeGap:
    mm: float | None
    reason: str = ''
    mode: str = JACOBIAN_MODE
    axis_gap_mm: float | None = None
    cone: RefConeResult | None = None
    tip_uv: tuple | None = None


@dataclass(frozen=True)
class ConeClearance:
    front: ConeGap
    side: ConeGap
    joint_gap_mm: float | None = None
    joint_residual_rms_px: float | None = None
    joint_error: str = ''
    avg_mm_per_px: float | None = None
    evaluation: ClearanceEvaluation | None = None

    @classmethod
    def from_views(cls, gaps, jacobians, *, mm_per_px=None):
        avg_scale = None
        if mm_per_px and all(name in mm_per_px for name in ('front', 'side')):
            avg_scale = 0.5 * (float(mm_per_px['front']) + float(mm_per_px['side']))
        if all(jacobians.get(name) is not None for name in gaps) and all(
            gap.cone is not None and gap.cone.ok and gap.cone.gap_resolvable
            and gap.tip_uv is not None for gap in gaps.values()
        ):
            try:
                delta, rms = solve_joint_delta(
                    {name: gap.tip_uv for name, gap in gaps.items()},
                    {name: gap.cone.point_uv for name, gap in gaps.items()},
                    jacobians,
                )
                avg_scale = avg_vertical_scale_from_jacobians(jacobians)
            except (ValueError, np.linalg.LinAlgError) as exc:
                return cls(**gaps, joint_error=str(exc), avg_mm_per_px=avg_scale)
            return cls(**gaps, joint_gap_mm=float(delta[2]), joint_residual_rms_px=rms, avg_mm_per_px=avg_scale)
        return cls(**gaps, avg_mm_per_px=avg_scale)

    @property
    def difference_mm(self):
        if not all(gap.mm is not None and math.isfinite(gap.mm) for gap in (self.front, self.side)):
            return None
        return abs(self.front.mm - self.side.mm)

    @property
    def mode(self):
        return SCALE_MODE if any(gap.mode == SCALE_MODE for gap in (self.front, self.side)) else JACOBIAN_MODE

    def status(self):
        data = {**asdict(self), 'mode': self.mode, 'difference_mm': self.difference_mm}
        if self.evaluation is not None:
            data['evaluation'] = self.evaluation.to_dict()
            data['conservative_gap_mm'] = self.evaluation.conservative_gap_mm
            data['uncertainty_margin_mm'] = self.evaluation.uncertainty_margin_mm
            data['raw_min_gap_mm'] = self.evaluation.raw_min_gap_mm
            data['gross_error'] = self.evaluation.gross_error
            data['gross_error_reason'] = self.evaluation.gross_error_reason
        return data

    def reproject(self, mm_per_px, jacobians):
        return self.from_views({
            name: _project(gap.cone, gap.tip_uv, mm_per_px[name], name, jacobians.get(name))
            if gap.cone is not None else gap
            for name, gap in (('front', self.front), ('side', self.side))
        }, jacobians, mm_per_px=mm_per_px)

    def evaluate(
        self,
        *,
        gross_residual_px=DEFAULT_GROSS_RESIDUAL_PX,
        gross_gap_diff_mm=DEFAULT_GROSS_GAP_DIFF_MM,
        gross_gap_diff_ratio=DEFAULT_GROSS_GAP_DIFF_RATIO,
        base_margin_mm=DEFAULT_BASE_MARGIN_MM,
        scale_margin_mm=DEFAULT_SCALE_MARGIN_MM,
        scale_margin_ratio=DEFAULT_SCALE_MARGIN_RATIO,
        avg_mm_per_px=None,
        raise_on_gross_error=True,
    ) -> ClearanceEvaluation:
        if self.joint_error:
            raise ValueError(self.joint_error)
        if self.difference_mm is None:
            missing = [f'{label}：{gap.reason or "无标准尖间隙"}' for label, gap in
                       (('正面', self.front), ('侧面', self.side))
                       if gap.mm is None or not math.isfinite(gap.mm)]
            raise ValueError('；'.join(missing))
        scale = self.avg_mm_per_px if avg_mm_per_px is None else avg_mm_per_px
        if self.mode == JACOBIAN_MODE and scale is None:
            scale = 0.0135
        return evaluate_dual_clearance(
            self.front.mm,
            self.side.mm,
            self.mode,
            joint_gap_mm=self.joint_gap_mm,
            joint_residual_rms_px=self.joint_residual_rms_px,
            avg_mm_per_px=scale,
            gross_residual_px=gross_residual_px,
            gross_gap_diff_mm=gross_gap_diff_mm,
            gross_gap_diff_ratio=gross_gap_diff_ratio,
            base_margin_mm=base_margin_mm,
            scale_margin_mm=scale_margin_mm,
            scale_margin_ratio=scale_margin_ratio,
            raise_on_gross_error=raise_on_gross_error,
        )

    def minimum(
        self,
        tolerance_mm=None,
        scale_mode_relative_tol=DEFAULT_SCALE_MARGIN_RATIO,
        *,
        joint_residual_tolerance_px=DEFAULT_JOINT_RESIDUAL_PX,
        gross_residual_px=DEFAULT_GROSS_RESIDUAL_PX,
        gross_gap_diff_mm=DEFAULT_GROSS_GAP_DIFF_MM,
        gross_gap_diff_ratio=DEFAULT_GROSS_GAP_DIFF_RATIO,
        base_margin_mm=DEFAULT_BASE_MARGIN_MM,
        scale_margin_mm=DEFAULT_SCALE_MARGIN_MM,
    ):
        del tolerance_mm, joint_residual_tolerance_px
        ev = self.evaluate(
            gross_residual_px=gross_residual_px,
            gross_gap_diff_mm=gross_gap_diff_mm,
            gross_gap_diff_ratio=gross_gap_diff_ratio,
            base_margin_mm=base_margin_mm,
            scale_margin_mm=scale_margin_mm,
            scale_margin_ratio=scale_mode_relative_tol,
            raise_on_gross_error=True,
        )
        return ev.conservative_gap_mm


def _project(cone, uv, scale, view, jacobian):
    if jacobian is not None and jacobian[1][2]:
        scale = vertical_scale_from_dv_dz(jacobian[1][2])
    gap = measure_gap_uv(uv, cone, scale, view=view, jacobian=jacobian)
    return ConeGap(gap.gap_z_mm, gap.diagnostic, gap.mode, gap.axis_gap_mm, cone,
                   tuple(uv) if uv is not None else None)


def _resolve_tip_uv(tip, total_frames, minimum):
    """获取多帧汇总针尖坐标及识别成功帧数；优先使用与搜索一致的汇总结果 uv。"""
    if 'uv' in tip:
        uv = tip['uv']
        identified = tip.get('identified_frames')
        if identified is None:
            frame_uvs = tip.get('frame_uvs') or ()
            if frame_uvs:
                identified = sum(1 for item in frame_uvs if item is not None)
            else:
                identified = total_frames if uv is not None else 0
        return (tuple(float(v) for v in uv) if uv is not None else None), int(identified)
    guard_uvs = tip.get('guard_uvs', ())
    valid = [p for p in guard_uvs if p is not None]
    identified = len(valid)
    if len(guard_uvs) == total_frames and identified >= minimum:
        return tuple(float(v) for v in np.median(valid, axis=0)), identified
    return None, identified


def _aggregate_cones(cones, minimum):
    """汇总多帧标准尖检测结果；要求至少半数以上帧有效且间隙可分辨。"""
    total = len(cones)
    valid = [c for c in cones if c.ok and c.gap_resolvable and c.point_uv is not None]
    if len(valid) >= minimum:
        points = [c.point_uv for c in valid]
        point_uv = tuple(np.median(points, axis=0).tolist())
        med_pts = [c.median_point_uv for c in valid if c.median_point_uv is not None]
        median_point_uv = tuple(float(v) for v in np.median(med_pts, axis=0)) if med_pts else None
        rep = min(valid, key=lambda c: math.hypot(c.point_uv[0] - point_uv[0], c.point_uv[1] - point_uv[1]))
        return replace(rep, point_uv=point_uv, median_point_uv=median_point_uv,
                       point_std_uv=tuple(np.std(points, axis=0).tolist()), identified_frames=len(valid))
    invalid = [c for c in cones if not (c.ok and c.gap_resolvable and c.point_uv is not None)]
    touching = [c for c in invalid if c.ok and not c.gap_resolvable]
    rep = touching[0] if touching else invalid[0]
    base_diag = rep.diagnostic or '标准尖识别失败'
    return replace(
        rep,
        gap_resolvable=False,
        identified_frames=len(valid),
        diagnostic=f'{base_diag}（识别成功 {len(valid)}/{total} 帧，要求至少 {minimum}/{total} 帧）',
    )


def measure_ref_cone(frames, tip_detections, mm_per_px, jacobians=None, *, cone_config=None) -> ConeClearance:
    """基于多帧汇总后的针尖与标准尖中位数测量双路竖直间隙。"""
    detector = RefConeDetector(cone_config)
    gaps = {}
    for name in ('front', 'side'):
        camera_frames = frames.get(name, ())
        j = (jacobians or {}).get(name)
        if not len(camera_frames):
            gaps[name] = ConeGap(None, '缺少对刀图像', SCALE_MODE if j is None else JACOBIAN_MODE)
            continue
        total_frames = len(camera_frames)
        minimum = total_frames // 2 + 1
        cone = _aggregate_cones([detector.detect(frame) for frame in camera_frames], minimum)
        tip = tip_detections.get(name, {})
        uv, identified = _resolve_tip_uv(tip, total_frames, minimum)
        if identified < minimum:
            uv = None
        gap = _project(cone, uv, mm_per_px[name], name, j)
        if cone.ok and cone.gap_resolvable and uv is None:
            gap = replace(
                gap,
                reason=f'未识别到可靠针尖（识别成功 {identified}/{total_frames} 帧，要求至少 {minimum}/{total_frames} 帧）',
            )
        gaps[name] = gap
    return ConeClearance.from_views(gaps, jacobians or {}, mm_per_px=mm_per_px)
