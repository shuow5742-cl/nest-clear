"""Measure both cameras on the same capture used for each PLC move decision."""

from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from nest_clear.tooltip.ref_cone import RefConeDetector, RefConeResult
from nest_clear.tooltip.ref_cone_gap import (
    DEFAULT_JOINT_RESIDUAL_PX, JACOBIAN_MODE, SCALE_MODE, check_joint_residual,
    measure_gap_uv, solve_joint_delta, vertical_scale_from_dv_dz,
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

    @classmethod
    def from_views(cls, gaps, jacobians):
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
            except (ValueError, np.linalg.LinAlgError) as exc:
                return cls(**gaps, joint_error=str(exc))
            return cls(**gaps, joint_gap_mm=float(delta[2]), joint_residual_rms_px=rms)
        return cls(**gaps)

    @property
    def difference_mm(self):
        if not all(gap.mm is not None and math.isfinite(gap.mm) for gap in (self.front, self.side)):
            return None
        return abs(self.front.mm - self.side.mm)

    @property
    def mode(self):
        return SCALE_MODE if any(gap.mode == SCALE_MODE for gap in (self.front, self.side)) else JACOBIAN_MODE

    def status(self):
        return {**asdict(self), 'mode': self.mode, 'difference_mm': self.difference_mm}

    def reproject(self, mm_per_px, jacobians):
        return self.from_views({
            name: _project(gap.cone, gap.tip_uv, mm_per_px[name], name, jacobians.get(name))
            if gap.cone is not None else gap
            for name, gap in (('front', self.front), ('side', self.side))
        }, jacobians)

    def minimum(self, tolerance_mm, scale_mode_relative_tol=0., *,
                joint_residual_tolerance_px=DEFAULT_JOINT_RESIDUAL_PX):
        if self.joint_error:
            raise ValueError(self.joint_error)
        if self.joint_gap_mm is not None:
            check_joint_residual(self.joint_residual_rms_px, joint_residual_tolerance_px)
            return self.joint_gap_mm
        delta = self.difference_mm
        if delta is None:
            missing = [f'{label}：{gap.reason or "无标准尖间隙"}' for label, gap in
                       (('正面', self.front), ('侧面', self.side))
                       if gap.mm is None or not math.isfinite(gap.mm)]
            raise ValueError('；'.join(missing))
        gap_mm = min(self.front.mm, self.side.mm)
        if self.mode == JACOBIAN_MODE:
            raise ValueError('缺少两路标准尖联合间隙')
        tolerance_mm += scale_mode_relative_tol * max(0., gap_mm)
        if delta > tolerance_mm + 1e-9:
            raise ValueError(f'两路间隙不一致（标准尖间隙相差 {delta:.3f}mm，允许 {tolerance_mm:g}mm）')
        return gap_mm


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
        point_uv = tuple(float(v) for v in np.median([c.point_uv for c in valid], axis=0))
        med_pts = [c.median_point_uv for c in valid if c.median_point_uv is not None]
        median_point_uv = tuple(float(v) for v in np.median(med_pts, axis=0)) if med_pts else None
        rep = min(valid, key=lambda c: math.hypot(c.point_uv[0] - point_uv[0], c.point_uv[1] - point_uv[1]))
        return replace(rep, point_uv=point_uv, median_point_uv=median_point_uv)
    invalid = [c for c in cones if not (c.ok and c.gap_resolvable and c.point_uv is not None)]
    touching = [c for c in invalid if c.ok and not c.gap_resolvable]
    rep = touching[0] if touching else invalid[0]
    base_diag = rep.diagnostic or '标准尖识别失败'
    return replace(
        rep,
        gap_resolvable=False,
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
    return ConeClearance.from_views(gaps, jacobians or {})
