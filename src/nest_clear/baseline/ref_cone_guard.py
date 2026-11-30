"""Measure both cameras on the same capture used for each PLC move decision."""

from dataclasses import asdict, dataclass
import math

from nest_clear.tooltip.ref_cone import RefConeDetector, RefConeResult
from nest_clear.tooltip.ref_cone_gap import (
    JACOBIAN_MODE, SCALE_MODE, measure_gap_uv, vertical_scale_from_dv_dz,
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
        return ConeClearance(**{
            name: _project(gap.cone, gap.tip_uv, mm_per_px[name], name, jacobians.get(name))
            if gap.cone is not None else gap
            for name, gap in (('front', self.front), ('side', self.side))
        })

    def minimum(self, tolerance_mm):
        delta = self.difference_mm
        if delta is None:
            missing = [f'{label}：{gap.reason or "无标准尖间隙"}' for label, gap in
                       (('正面', self.front), ('侧面', self.side))
                       if gap.mm is None or not math.isfinite(gap.mm)]
            raise ValueError('；'.join(missing))
        if delta > tolerance_mm + 1e-9:
            raise ValueError(f'两路间隙不一致（标准尖间隙相差 {delta:.3f}mm，允许 {tolerance_mm:g}mm）')
        return min(self.front.mm, self.side.mm)


def _project(cone, uv, scale, view, jacobian):
    if jacobian is not None and jacobian[1][2]:
        scale = vertical_scale_from_dv_dz(jacobian[1][2])
    gap = measure_gap_uv(uv, cone, scale, view=view, jacobian=jacobian)
    return ConeGap(gap.gap_z_mm, gap.diagnostic, gap.mode, gap.axis_gap_mm, cone,
                   tuple(uv) if uv is not None else None)


def measure_ref_cone(frames, tip_detections, mm_per_px, jacobians=None) -> ConeClearance:
    """Measure a synchronized tip and cone from each camera's middle frame."""
    detector = RefConeDetector()
    gaps = {}
    for name in ('front', 'side'):
        camera_frames = frames.get(name, ())
        j = (jacobians or {}).get(name)
        if not len(camera_frames):
            gaps[name] = ConeGap(None, '缺少对刀图像', SCALE_MODE if j is None else JACOBIAN_MODE)
            continue
        index = len(camera_frames) // 2
        cone = detector.detect(camera_frames[index])
        tip = tip_detections.get(name, {})
        guard_uvs = tip.get('guard_uvs', ())
        uv = guard_uvs[index] if len(guard_uvs) == len(camera_frames) else None
        gaps[name] = _project(cone, uv, mm_per_px[name], name, j)
    return ConeClearance(**gaps)
