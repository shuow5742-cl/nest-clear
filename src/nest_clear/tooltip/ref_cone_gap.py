"""Offline and main-process gap measurement for trident tools and reference cones."""

from dataclasses import dataclass
import math

from .ref_cone import RefConeDetector, RefConeResult
from .trident import TridentResult, TridentTipDetector


@dataclass(frozen=True)
class RefConeGap:
    gap_px: float | None = None
    gap_mm: float | None = None
    diagnostic: str = ''

    @property
    def ok(self):
        return self.gap_mm is not None


@dataclass(frozen=True)
class RefConeGapPair:
    front: RefConeGap
    side: RefConeGap

    @property
    def difference_mm(self):
        """Signed front minus side, or None if either view was rejected."""
        if self.front.gap_mm is None or self.side.gap_mm is None:
            return None
        return self.front.gap_mm - self.side.gap_mm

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


def measure_gap(tip: TridentResult, cone: RefConeResult, mm_per_px: float) -> RefConeGap:
    """Project cone-to-tip displacement on the upward cone axis.

    The caller supplies this camera's vertical mm/px, from the Jacobian or
    an existing calibration. A negative projection stays negative.
    """
    if not math.isfinite(mm_per_px) or mm_per_px <= 0:
        raise ValueError('竖直比例必须为有限正数（mm/px）')
    if not cone.ok or not cone.gap_resolvable:
        return RefConeGap(diagnostic=cone.diagnostic)
    if not tip.focused or tip.point_uv is None:
        return RefConeGap(diagnostic=tip.diagnostic)
    gap_px = math.fsum((t - c) * d for t, c, d in
                      zip(tip.point_uv, cone.point_uv, cone.axis_direction))
    return RefConeGap(gap_px, gap_px * mm_per_px, '间隙测量成功')


class RefConeGapDetector:
    """Measure one camera using the supplied detectors or their defaults."""

    def __init__(self, mm_per_px: float, *, tip=None, cone=None):
        self.mm_per_px = mm_per_px
        self.tip = TridentTipDetector() if tip is None else tip
        self.cone = RefConeDetector() if cone is None else cone

    def detect(self, gray) -> RefConeGap:
        return measure_gap(self.tip.detect(gray), self.cone.detect(gray), self.mm_per_px)
