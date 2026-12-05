"""90 工具偏移标定的对刀相机预对焦（先离焦判定+XY 聚焦 → Z 居中 → 复核焦），复用 AutoSearch。"""

from dataclasses import replace
import math

import numpy as np

from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import (
    AutoBaselineFailed,
    AutoSearch,
    VIEWS,
    _missing_tip_details,
    axis_point,
    fit_peak,
)


class ToolPrefocusSearch(AutoSearch):
    """在 90 工具偏移标定进入姿态探测前执行的预对焦状态机。

    复用 ``AutoSearch`` 的 ``search_xy`` / ``center_z`` / ``accepted`` / ``edge_ok`` 等方法，
    顺序按 12-04 用户流程：
    1. 间隙不足先抬 Z（受 ``align_clearance_mm`` 约束）；
    2. 离焦判定：两路均满足聚焦条件则跳过初次 XY 聚焦，否则执行 ``search_xy``；
    3. ``center_z``：Z 移至主对刀相机（front）竖直视野中心（下限受 ``align_clearance_mm`` 约束）；
    4. Z 居中后复核两路清晰度：若清晰度下降不合格，再执行一次 ``search_xy``。
    """

    def __init__(
        self,
        auto_config: AutoBaselineConfig,
        *,
        align_clearance_mm: float = 2.0,
        focus_ratio: float = 0.7,
        skip_edge_px: float = 3.0,
        travel=None,
        mm_per_px=None,
        station_xy_half_mm: float | None = None,
        station_z_max_mm: float = 0.0,
    ) -> None:
        cfg = replace(
            auto_config,
            min_clearance_mm=float(align_clearance_mm),
            pass_ratio=float(focus_ratio),
            fallback_ratio=float(focus_ratio),
            focus_max_px=float(skip_edge_px),
        )
        self.align_clearance_mm = float(align_clearance_mm)
        self.focus_ratio = float(focus_ratio)
        self.skip_edge_px = float(skip_edge_px)
        self.initial_focus_ok: bool | None = None
        self.skipped_initial_xy: bool = False
        self.z_centered: bool = False
        self.refocused_after_z: bool = False
        self.early_stopped_scans: int = 0
        self.last_lift_info: dict | None = None
        self.lift_count: int = 0
        self.step_history: list[dict] = []
        super().__init__(
            cfg,
            travel=travel,
            mm_per_px=mm_per_px,
            station_xy_half_mm=station_xy_half_mm,
            station_z_max_mm=station_z_max_mm,
        )

    def phase_name(self) -> str:
        return 'z_center' if self.stage == 'z_center' else 'prefocus'

    def stage_label(self) -> str:
        return 'Z 居中' if self.stage == 'z_center' else '预对焦'

    def step_accepted(self, sample) -> bool:
        if self.peaks:
            return bool(self.accepted(sample, self.focus_ratio))
        return bool(self.is_initially_focused(sample))

    def is_post_z_focused(self, sample, *, grade: str = 'pass', reference_focus: dict[str, float] | None = None) -> bool:
        del grade
        if self.peaks:
            return bool(self.accepted(sample, self.focus_ratio))
        if not self.is_initially_focused(sample):
            return False
        if reference_focus:
            for name in VIEWS:
                ref = reference_focus.get(name)
                cur = sample.views[name].get('focus')
                if ref and ref > 0 and (cur is None or cur / ref < self.focus_ratio):
                    return False
        return True

    def sweep(self, anchor, axis, lo, hi, step, skip=None):
        """单轴扫峰；已越峰且当前点 ≥ focus_ratio×峰值且识别可靠时提前结束以减少移动。"""
        count = math.ceil((hi - lo) / step - 1e-9)
        rows = []
        scan_view = self.scans[-1]['view'] if (skip is None and self.scans) else None
        for value in np.linspace(lo, hi, count + 1):
            if skip is not None and abs(value - skip) < 1e-9:
                continue
            sample = yield from self.move(axis_point(anchor, axis, value))
            rows.append(sample)
            for name in VIEWS:
                focus = sample.views[name]['focus']
                if focus is not None:
                    self.curves[name].append([sample.xyz[axis], focus])
            if scan_view is not None and len(rows) >= 3:
                complete = [s for s in rows if s.detected and all(s.views[n]['focus'] is not None for n in VIEWS)]
                if len(complete) >= 3 and sample in complete and self.edge_ok(sample, scan_view):
                    pts = [(s.xyz[axis], s.views[scan_view]['focus']) for s in complete]
                    peak, _ = fit_peak(pts, self.cfg.fit_points)
                    if (
                        peak is not None
                        and peak['value'] > 0
                        and sample.views[scan_view]['focus'] >= self.focus_ratio * peak['value']
                    ):
                        self.early_stopped_scans += 1
                        break
        return rows

    def step(self, sample):
        self.last_lift_info = None
        try:
            return super().step(sample)
        except AutoBaselineFailed as exc:
            text = str(exc)
            label = self.stage_label()
            if '预对焦' not in text and 'Z 居中' not in text:
                raise AutoBaselineFailed(f'{label}失败：{text}') from exc
            raise

    def constrain_z(self, target, *, center=False, clip_upper=False):
        current = self.current
        z = current.xyz[2]
        want = float(target[2])
        self.guard_target_z = want
        clearance = self.cone_gap()
        if clearance is not None:
            current = self.current
            threshold = self.cfg.min_clearance_mm
            floor = z + threshold - clearance
            pred_before = clearance + min(want, float(np.float32(want))) - z
            self.guard_predicted_mm = pred_before
            if min(want, float(np.float32(want))) < floor - 1e-9:
                if center and want < z and floor <= z:
                    allowed = min(z, self.wire_inside(floor, lower=True))
                    self.record_z_limit(want, allowed, '标准尖间隙下限')
                    want = allowed
                else:
                    travel_hi = self.travel[2][1]
                    rel_hi = self.initial[2] + self.cfg.z_limit_mm
                    cam_hi = self._upper_z_ceiling(current)
                    z_upper = min(travel_hi, rel_hi, cam_hi)
                    z_upper_wire = self.wire_inside(z_upper, lower=False)
                    floor_wire = self.wire_inside(floor, lower=True)
                    if floor_wire > z_upper_wire + 1e-9:
                        if travel_hi <= rel_hi and travel_hi <= cam_hi:
                            block = f'超出对刀站 Z 上限 {travel_hi:g}mm'
                        elif rel_hi <= cam_hi:
                            block = f'超出相对起点 Z 上限 ±{self.cfg.z_limit_mm:g}mm'
                        else:
                            block = '超出两路相机图像上边缘'
                        self.guard_error_kind = '间隙不足'
                        margin = self.guard_evaluation.uncertainty_margin_mm if self.guard_evaluation else 0.0
                        raise AutoBaselineFailed(
                            f'{self.stage_label()}阶段标准尖间隙不足：预测保守间隙 {pred_before:.3f}mm'
                            f'（余量 {margin:.3f}mm）低于下限 {threshold:g}mm，已尝试抬高 Z 仍受限（{block}）'
                        )
                    lifted = min(self.wire_inside(floor + 0.2, lower=True), z_upper_wire)
                    if lifted < floor_wire:
                        lifted = floor_wire
                    self.record_z_limit(want, lifted, f'{self.stage_label()}间隙不足抬升 Z')
                    pred_after = clearance + min(lifted, float(np.float32(lifted))) - z
                    self.last_lift_info = {
                        'from_z': z,
                        'requested_z': want,
                        'lifted_z': lifted,
                        'predicted_gap_before_lift_mm': pred_before,
                        'predicted_gap_mm': pred_after,
                        'reason': f'{self.stage_label()}预测间隙不足，已抬 Z 再识别',
                    }
                    self.lift_count += 1
                    want = lifted
        if want > z:
            ceiling = self._upper_z_ceiling(current)
            if max(want, float(np.float32(want))) > ceiling:
                allowed = max(z, self.wire_inside(ceiling, lower=False))
                self.record_z_limit(want, allowed, '两路相机图像上边缘')
                if clip_upper:
                    want = allowed
                else:
                    raise AutoBaselineFailed(f'{self.stage_label()}目标 Z 超出两路相机上边缘允许范围，请调整针尖起始位置')
        if clearance is not None:
            self.guard_predicted_mm = clearance + min(want, float(np.float32(want))) - z
        return axis_point(target, 2, want)

    def ensure_safe_clearance(self, sample):
        """若当前保守间隙低于 align_clearance_mm，先原地纯抬 Z 再继续。"""
        clearance = self.cone_gap()
        if clearance is not None and clearance < self.cfg.min_clearance_mm - 1e-9:
            return (yield from self.move(sample.xyz))
        return sample

    def search(self):
        self.stage = 'prefocus'
        first = yield None
        if self.initial is None:
            self.set_initial(first.xyz)
        self.origin = first.xyz
        self.check_position(first.xyz)
        self.cone_gap()
        if not first.detected:
            detail = _missing_tip_details(first)
            raise AutoBaselineFailed(f'预对焦时{detail}未识别到可靠针尖，请把针尖移进两路对刀相机视野')

        # 0) 若到达 P0 时当前间隙已低于 align_clearance_mm，先纯抬 Z 再判定/移动
        current = yield from self.ensure_safe_clearance(first)

        # 1) 离焦判定：两路均合格则跳过初次 XY 聚焦，否则沿景深轴 XY 聚焦
        self.initial_focus_ok = self.is_initially_focused(current)
        grade = 'pass'
        pre_z_focus = None
        if self.initial_focus_ok:
            self.skipped_initial_xy = True
            pre_z_focus = {n: current.views[n]['focus'] for n in VIEWS}
        else:
            self.skipped_initial_xy = False
            current, grade = yield from self.search_xy(current)

        # 2) Z 居中到主对刀相机（front）竖直视野中心（下限受 align_clearance_mm 约束）
        front_view = current.views['front']
        front_error = front_view['size'][1] / 2 - front_view['uv'][1]
        if abs(front_error) > self.cfg.z_center_tol_px:
            current = yield from self.center_z(current)
            self.z_centered = True
        else:
            self.z_centered = False

        # 3) Z 居中后复核两路清晰度：不合格则在新高度再做一次 XY 聚焦
        if self.z_centered and not self.is_post_z_focused(current, grade=grade, reference_focus=pre_z_focus):
            self.stage = 'prefocus'
            self.peaks = {}
            self.peak_samples = {name: [] for name in VIEWS}
            self.dof_widths = {}
            current = yield from self.ensure_safe_clearance(current)
            current, grade = yield from self.search_xy(current)
            self.refocused_after_z = True
        else:
            self.refocused_after_z = False

        current = yield from self.ensure_safe_clearance(current)
        self.best = current
        self.grade = grade
        self.stage = 'done'
