"""PLC 逐点推进的对刀基准搜索。拟合只使用采样时的实际模组坐标。"""

from dataclasses import dataclass, replace
import logging
import math

import numpy as np

from nest_clear.baseline.ref_cone_guard import ConeClearance
from nest_clear.baseline.focus_rules import CAMERA_AXES, is_near_edge
from nest_clear.guard import GuardError, station_travel
from nest_clear.plan.scan_path import guard_position
from nest_clear.tooltip import fit_view_jacobian
from nest_clear.tooltip.jacobian_quality import MAX_CONDITION, check_station_jacobians
from nest_clear.tooltip.ref_cone_gap import (
    ClearanceEvaluation,
    OnlineJacobianEstimator,
    observable_jacobian,
)

logger = logging.getLogger(__name__)

VIEWS = ('front', 'side')
AXIS_INDEX = {'x': 0, 'y': 1}
AXIS_NAME = {0: 'x', 1: 'y'}


class AutoBaselineFailed(Exception):
    """可诊断的业务失败，PLC 回 131。"""


@dataclass(frozen=True)
class Sample:
    xyz: tuple
    views: dict
    clearance: ConeClearance | None = None

    @property
    def detected(self):
        return all(self.views[name]['uv'] is not None for name in VIEWS)


def axis_point(xyz, axis, value):
    point = list(xyz)
    point[axis] = float(value)
    return tuple(point)


def fit_peak(points, count):
    """Return position/value/fit diagnostics, or a direction to extend."""
    points = sorted(points)
    if len(points) < 3:
        return None, 0
    x, y = np.asarray(points, dtype=float).T
    highest = np.flatnonzero(y == y.max())
    best = int(highest[len(highest) // 2])
    if best == 0 or best == len(x) - 1:
        return None, -1 if best == 0 else 1
    # Eight-bit quantization can produce a flat top. Include both shoulders
    # of a local plateau in the fit even when it spans several sample points.
    low, high = best, best
    while low > 0 and y[low - 1] == y[best]:
        low -= 1
    while high + 1 < len(y) and y[high + 1] == y[best]:
        high += 1
    if low == 0 or high == len(y) - 1:
        return None, 0 if low == 0 and high == len(y) - 1 else -1 if low == 0 else 1
    start = min(low - 1, max(0, min(best - count // 2, len(x) - count)))
    stop = min(len(x), max(high + 2, start + count))
    center = float(x[best])
    dx = x[start:stop] - center
    if len(np.unique(dx)) < 3:
        return None, 0
    a, b, c = map(float, np.polynomial.polynomial.polyfit(dx, y[start:stop], 2)[::-1])
    if a >= 0:
        return None, 0
    peak = -b / (2 * a)
    if not x[low - 1] <= center + peak <= x[high + 1]:
        return None, 0
    return {'position': center + peak, 'value': c + b * peak + a * peak**2,
            'center': center, 'coefficients': [a, b, c], 'points': points[start:stop]}, 0


def estimate_peak_fwhm(peak):
    """根据拟合抛物线估计半高宽（FWHM，mm）；无法估计时返回 None。"""
    if not peak:
        return None
    coeffs = peak.get('coefficients')
    value = peak.get('value')
    if not coeffs or len(coeffs) != 3 or value is None or value <= 0:
        return None
    a = float(coeffs[0])
    if a >= 0 or not math.isfinite(a):
        return None
    fwhm = math.sqrt(-2.0 * float(value) / a)
    return fwhm if math.isfinite(fwhm) and fwhm > 0 else None


def _missing_tip_details(sample, names=VIEWS):
    """格式化未识别到可靠针尖的相机及多帧成功数说明。"""
    parts = []
    for name in names:
        view = sample.views[name]
        if view['uv'] is None:
            label = CAMERA_AXES[name]['label']
            total = view.get('total_frames') or len(view.get('frame_uvs') or ())
            ident = view.get('identified_frames')
            if total and ident is not None:
                parts.append(f'{label}（识别成功 {ident}/{total} 帧）')
            else:
                parts.append(label)
    return '、'.join(parts)


class AutoSearch:
    def __init__(
        self,
        config,
        travel=None,
        mm_per_px=None,
        *,
        station_xy_half_mm=None,
        station_z_max_mm=0.0,
        align_clearance_mm=2.0,
    ):
        self.cfg = config
        self.travel = travel
        self.station_xy_half_mm = float(config.xy_hard_limit_mm if station_xy_half_mm is None else station_xy_half_mm)
        self.station_z_max_mm = float(station_z_max_mm)
        self.align_clearance_mm = float(align_clearance_mm)
        self.stage = 'prepare'
        self.round = 0
        self.moves = 0
        self.initial = None
        self.current = None
        self.mm_per_px = mm_per_px or {n: .0135 for n in VIEWS}
        self.vertical_slopes = {}
        self.guard_jacobians = {}
        self.jacobian_estimator = OnlineJacobianEstimator(innovation_gate_px=config.gross_residual_px)
        self.guard_target_z = None
        self.guard_predicted_mm = None
        self.guard_evaluation: ClearanceEvaluation | None = None
        self.guard_error_kind = ''
        self.z_constraints = []
        self.lift_count = 0
        self.last_lift_info: dict | None = None
        self.origin = None
        self.z_travel_mm = 0.0
        self.peak_samples = {name: [] for name in VIEWS}
        self.peaks = {}
        self.dof_widths = {}
        self.scans = []
        self.rounds = []
        self.curves = {}
        self.samples = []
        self.best = None
        self.grade = None
        self.jacobian = {}
        self.jacobian_quality = None
        self.last_verify = None
        self.last_scan_event = None
        self.verifications = []
        self.generator = self.search()
        self.target = next(self.generator)

    def focus_axis_name(self, name):
        return self.cfg.focus_axis[name]

    def focus_axis_index(self, name):
        return AXIS_INDEX[self.focus_axis_name(name)]

    def step(self, sample):
        self.last_lift_info = None
        self.guard_target_z = self.guard_predicted_mm = None
        self.guard_evaluation = None
        self.guard_error_kind = ''
        self.last_verify = None
        self.last_scan_event = None
        sample = self.update_guard_jacobians(sample)
        self.current = sample
        try:
            self.target = self.generator.send(sample)
        except StopIteration:
            self.target = None
        return self.target

    def set_initial(self, point):
        if self.initial is None:
            self.initial = tuple(float(v) for v in point)
        if self.travel is None:
            self.travel = station_travel(
                self.initial,
                xy_half=self.station_xy_half_mm,
                z_max=self.station_z_max_mm,
            )

    def check_position(self, point):
        if self.travel is None:
            self.set_initial(point)
        try:
            guard_position(point, self.travel, '对刀基准自动建立')
        except GuardError as exc:
            raise AutoBaselineFailed(f'{exc.what}，请将针尖移回行程内再重试') from exc
        if self.initial and abs(point[2] - self.initial[2]) > self.cfg.z_limit_mm + 1e-8:
            raise AutoBaselineFailed(f'Z 超出起点 ±{self.cfg.z_limit_mm:g}mm，请先将针尖点动到主相机画面中央')
        # PLC transmits REAL32. Account for at most half a register ULP
        # per axis at an otherwise valid endpoint, e.g. a search-disk rim.
        xy_roundoff = math.hypot(*(float(np.spacing(np.float32(abs(v)))) / 2 for v in point[:2]))
        if self.origin and math.dist(point[:2], self.origin[:2]) > self.cfg.xy_limit_mm + xy_roundoff + 1e-8:
            raise AutoBaselineFailed(f'超出 XY 搜索范围 {self.cfg.xy_limit_mm:g}mm，请先将针尖移近两路焦点')

    def check_hard_xy(self, target):
        if self.initial is None:
            raise AutoBaselineFailed('缺少起点实际坐标，请重新发起自动建立')
        limit = self.cfg.xy_hard_limit_mm
        # Check both the planned target and the exact REAL32 coordinates the PLC will receive.
        bad = [
            f'{axis}={v:.3f} (起点 {start:.3f}±{limit:g})'
            for axis, v, start in zip(('X', 'Y'), target[:2], self.initial[:2])
            if abs(v - start) > limit or abs(float(np.float32(v)) - start) > limit
        ]
        if bad:
            z_max = 0.0 if self.station_z_max_mm == 0.0 else self.station_z_max_mm
            raise AutoBaselineFailed(
                f'目标超出起点 ±{limit:g}mm 安全范围（超出对刀站允许范围（起点 X0±{limit:g}/Y0±{limit:g}，Z≤{z_max:g}）：{", ".join(bad)}），请将工具移近焦点后重试'
            )

    def cone_gap(self):
        if self.cfg.ref_cone_guard == 'off':
            return None
        if self.current.clearance is None:
            raise AutoBaselineFailed('缺少本次标准尖采样，请确认两路相机画面')
        try:
            ev = self.current.clearance.evaluate(
                gross_residual_px=self.cfg.gross_residual_px,
                gross_gap_diff_mm=self.cfg.gross_gap_diff_mm,
                gross_gap_diff_ratio=self.cfg.gross_gap_diff_ratio,
                scale_margin_mm=self.cfg.safety_margin_fallback_mm,
                scale_margin_ratio=self.cfg.scale_mode_relative_tol,
                raise_on_gross_error=False,
            )
        except ValueError as exc:
            self.guard_error_kind = '识别缺失'
            raise AutoBaselineFailed(f'{exc}，请检查两路标准尖视野和识别状态') from exc
        self.guard_evaluation = ev
        self.current = replace(self.current, clearance=replace(self.current.clearance, evaluation=ev))
        if ev.gross_error:
            self.guard_error_kind = '疑似识别错误'
            raise AutoBaselineFailed(f'{ev.gross_error_reason}，请检查两路标准尖与针尖视野和识别状态')
        return ev.conservative_gap_mm

    def update_guard_jacobians(self, sample):
        """Online RLS update of both 2x3 guard Jacobians before clearance evaluation."""
        if sample is None or not sample.detected:
            return sample
        tip_uvs = {name: sample.views[name]['uv'] for name in VIEWS}
        self.jacobian_estimator.update(sample.xyz, tip_uvs)
        if self.jacobian_estimator.initialized:
            self.guard_jacobians = self.jacobian_estimator.jacobians
            if sample.clearance is not None:
                sample = replace(
                    sample,
                    clearance=sample.clearance.reproject(self.mm_per_px, self.guard_jacobians),
                )
        return sample

    def set_guard_jacobians(self, matrices, *, samples=()):
        for name in VIEWS:
            observable_jacobian(matrices[name], name)
        seed = [
            (s.xyz, {name: s.views[name]['uv'] for name in VIEWS})
            for s in samples
            if s is not None and s.detected
        ]
        self.guard_jacobians = self.jacobian_estimator.set_prior(matrices, seed)
        if self.current is not None and self.current.clearance is not None:
            self.current = replace(
                self.current,
                clearance=self.current.clearance.reproject(self.mm_per_px, self.guard_jacobians),
            )

    def _upper_z_ceiling(self, current):
        ceilings = []
        for name in VIEWS:
            uv = current.views[name]['uv']
            if uv is None:
                detail = _missing_tip_details(current, (name,))
                raise AutoBaselineFailed(f'{detail}未识别到针尖，无法预测 Z 上限，请调整视野')
            # Before the first Z probe, assume motion toward the top edge in
            # both views at their calibrated pixel/mm scale.
            slope = self.vertical_slopes.get(name, -1 / self.mm_per_px[name])
            margin = uv[1] - self.cfg.edge_margin_px
            ceiling = current.xyz[2] + max(0., margin) / -slope if slope < 0 else current.xyz[2] if margin < 0 else math.inf
            ceilings.append(ceiling)
        return min(ceilings)

    def _lift_z_for_clearance(self, target, *, center=False):
        """间隙不足时保持 XY 抬 Z，留出 0.2 mm 余量后重新识别；最多连续抬 2 次。"""
        lifts = 0
        lifted_z_travel = 0.0
        while True:
            current = self.current
            z = current.xyz[2]
            want = float(target[2])
            self.guard_target_z = want
            clearance = self.cone_gap()
            if clearance is None:
                return target
            current = self.current
            threshold = self.cfg.min_clearance_mm
            floor = z + threshold - clearance
            wire_want = min(want, float(np.float32(want)))
            self.guard_predicted_mm = clearance + wire_want - z
            # 当前安全时，纯 Z 行程仍由 constrain_z 限制。
            if floor <= z and (tuple(target[:2]) == current.xyz[:2] or wire_want >= floor - 1e-9):
                return target
            if lifts >= 2:
                self.guard_error_kind = '间隙不足'
                margin = self.guard_evaluation.uncertainty_margin_mm if self.guard_evaluation else 0.0
                raise AutoBaselineFailed(
                    f'标准尖间隙不足：已尝试抬高 Z 仍不足（连续抬升 Z {lifts} 次后预测保守间隙 '
                    f'{min(clearance, self.guard_predicted_mm):.3f}mm，余量 {margin:.3f}mm，低于下限 {threshold:g}mm，'
                    f'{current.clearance.mode}）'
                )
            gap = min(clearance, self.guard_predicted_mm)
            lift_mm = max(0.0, max(self.align_clearance_mm, threshold) - gap) + 0.2
            lift_target_z = self.wire_inside(z + lift_mm, lower=True)
            lift_target = (current.xyz[0], current.xyz[1], lift_target_z)
            try:
                self.check_hard_xy(lift_target)
                self.check_position(lift_target)
                if center:
                    self.check_z_distance(self.z_travel_mm + lifted_z_travel + abs(lift_target[2] - z))
                ceiling = self._upper_z_ceiling(current)
                if max(lift_target[2], float(np.float32(lift_target[2]))) > ceiling:
                    raise AutoBaselineFailed('抬升目标 Z 超出两路相机上边缘允许范围')
                if self.moves >= self.cfg.max_moves:
                    raise AutoBaselineFailed(f'超过 {self.cfg.max_moves} 步')
            except AutoBaselineFailed as exc:
                self.guard_error_kind = '间隙不足'
                raise AutoBaselineFailed(f'标准尖间隙不足：已尝试抬高 Z 仍不足（已抬升 Z {lifts} 次，{exc}）') from exc
            self.record_z_limit(want, lift_target_z, '标准尖间隙不足抬升 Z')
            self.last_lift_info = {
                'from_z': z,
                'requested_z': want,
                'lifted_z': lift_target_z,
                'predicted_gap_before_lift_mm': self.guard_predicted_mm,
                'predicted_gap_mm': clearance + (lift_target_z - z),
                'reason': '预测间隙不足，已抬 Z 再识别',
            }
            self.guard_predicted_mm = self.last_lift_info['predicted_gap_mm']
            self.lift_count += 1
            self.moves += 1
            lifts += 1
            sample = yield lift_target
            self.check_position(sample.xyz)
            self.samples.append(sample)
            lifted_z_travel += abs(sample.xyz[2] - z)
            if target[2] < sample.xyz[2]:
                target = axis_point(target, 2, sample.xyz[2])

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
            self.guard_predicted_mm = clearance + min(want, float(np.float32(want))) - z
            if min(want, float(np.float32(want))) < floor - 1e-9:
                if center and want < z and floor <= z:
                    allowed = min(z, self.wire_inside(floor, lower=True))
                    self.record_z_limit(want, allowed, '标准尖间隙下限')
                    want = allowed
                else:
                    self.guard_error_kind = '间隙不足'
                    margin = self.guard_evaluation.uncertainty_margin_mm if self.guard_evaluation else 0.0
                    raise AutoBaselineFailed(
                        f'标准尖间隙不足：预测保守间隙 {clearance + want - z:.3f}mm'
                        f'（余量 {margin:.3f}mm）低于下限 {threshold:g}mm'
                        f'（{current.clearance.mode}），请抬高工具或检查标准尖'
                    )
        if want > z:
            ceiling = self._upper_z_ceiling(current)
            if max(want, float(np.float32(want))) > ceiling:
                allowed = max(z, self.wire_inside(ceiling, lower=False))
                self.record_z_limit(want, allowed, '两路相机图像上边缘')
                if clip_upper:
                    want = allowed
                else:
                    raise AutoBaselineFailed('目标 Z 超出两路相机上边缘允许范围，请调整针尖起始位置')
        if clearance is not None:
            self.guard_predicted_mm = clearance + min(want, float(np.float32(want))) - z
        return axis_point(target, 2, want)

    @staticmethod
    def wire_inside(value, *, lower):
        encoded = np.float32(value)
        if (lower and float(encoded) < value) or (not lower and float(encoded) > value):
            encoded = np.nextafter(encoded, np.float32(math.inf if lower else -math.inf))
        return float(encoded)

    def record_z_limit(self, requested, allowed, reason):
        self.z_constraints.append({'stage': self.stage, 'actual_xyz': self.current.xyz,
                                   'requested_z': requested, 'allowed_z': allowed, 'reason': reason})

    def check_target(self, target):
        self.check_hard_xy(target)
        self.check_position(target)
        self.constrain_z(target)

    def move(self, target, *, center=False):
        self.check_hard_xy(target)
        requested = target
        target = yield from self._lift_z_for_clearance(target, center=center)
        target = self.constrain_z(target, center=center, clip_upper=True)
        if target == self.current.xyz and (center or target != requested):
            return self.current
        self.check_target(target)
        if self.moves >= self.cfg.max_moves:
            raise AutoBaselineFailed(f'超过 {self.cfg.max_moves} 步，请将针尖移近两路焦点后重试')
        self.moves += 1
        sample = yield target
        self.check_position(sample.xyz)
        self.samples.append(sample)
        return sample

    def at_position(self, sample, target):
        return all(abs(a - b) <= self.cfg.arrival_tol_mm + 1e-8 for a, b in zip(sample.xyz, target))

    def require_detection(self, sample, stage):
        detail = _missing_tip_details(sample)
        if detail:
            raise AutoBaselineFailed(f'{stage}时{detail}未识别到针尖，请把针尖移进两路对刀相机视野')

    def move_center_z(self, previous, target):
        self.check_z_distance(self.z_travel_mm + abs(target[2] - previous.xyz[2]))
        sample = yield from self.move(target, center=True)
        self.z_travel_mm += abs(sample.xyz[2] - previous.xyz[2])
        self.check_z_distance(self.z_travel_mm)
        return sample

    def check_z_distance(self, distance):
        if distance > self.cfg.z_limit_mm + 1e-8:
            raise AutoBaselineFailed(f'Z 居中累计行程超过 {self.cfg.z_limit_mm:g}mm，请先将针尖点动到主相机画面中央')

    def measure_guard_jacobians(self, first, z_probe):
        # One Z displacement supplies only the Z column. Without a measured
        # prior calibration, obtain two independent lateral displacements while
        # the scale-mode guards still apply. Keep the elevated probe height.
        if self.guard_jacobians:
            delta = np.subtract(z_probe.xyz, first.xyz)
            matrices = {}
            for name, saved in self.guard_jacobians.items():
                matrix = np.array(saved, dtype=float)
                uv_delta = np.subtract(z_probe.views[name]['uv'], first.views[name]['uv'])
                matrix[:, 2] = (uv_delta - matrix[:, :2] @ delta[:2]) / delta[2]
                matrices[name] = matrix
            seed_samples = [first, z_probe]
        else:
            samples = [z_probe]
            for axis in (0, 1):
                lo, hi = self.axis_bounds(z_probe.xyz, axis) if self.origin is not None else self.travel[axis]
                start = z_probe.xyz[axis]
                direction = 1 if hi - start >= start - lo else -1
                avail = (hi - start) if direction > 0 else (start - lo)
                step = min(self.cfg.xy_probe_mm, self.cfg.xy_hard_limit_mm / 2, avail)
                target = axis_point(z_probe.xyz, axis, start + direction * step)
                sample = yield from self.move(target)
                self.require_detection(sample, '标准尖雅可比横向探测')
                if not self.at_position(sample, target):
                    raise AutoBaselineFailed('标准尖雅可比横向探测到位超差，请检查 PLC 到位信号')
                samples.append(sample)
            try:
                matrices = {name: fit_view_jacobian([
                    (np.subtract(sample.xyz, first.xyz), np.subtract(sample.views[name]['uv'], first.views[name]['uv']))
                    for sample in samples]).jacobian for name in VIEWS}
            except GuardError as exc:
                raise AutoBaselineFailed('标准尖雅可比探测位移不足，请重新建立') from exc
            seed_samples = [first, *samples]
        try:
            self.set_guard_jacobians(matrices, samples=seed_samples)
        except ValueError as exc:
            raise AutoBaselineFailed(str(exc)) from exc
        if self.current.xyz[:2] != first.xyz[:2]:
            return (yield from self.move((*first.xyz[:2], z_probe.xyz[2])))
        return self.current

    def center_z(self, first):
        self.stage = 'z_center'
        probe = yield from self.move_center_z(first, axis_point(first.xyz, 2, first.xyz[2] + self.cfg.z_probe_mm))
        self.require_detection(probe, 'Z 居中探测')
        displacement = probe.xyz[2] - first.xyz[2]
        delta_v = probe.views['front']['uv'][1] - first.views['front']['uv'][1]
        if abs(displacement) > self.cfg.arrival_tol_mm:
            self.vertical_slopes = {n: (probe.views[n]['uv'][1] - first.views[n]['uv'][1]) / displacement
                                    for n in VIEWS}
        slope = self.vertical_slopes.get('front', 0)
        self.z_probe = {'before': first.xyz, 'after': probe.xyz, 'dv_dz': slope,
                        'dv_dz_by_view': self.vertical_slopes, 'delta_uv': {n: [b-a for a, b in zip(first.views[n]['uv'], probe.views[n]['uv'])]
                                     for n in VIEWS}}
        current = probe
        if self.cfg.ref_cone_guard == 'required' and abs(displacement) > self.cfg.arrival_tol_mm:
            current = yield from self.measure_guard_jacobians(first, probe)
            self.require_detection(current, '标准尖雅可比探测回位')
        if abs(displacement) <= self.cfg.arrival_tol_mm and self.z_constraints:
            return current
        for iteration in range(self.cfg.z_center_iterations + 1):
            view = current.views['front']
            error = view['size'][1] / 2 - view['uv'][1]
            if abs(error) <= self.cfg.z_center_tol_px:
                return current
            if abs(slope) < 1e-6 or iteration == self.cfg.z_center_iterations:
                break
            target = (first.xyz[0], first.xyz[1], current.xyz[2] + error / slope)
            limits = len(self.z_constraints)
            current = yield from self.move_center_z(current, target)
            self.require_detection(current, 'Z 居中')
            if len(self.z_constraints) > limits:
                return current
        raise AutoBaselineFailed('Z 居中未收敛，请检查主对刀相机安装方向并点动针尖到画面中央')

    def axis_bounds(self, xyz, axis):
        cross = 1 - axis
        remaining = self.cfg.xy_limit_mm**2 - (xyz[cross] - self.origin[cross])**2
        half = math.sqrt(max(0, remaining))
        return (max(self.travel[axis][0], self.origin[axis] - half),
                min(self.travel[axis][1], self.origin[axis] + half))

    def scan_anchor(self, center, axis, name):
        """If alternation repeats one line, offset it to measure the focal plane slope."""
        cross = 1 - axis
        previous = self.peak_samples[name]
        separation = self.cfg.line_separation_mm
        if (not previous or abs(center[cross] - previous[-1][cross]) >= separation
                or self.line(name) is not None):
            return center
        lo, hi = self.axis_bounds(center, cross)
        for sign in (1, -1):
            shifted = previous[-1][cross] + sign * (separation + 2 * self.cfg.arrival_tol_mm)
            if lo <= shifted <= hi:
                return axis_point(center, cross, shifted)
        return center

    def sweep(self, anchor, axis, lo, hi, step, skip=None):
        count = math.ceil((hi - lo) / step - 1e-9)
        rows = []
        for value in np.linspace(lo, hi, count + 1):
            if skip is not None and abs(value - skip) < 1e-9:
                continue
            sample = yield from self.move(axis_point(anchor, axis, value))
            rows.append(sample)
            for name in VIEWS:
                focus = sample.views[name]['focus']
                if focus is not None:
                    self.curves[name].append([sample.xyz[axis], focus])
        return rows

    def fine_scan_half_mm(self, name):
        """后续轮细扫半宽不得小于 0.75×实测景深宽度（第 1 轮拟合半高宽；估计不到时用 1.0mm）。"""
        dof_width = self.dof_widths.get(name)
        min_half = 0.75 * dof_width if dof_width is not None else 1.0
        return max(self.cfg.next_half_mm, min_half)

    def _reuse_previous_peak(self, info, name, label, detail=''):
        prev_peak = self.peaks[name]
        prev_point = self.peak_samples[name][-1]
        note = f'{label}细扫平顶，沿用上一轮峰'
        if detail:
            note = f'{note}（{detail}）'
        info.update(
            flat_top=True,
            reused_peak=dict(prev_peak),
            point=prev_point,
            note=note,
        )
        self.last_scan_event = {
            'round': int(self.round),
            'view': name,
            'stage': self.stage,
            'axis': info['axis'],
            'flat_top': True,
            'peak_position_mm': float(prev_peak['position']),
            'peak_value': float(prev_peak['value']),
            'reused_from_round': int(prev_peak['round']),
            'reason': note,
        }
        logger.info(
            '自动对刀细扫 round=%s stage=%s view=%s %s（峰位=%.3fmm 峰值=%.2f 来源=round#%s）',
            self.round, self.stage, name, note,
            prev_peak['position'], prev_peak['value'], prev_peak['round'],
        )
        return prev_point

    def scan(self, center, axis, name):
        expected_axis = self.focus_axis_index(name)
        if axis != expected_axis:
            raise ValueError(f'{name} 参考峰必须来自其景深方向 {self.focus_axis_name(name)}，不能来自 {AXIS_NAME[axis]}')
        self.stage = 'scan_y' if axis == 1 else 'scan_x'
        half = self.cfg.first_half_mm if self.round == 1 else self.fine_scan_half_mm(name)
        step = self.cfg.first_step_mm if self.round == 1 else self.cfg.next_step_mm
        center = self.scan_anchor(center, axis, name)
        low_limit, high_limit = self.axis_bounds(center, axis)
        label = CAMERA_AXES[name]['label']
        for attempt in (1, 2):
            self.curves = {n: [] for n in VIEWS}
            lo = max(low_limit, center[axis] - half)
            hi = min(high_limit, center[axis] + half)
            info = {'round': self.round, 'view': name, 'stage': self.stage, 'axis': AXIS_NAME[axis],
                    'focus_axis': self.focus_axis_name(name), 'attempt': attempt, 'anchor': center,
                    'range': [lo, hi], 'bounds': [low_limit, high_limit]}
            self.scans.append(info)
            rows = yield from self.sweep(center, axis, lo, hi, step)
            extended = False
            while True:
                complete = [s for s in rows if s.detected and all(s.views[n]['focus'] is not None for n in VIEWS)]
                pts = [(s.xyz[axis], s.views[name]['focus']) for s in complete]
                loss = (len(rows) - len(complete)) / len(rows)
                info.update(samples=len(rows), loss=loss)
                if loss > self.cfg.max_scan_loss:
                    if attempt == 2:
                        raise AutoBaselineFailed(f'扫{"Y" if axis == 1 else "X"}丢点 {loss:.0%}，请检查两路视野、背光和针尖')
                    half *= self.cfg.retry_range_factor
                    break
                peak, direction = fit_peak(pts, self.cfg.fit_points)
                if peak is not None and peak['value'] > 0:
                    # Interpolate the other axes from the same actual samples used for the fit.
                    fit_rows = sorted((s.xyz for s in complete), key=lambda p: p[axis])
                    point = tuple(float(np.interp(peak['position'], [p[axis] for p in fit_rows],
                                                  [p[i] for p in fit_rows])) for i in range(3))
                    fwhm = estimate_peak_fwhm(peak)
                    if self.round == 1 and fwhm is not None:
                        self.dof_widths[name] = fwhm
                    peak_record = {**peak, 'round': self.round, 'stage': self.stage,
                                   'axis': AXIS_NAME[axis], 'attempt': attempt}
                    if fwhm is not None:
                        peak_record['fwhm_mm'] = fwhm
                    info.update(peak=peak_record, point=point)
                    self.peaks[name] = peak_record
                    self.peak_samples[name].append(point)
                    return point
                if not direction:
                    if self.round > 1 and name in self.peaks and self.peak_samples[name]:
                        return self._reuse_previous_peak(info, name, label, '曲线平坦或噪声起伏无明显峰')
                    raise AutoBaselineFailed(f'{label}找不到可拟合的清晰度峰，请检查镜头对焦和背光')
                endpoint = lo if direction < 0 else hi
                end = max(low_limit, endpoint - self.cfg.extension_mm) if direction < 0 else min(high_limit, endpoint + self.cfg.extension_mm)
                if extended or abs(endpoint - end) < 1e-8:
                    if self.round > 1 and name in self.peaks and self.peak_samples[name]:
                        return self._reuse_previous_peak(info, name, label, '延伸后仍在平顶/边缘')
                    limit = low_limit if direction < 0 else high_limit
                    suffix = '，已到 XY 搜索范围或行程边界' if abs(end - limit) < 1e-8 else ''
                    if extended:
                        suffix = '，已延伸一次，请检查是否超出 XY 搜索范围或行程'
                    raise AutoBaselineFailed(f'{label}清晰度峰仍在扫描边缘{suffix}，请先将针尖移近焦点')
                extended = True
                info['extension'] = [endpoint, end]
                rows += yield from self.sweep(center, axis, min(end, endpoint), max(end, endpoint), step, skip=endpoint)
                lo, hi = min(lo, end), max(hi, end)

    def line(self, name):
        cross = 1 - self.focus_axis_index(name)
        points = self.peak_samples[name]
        if len(points) < 2:
            return None
        last = points[-1]
        first = max(points[:-1], key=lambda p: abs(p[cross] - last[cross]))
        if abs(first[cross] - last[cross]) < self.cfg.line_separation_mm:
            return None
        dx, dy = last[0] - first[0], last[1] - first[1]
        length = math.hypot(dx, dy)
        a, b = -dy / length, dx / length
        return {'normal': [a, b], 'constant': a * last[0] + b * last[1], 'points': [first, last]}

    def approach_start(self, point):
        diagonal = self.cfg.approach_mm / math.sqrt(2)
        return (point[0] - diagonal, point[1] - diagonal, point[2])

    def approach(self, point, stage):
        self.stage = stage
        yield from self.move(self.approach_start(point))
        sample = yield from self.move(point)
        if not self.at_position(sample, point):
            raise AutoBaselineFailed('最佳点实时坐标到位超差，请检查 PLC 到位信号和模组重复定位')
        return sample

    def ratios(self, sample):
        return {n: (sample.views[n]['focus'] / self.peaks[n]['value']
                    if n in self.peaks and sample.views[n]['focus'] is not None else None) for n in VIEWS}

    def edge_ok(self, sample, name):
        view = sample.views[name]
        return (view['uv'] is not None and view['edge'] is not None
                and 0 < view['edge'] <= self.cfg.focus_max_px)

    def score(self, sample):
        return min(value if value is not None else 0.0 for value in self.ratios(sample).values())

    def accepted(self, sample, ratio):
        return self.score(sample) >= ratio and all(self.edge_ok(sample, n) for n in VIEWS)

    def is_initially_focused(self, sample):
        """未做 XY 扫峰前的单点离焦判定：两路均识别、有有效清晰度且边缘宽度在 focus_max_px 内。"""
        return all(
            self.edge_ok(sample, n) and sample.views[n].get('focus') is not None
            for n in VIEWS
        )

    def focus_failure(self, sample, threshold=None):
        ratios = self.ratios(sample)
        limit = self.cfg.fallback_ratio if threshold is None else threshold
        details = []
        for name, ratio in ratios.items():
            label = CAMERA_AXES[name]['label']
            if ratio is None:
                view = sample.views[name]
                if view['uv'] is None:
                    details.append(f'{_missing_tip_details(sample, (name,))}未识别到可靠针尖')
                else:
                    details.append(f'{label}未识别到有效针尖清晰度')
            elif ratio < limit:
                details.append(f'{label}在最佳双路点清晰度只有 {ratio:.0%}')
            elif not self.edge_ok(sample, name):
                details.append(f'{label}边缘宽度超限（{self.cfg.focus_max_px:g}px）')
        return '；'.join(details) + '，请检查对应相机镜头对焦、背光和针尖位置'

    def evaluate_verify(self, sample, stage, threshold, *, target=None, delta=None, passed=None, reason=''):
        ratios = self.ratios(sample)
        views = {}
        for name in VIEWS:
            view = sample.views[name]
            peak = self.peaks.get(name)
            scan_ref = (
                {'round': int(peak['round']), 'stage': peak['stage'], 'axis': peak['axis'], 'attempt': int(peak['attempt'])}
                if peak is not None else None
            )
            views[name] = {
                'current': float(view['focus']) if view['focus'] is not None else None,
                'edge_width_px': float(view['edge']) if view['edge'] is not None else None,
                'peak': float(peak['value']) if peak is not None else None,
                'peak_position_mm': float(peak['position']) if peak is not None else None,
                'ratio': float(ratios[name]) if ratios[name] is not None else None,
                'edge_ok': bool(self.edge_ok(sample, name)),
                'scan': scan_ref,
                'scan_label': f"{peak['stage']}#{peak['round']}" if peak is not None else '',
            }
        accepted = bool(self.accepted(sample, threshold))
        return {
            'round': int(self.round),
            'stage': stage,
            'target': [float(v) for v in target] if target is not None else None,
            'actual': [float(v) for v in sample.xyz],
            'threshold': float(threshold),
            'accepted': accepted,
            'passed': accepted if passed is None else bool(passed),
            'reason': reason or ('合格→结束' if accepted else f'不合格：{self.focus_failure(sample, threshold)}'),
            'intersection_delta_mm': float(delta) if delta is not None else None,
            'views': views,
        }

    def search_xy(self, centered):
        center = centered.xyz
        previous = None
        validation = centered
        front_axis = self.focus_axis_index('front')
        side_axis = self.focus_axis_index('side')
        for self.round in range(1, self.cfg.max_rounds + 1):
            front = yield from self.scan(center, front_axis, 'front')
            side_center = axis_point(center, front_axis, front[front_axis])
            side = yield from self.scan(side_center, side_axis, 'side')
            lines = {name: self.line(name) for name in VIEWS}
            intersection = None
            if all(lines.values()):
                normals = [lines[n]['normal'] for n in VIEWS]
                if abs(np.linalg.det(normals)) > 1e-6:
                    xy = np.linalg.solve(normals, [lines[n]['constant'] for n in VIEWS])
                    intersection = (float(xy[0]), float(xy[1]), center[2])
            target = intersection or tuple(
                front[i] if i == front_axis else side[i] if i == side_axis else center[i] for i in range(3)
            )
            delta = math.dist(intersection, previous) if intersection is not None and previous is not None else None
            record = {'round': self.round, 'peaks': dict(self.peaks), 'lines': lines, 'intersection': intersection,
                      'intersection_delta_mm': delta, 'target': target}
            self.rounds.append(record)
            validation = yield from self.approach(target, 'verify')
            accepted = self.accepted(validation, self.cfg.pass_ratio)
            passed = accepted
            if passed:
                reason = '合格→结束'
            else:
                detail = self.focus_failure(validation, self.cfg.pass_ratio)
                if self.round < self.cfg.max_rounds:
                    reason = f'不合格→下一轮：{detail}'
                else:
                    reason = f'不合格→已达最大轮次（{self.cfg.max_rounds}），尝试降级：{detail}'
            verify_record = self.evaluate_verify(
                validation, 'verify', self.cfg.pass_ratio, target=target, delta=delta, passed=passed, reason=reason,
            )
            self.last_verify = verify_record
            self.verifications.append(verify_record)
            record.update(actual=validation.xyz, ratios=self.ratios(validation), passed=passed, verify_reason=reason)
            if passed:
                return validation, 'pass'
            center = (validation.xyz[0], validation.xyz[1], centered.xyz[2])
            previous = intersection
        # Use only measurements taken on the centered XY plane.
        candidates = [s for s in self.samples if abs(s.xyz[2] - centered.xyz[2]) <= self.cfg.arrival_tol_mm
                      and all(self.edge_ok(s, n) for n in VIEWS)]
        best = max(candidates, key=self.score, default=validation)
        if not self.accepted(best, self.cfg.fallback_ratio):
            self.last_verify = self.evaluate_verify(best, 'fallback_verify', self.cfg.fallback_ratio, passed=False)
            self.verifications.append(self.last_verify)
            raise AutoBaselineFailed(self.focus_failure(best))
        fallback_target = (best.xyz[0], best.xyz[1], centered.xyz[2])
        best = yield from self.approach(fallback_target, 'verify')
        fallback_ok = self.accepted(best, self.cfg.fallback_ratio)
        self.last_verify = self.evaluate_verify(
            best, 'fallback_verify', self.cfg.fallback_ratio, target=fallback_target, passed=fallback_ok,
        )
        self.verifications.append(self.last_verify)
        if not fallback_ok:
            raise AutoBaselineFailed(self.focus_failure(best))
        return best, 'low'

    def jacobian_probe_target(self, best, axis, delta):
        if axis < 2:
            lo, hi = self.axis_bounds(best.xyz, axis)
            limit = self.cfg.xy_hard_limit_mm
            lo = max(lo, self.initial[axis] - limit)
            hi = min(hi, self.initial[axis] + limit)
        else:
            lo = best.xyz[2]
            hi = min(self.travel[2][1], self.initial[2] + self.cfg.z_limit_mm)
        value = min(hi, max(lo, best.xyz[axis] + delta))
        # Clip the wire coordinate even when the requested float is just inside.
        if float(np.float32(value)) > hi:
            value = self.wire_inside(hi, lower=False)
        elif float(np.float32(value)) < lo:
            value = self.wire_inside(lo, lower=True)
        return axis_point(best.xyz, axis, value)

    def probe_jacobian_axis(self, best, axis, delta, samples, attempts):
        target = self.jacobian_probe_target(best, axis, delta)
        info = {'axis': 'XYZ'[axis], 'requested_delta_mm': delta, 'target_xyz': target}
        attempts.append(info)
        if (target[axis] - best.xyz[axis]) * math.copysign(1, delta) <= self.cfg.arrival_tol_mm:
            info['reason'] = '安全范围内没有探测空间'
            return
        return_target = axis_point(best.xyz, 2, self.wire_inside(best.xyz[2], lower=True))
        waypoints = (target, self.approach_start(return_target), return_target) if axis < 2 else (target, return_target)
        if self.moves + len(waypoints) > self.cfg.max_moves:
            info['reason'] = '剩余步数不足以探测并回位'
            return
        try:
            for point in waypoints:
                self.check_hard_xy(point)
                self.check_position(point)
                self.check_position(tuple(float(np.float32(value)) for value in point))
        except AutoBaselineFailed as exc:
            info['reason'] = str(exc)
            return

        previous_moves = self.moves
        probe = yield from self.move(target)
        info.update(actual_xyz=probe.xyz, detected=probe.detected)
        if self.moves == previous_moves:
            info['reason'] = '探测受相机上边缘限制'
            return
        if probe.detected:
            samples.append(probe)
        if axis < 2:
            returned = yield from self.approach(return_target, 'jacobian')
        else:
            returned = yield from self.move(return_target)
        if returned.xyz[2] < best.xyz[2] or not self.at_position(returned, best.xyz):
            raise AutoBaselineFailed('雅可比回位超差，请检查 PLC 到位信号和模组重复定位')
        self.require_detection(returned, '最佳点复测')
        samples.append(returned)

    def measure_baseline_jacobians(self, best):
        samples = [best]
        samples.extend(s for s in self.samples if s is not best and s.detected
                       and math.dist(s.xyz, best.xyz) <= self.cfg.jacobian_radius_mm + 1e-8
                       and abs(s.xyz[2] - best.xyz[2]) <= self.cfg.arrival_tol_mm)
        attempts = []
        delta = self.cfg.jacobian_probe_mm
        minimum = self.cfg.jacobian_min_excitation_mm
        retry = max(delta, minimum) + 2 * self.cfg.arrival_tol_mm
        for axis in range(3):
            yield from self.probe_jacobian_axis(best, axis, delta, samples, attempts)
        for axis in range(3):
            if np.ptp([s.xyz[axis] for s in samples]) < minimum:
                yield from self.probe_jacobian_axis(best, axis, retry if axis == 2 else -retry, samples, attempts)
                if axis < 2 and np.ptp([s.xyz[axis] for s in samples]) < minimum:
                    yield from self.probe_jacobian_axis(best, axis, retry, samples, attempts)
        self.fit_jacobians(samples, attempts)

    def fit_jacobians(self, samples, attempts):
        xyz = np.asarray([s.xyz for s in samples])
        spans = np.ptp(xyz, axis=0)
        minimum = self.cfg.jacobian_min_excitation_mm
        quality = {
            'passed': False, 'excitation_mm': dict(zip('XYZ', spans.tolist())),
            'min_excitation_mm': minimum, 'probes': attempts,
        }
        self.jacobian_quality = quality
        insufficient = [f'{axis} {span:.3f} mm' for axis, span in zip('XYZ', spans) if span < minimum]
        if insufficient:
            quality['reason'] = f'激励不足（{"、".join(insufficient)}，最低 {minimum:g} mm）'
            return
        x = xyz - xyz.mean(axis=0)
        fitted = {}
        try:
            for name in VIEWS:
                uv = np.asarray([s.views[name]['uv'] for s in samples])
                fit = fit_view_jacobian(list(zip(x, uv - uv.mean(axis=0))))
                fitted[name] = {'matrix': fit.jacobian.tolist(), 'rms_px': fit.rms_px,
                                'condition': fit.condition_number, 'samples_xyz': xyz.tolist()}
        except GuardError as exc:
            quality['reason'] = f'位移拟合失败（{exc}）'
            return
        quality.update(check_station_jacobians({name: row['matrix'] for name, row in fitted.items()}, self.mm_per_px))
        condition = fitted['front']['condition']
        quality['sample_condition_number'] = condition if math.isfinite(condition) else None
        if not math.isfinite(condition) or condition > MAX_CONDITION:
            reason = f'位移矩阵条件数 {condition:.1f} 超过 {MAX_CONDITION:g}'
            quality.update(passed=False, reason='；'.join(filter(None, (quality['reason'], reason))))
        if quality['passed']:
            self.jacobian = fitted

    def search(self):
        first = yield None
        if self.initial is None:
            self.set_initial(first.xyz)
        self.check_position(first.xyz)
        self.cone_gap()
        if not first.detected:
            detail = _missing_tip_details(first)
            raise AutoBaselineFailed(f'{detail}未识别到可靠针尖，请把针尖移进两路对刀相机视野，并留出足够边缘距离')
        if any(is_near_edge(v['uv'], v['size'], self.cfg.edge_margin_px) for v in first.views.values()):
            raise AutoBaselineFailed('请把针尖移进两路对刀相机视野，并留出足够边缘距离')
        centered = yield from self.center_z(first)
        self.origin = centered.xyz
        best, grade = yield from self.search_xy(centered)
        self.stage = 'jacobian'
        yield from self.measure_baseline_jacobians(best)
        returned = self.current
        threshold = self.cfg.pass_ratio if grade == 'pass' else self.cfg.fallback_ratio
        if not self.accepted(returned, threshold):
            raise AutoBaselineFailed('雅可比探测后返回最佳点时清晰度下降，请检查模组重复定位和镜头对焦')
        if self.cfg.ref_cone_guard == 'required':
            if self.jacobian:
                self.set_guard_jacobians({name: self.jacobian[name]['matrix'] for name in VIEWS})
            self.constrain_z(returned.xyz)
        self.best, self.grade = returned, grade
        self.stage = 'wait_confirm'
