"""对刀相机姿态测量（四步探测拟合雅可比）、水平对准解算与防撞间隙预测。"""
from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np

from nest_clear.baseline.session import station_scales_um_per_px
from nest_clear.guard import GuardError, station_travel
from nest_clear.plan.scan_path import guard_position
from nest_clear.tooltip.core import fit_view_jacobian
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
    OnlineJacobianEstimator,
    SCALE_MODE,
    avg_vertical_scale_from_jacobians,
    evaluate_dual_clearance,
    solve_joint_delta,
)


@dataclass(frozen=True)
class AlignConfig:
    """对刀相机探测与对准配置参数。"""

    probe_step_xy_mm: float = 0.5
    probe_step_z_mm: float = 2.0
    align_tol_mm: float = 0.05
    max_align_iterations: int = 10
    max_step_mm: float = 0.5
    max_total_mm: float = 3.0
    min_gap_mm: float = 1.0
    align_clearance_mm: float = 2.0
    camera_role_ratio: float = 2.0  # 正面 |du/dX| 须 ≥ 此倍数×|du/dY|，侧面反之，否则判相机对调
    consistency_tolerance_mm: float = 0.05
    position_tolerance_mm: float = 0.1
    max_jacobian_rms_px: float = 2.0
    max_jacobian_condition: float = 300.0
    frame_std_max_px: float = 0.3
    joint_residual_tolerance_px: float = DEFAULT_JOINT_RESIDUAL_PX
    gross_residual_px: float = DEFAULT_GROSS_RESIDUAL_PX
    gross_gap_diff_mm: float = DEFAULT_GROSS_GAP_DIFF_MM
    gross_gap_diff_ratio: float = DEFAULT_GROSS_GAP_DIFF_RATIO
    scale_mode_relative_tol: float = DEFAULT_SCALE_MARGIN_RATIO
    safety_margin_fallback_mm: float = DEFAULT_SCALE_MARGIN_MM


def solve_view_delta(
    tool_uv: Sequence[float],
    ref_uv: Sequence[float],
    j_xy: Sequence[float],
    j_z: Sequence[float],
) -> tuple[float, float, float]:
    """求解单视图对准与竖直间隙：r - p = J_xy*Δxy + J_z*Δz。

    返回 ``(delta_xy_mm, delta_z_mm, gap_mm)``；
    ``gap_mm > 0`` 表示工具尖在标定尖上方，``gap_mm <= 0`` 表示工具尖已低于标定尖。
    """
    p = np.asarray(tool_uv, dtype=float)
    r = np.asarray(ref_uv, dtype=float)
    jx = np.asarray(j_xy, dtype=float)
    jz = np.asarray(j_z, dtype=float)
    mat = np.column_stack((jx, jz))
    if abs(float(np.linalg.det(mat))) < 1e-8 or abs(float(jz[1])) < 1e-8:
        raise ValueError("相机雅可比矩阵退化或 Z 轴垂直投影过小")
    d_xy, d_z = np.linalg.solve(mat, r - p)
    # 图像坐标系 +v 朝向标定尖下方，因此与 jz[1] 同号的 Δz 为向标定尖下方移动的距离
    z_down_sign = 1.0 if jz[1] >= 0.0 else -1.0
    gap_mm = float(z_down_sign * d_z)
    return float(d_xy), float(d_z), gap_mm


def view_gap_mm(
    view: str,
    tool_uv: Sequence[float],
    ref_uv: Sequence[float],
    jacobian: np.ndarray | Sequence | None,
    *,
    scales_um_per_px: dict[str, float] | None = None,
    move_xyz: Sequence[float] = (0.0, 0.0, 0.0),
) -> float:
    """计算单视图中工具尖与标定尖的当前或移动后预测竖直间隙（mm）。"""
    p = np.asarray(tool_uv, dtype=float)
    r = np.asarray(ref_uv, dtype=float)
    move = np.asarray(move_xyz, dtype=float)
    if jacobian is not None:
        J = np.asarray(jacobian, dtype=float)
        p_after = p + J @ move
        xy_col = 0 if view == "front" else 1
        _, _, gap = solve_view_delta(p_after, r, J[:, xy_col], J[:, 2])
        return gap
    # 比例尺模式沿用对刀站实测比例及抬高 Z 增大间隙的约定。
    mm_per_px = (scales_um_per_px or station_scales_um_per_px())[view] / 1000.0
    return float((r[1] - p[1]) * mm_per_px + move[2])


def evaluate_collision_gap(
    tool_points: dict[str, Sequence[float]],
    ref_points: dict[str, Sequence[float]],
    jacobians: dict[str, np.ndarray | Sequence | None],
    move_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    scales_um_per_px: dict[str, float] | None = None,
    joint_residual_tolerance_px: float = DEFAULT_JOINT_RESIDUAL_PX,
    gross_residual_px: float = DEFAULT_GROSS_RESIDUAL_PX,
    gross_gap_diff_mm: float = DEFAULT_GROSS_GAP_DIFF_MM,
    gross_gap_diff_ratio: float = DEFAULT_GROSS_GAP_DIFF_RATIO,
    base_margin_mm: float = DEFAULT_BASE_MARGIN_MM,
    scale_margin_mm: float = DEFAULT_SCALE_MARGIN_MM,
    scale_margin_ratio: float = DEFAULT_SCALE_MARGIN_RATIO,
) -> tuple[ClearanceEvaluation, dict[str, float]]:
    """计算保守安全间隙与不确定度余量，并仅在明显识别错误时抛出异常。"""
    del joint_residual_tolerance_px
    per_view = {
        view: view_gap_mm(
            view,
            tool_points[view],
            ref_points[view],
            jacobians.get(view),
            scales_um_per_px=scales_um_per_px,
            move_xyz=move_xyz,
        )
        for view in ("front", "side")
    }
    if all(jacobians.get(view) is not None for view in per_view):
        delta, rms = solve_joint_delta(tool_points, ref_points, jacobians)
        # Preserve the image-down convention of solve_view_delta.
        z_up_sign = -math.copysign(1.0, np.asarray(jacobians["front"])[1, 2])
        joint_gap = float(z_up_sign * (delta[2] + move_xyz[2]))
        avg_scale = avg_vertical_scale_from_jacobians(jacobians)
        ev = evaluate_dual_clearance(
            per_view["front"],
            per_view["side"],
            JACOBIAN_MODE,
            joint_gap_mm=joint_gap,
            joint_residual_rms_px=rms,
            avg_mm_per_px=avg_scale,
            gross_residual_px=gross_residual_px,
            gross_gap_diff_mm=gross_gap_diff_mm,
            gross_gap_diff_ratio=gross_gap_diff_ratio,
            base_margin_mm=base_margin_mm,
            scale_margin_mm=scale_margin_mm,
            scale_margin_ratio=scale_margin_ratio,
            raise_on_gross_error=True,
        )
        return ev, per_view
    ev = evaluate_dual_clearance(
        per_view["front"],
        per_view["side"],
        SCALE_MODE,
        gross_residual_px=gross_residual_px,
        gross_gap_diff_mm=gross_gap_diff_mm,
        gross_gap_diff_ratio=gross_gap_diff_ratio,
        base_margin_mm=base_margin_mm,
        scale_margin_mm=scale_margin_mm,
        scale_margin_ratio=scale_margin_ratio,
        raise_on_gross_error=True,
    )
    return ev, per_view


def predict_collision_gap_mm(
    tool_points: dict[str, Sequence[float]],
    ref_points: dict[str, Sequence[float]],
    jacobians: dict[str, np.ndarray | Sequence | None],
    move_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    scales_um_per_px: dict[str, float] | None = None,
    joint_residual_tolerance_px: float = DEFAULT_JOINT_RESIDUAL_PX,
    gross_residual_px: float = DEFAULT_GROSS_RESIDUAL_PX,
    gross_gap_diff_mm: float = DEFAULT_GROSS_GAP_DIFF_MM,
    gross_gap_diff_ratio: float = DEFAULT_GROSS_GAP_DIFF_RATIO,
    base_margin_mm: float = DEFAULT_BASE_MARGIN_MM,
    scale_margin_mm: float = DEFAULT_SCALE_MARGIN_MM,
    scale_margin_ratio: float = DEFAULT_SCALE_MARGIN_RATIO,
) -> tuple[float, dict[str, float]]:
    """预测移动后保守安全间隙，并返回两路各自的间隙读数。"""
    ev, per_view = evaluate_collision_gap(
        tool_points,
        ref_points,
        jacobians,
        move_xyz,
        scales_um_per_px=scales_um_per_px,
        joint_residual_tolerance_px=joint_residual_tolerance_px,
        gross_residual_px=gross_residual_px,
        gross_gap_diff_mm=gross_gap_diff_mm,
        gross_gap_diff_ratio=gross_gap_diff_ratio,
        base_margin_mm=base_margin_mm,
        scale_margin_mm=scale_margin_mm,
        scale_margin_ratio=scale_margin_ratio,
    )
    return float(ev.conservative_gap_mm), per_view


def _clamp_relative_to_p0(
    target: tuple[float, float, float],
    p0: tuple[float, float, float],
    max_total_mm: float,
) -> None:
    for axis_name, t, o in zip(("X", "Y", "Z"), target, p0):
        if abs(t - o) > max_total_mm + 1e-9:
            raise ValueError(f"{axis_name} 相对 P0 累计位移 {abs(t - o):.3f} mm 超过上限 {max_total_mm:g} mm")


class ToolAlignmentSession:
    """管理单个工具的 100/110 姿态探测（4 步）、对准收敛与防撞检查。"""

    def __init__(
        self,
        tool: int,
        target_xy_mm: tuple[float, float],
        travel: tuple[tuple[float, float], ...] | None = None,
        config: AlignConfig | dict | None = None,
        *,
        station_xy_half_mm: float = 3.0,
        station_z_max_mm: float = 0.0,
        scales_um_per_px: dict[str, float] | None = None,
    ) -> None:
        if tool not in (1, 2):
            raise ValueError(f"工具号无效：{tool}")
        if isinstance(config, AlignConfig):
            self.cfg = config
        elif isinstance(config, dict):
            self.cfg = AlignConfig(**{k: v for k, v in config.items() if k in AlignConfig.__dataclass_fields__})
        else:
            self.cfg = AlignConfig()
        self.tool = tool
        self.target_xy_mm = (float(target_xy_mm[0]), float(target_xy_mm[1]))
        self.travel = travel
        self.station_xy_half_mm = float(station_xy_half_mm)
        self.station_z_max_mm = float(station_z_max_mm)
        self.scales_um_per_px = scales_um_per_px or station_scales_um_per_px()

        self.p0: tuple[float, float, float] | None = None
        self.probe_index: int = 0  # 已发出的探测步数 0..4
        self.probe_poses: list[tuple[float, float, float]] = []
        self.probe_tool_uv: list[dict[str, tuple[float, float]]] = []
        self.probe_ref_uv: list[dict[str, tuple[float, float]]] = []
        self.jacobians: dict[str, np.ndarray] = {}
        self.jacobian_estimator = OnlineJacobianEstimator(innovation_gate_px=self.cfg.gross_residual_px)
        self.jacobian_fit_info: dict[str, dict] = {}
        self.align_iteration: int = 0
        self._clearance_lift_pending = False
        self.last_target: tuple[float, float, float] | None = None
        self.last_delta_xy: tuple[float, float] | None = None
        self.last_gap_mm: float | None = None
        self.last_predicted_gap_mm: float | None = None
        self.last_clearance_eval: ClearanceEvaluation | None = None
        self.p_final: tuple[float, float, float] | None = None
        self.offset_xy: tuple[float, float] | None = None
        self.history: list[dict] = []

    def _clearance_kwargs(self) -> dict:
        return {
            "scales_um_per_px": self.scales_um_per_px,
            "gross_residual_px": self.cfg.gross_residual_px,
            "gross_gap_diff_mm": self.cfg.gross_gap_diff_mm,
            "gross_gap_diff_ratio": self.cfg.gross_gap_diff_ratio,
            "scale_margin_mm": self.cfg.safety_margin_fallback_mm,
            "scale_margin_ratio": self.cfg.scale_mode_relative_tol,
        }

    def _probe_targets(self, p0: tuple[float, float, float]) -> list[tuple[float, float, float]]:
        sxy = float(self.cfg.probe_step_xy_mm)
        sz = float(self.cfg.probe_step_z_mm)
        return [
            (p0[0] + sxy, p0[1], p0[2]),
            (p0[0], p0[1] + sxy, p0[2]),
            (p0[0], p0[1], p0[2] + sz),
            (p0[0], p0[1], p0[2] - sz),
        ]

    def _preliminary_jacobians(self) -> dict[str, np.ndarray]:
        """当尚未完成第 4 步 Z-2 时，用前三步（含 Z+2）估出临时雅可比供防撞检查。"""
        if self.jacobians:
            return self.jacobians
        if len(self.probe_poses) < 4:
            return {}
        out: dict[str, np.ndarray] = {}
        p0 = np.asarray(self.probe_poses[0], dtype=float)
        uv0 = self.probe_tool_uv[0]
        for view in ("front", "side"):
            samples = [
                (
                    np.asarray(pose, dtype=float) - p0,
                    np.asarray(uvs[view], dtype=float) - np.asarray(uv0[view], dtype=float),
                )
                for pose, uvs in zip(self.probe_poses[1:], self.probe_tool_uv[1:])
            ]
            out[view] = fit_view_jacobian(samples).jacobian
        return out

    def _check_camera_roles(self) -> None:
        """正面相机水平像素应主要随 X 变化、侧面随 Y 变化；反了说明两台对刀相机插口角色对调。"""
        front_x, front_y = (abs(float(v)) for v in self.jacobians["front"][0, :2])
        side_x, side_y = (abs(float(v)) for v in self.jacobians["side"][0, :2])
        ratio = float(self.cfg.camera_role_ratio)
        if front_x < ratio * front_y or side_y < ratio * side_x:
            raise ValueError(
                "正面/侧面对刀相机疑似对调：正面相机水平像素随 X、Y 的变化为 "
                f"{front_x:.1f}/{front_y:.1f} px/mm，侧面为 {side_x:.1f}/{side_y:.1f} px/mm"
                "（正面应主要随 X、侧面应主要随 Y）。请检查两台对刀相机的 USB 插口是否插反"
            )

    def _fit_all_jacobians(self) -> None:
        p0 = np.asarray(self.probe_poses[0], dtype=float)
        uv0 = self.probe_tool_uv[0]
        for view in ("front", "side"):
            samples = [
                (
                    np.asarray(pose, dtype=float) - p0,
                    np.asarray(uvs[view], dtype=float) - np.asarray(uv0[view], dtype=float),
                )
                for pose, uvs in zip(self.probe_poses[1:], self.probe_tool_uv[1:])
            ]
            fit = fit_view_jacobian(samples)
            if fit.rms_px > self.cfg.max_jacobian_rms_px:
                raise ValueError(f"{view} 雅可比拟合 RMS {fit.rms_px:.3f} > {self.cfg.max_jacobian_rms_px:g} px")
            if fit.condition_number > self.cfg.max_jacobian_condition:
                raise ValueError(f"{view} 雅可比条件数 {fit.condition_number:.1f} > {self.cfg.max_jacobian_condition:g}")
            self.jacobians[view] = fit.jacobian
            self.jacobian_fit_info[view] = {
                "matrix": fit.jacobian.tolist(),
                "rms_px": float(fit.rms_px),
                "condition_number": float(fit.condition_number),
            }
        self._check_camera_roles()
        self.jacobians = self.jacobian_estimator.set_prior(
            self.jacobians,
            list(zip(self.probe_poses, self.probe_tool_uv)),
        )

    def _raise_for_clearance(
        self,
        target: tuple[float, float, float],
        prediction: ClearanceEvaluation,
        predict: Callable[[tuple[float, float, float]], ClearanceEvaluation],
    ) -> tuple[tuple[float, float, float], ClearanceEvaluation]:
        for _ in range(3):
            gap = prediction.conservative_gap_mm
            if gap >= self.cfg.align_clearance_mm:
                break
            lift_mm = self.cfg.align_clearance_mm - gap + 0.2
            target = (target[0], target[1], target[2] + lift_mm)
            guard_position(target, self.travel, "对准间隙不足抬升 Z")
            _clamp_relative_to_p0(target, self.p0, self.cfg.max_total_mm)
            prediction = predict(target)
        return target, prediction

    def _collision(self, current_gap: float, prediction: ClearanceEvaluation, reason: str) -> dict:
        self.last_predicted_gap_mm = float(prediction.conservative_gap_mm)
        return {
            "status": "collision",
            "reason": f"标准尖间隙不足：已尝试抬高 Z 仍不足（{reason}）",
            "current_gap_mm": current_gap,
            "predicted_gap_mm": self.last_predicted_gap_mm,
            "uncertainty_margin_mm": prediction.uncertainty_margin_mm,
            "per_view_gap_mm": {"front": prediction.front_gap_mm, "side": prediction.side_gap_mm},
            "clearance_eval": prediction.to_dict(),
        }

    def _record_move(
        self, actual, target, phase, current_gap, prediction, *,
        kind, lift_reason=None, before_lift=None, **details,
    ) -> dict:
        self.last_target = target
        self.last_predicted_gap_mm = float(prediction.conservative_gap_mm)
        entry = {
            "kind": kind,
            **details,
            "current_gap_mm": current_gap,
            "predicted_gap_mm": self.last_predicted_gap_mm,
            "uncertainty_margin_mm": prediction.uncertainty_margin_mm,
        }
        if lift_reason:
            entry.update(
                reason=lift_reason,
                predicted_gap_before_lift_mm=float(before_lift.conservative_gap_mm),
            )
        self.history.append({**entry, "actual_xyz": list(actual), "target_xyz": list(target)})
        return {"status": "move", "phase": phase, "target": target, **entry}

    def _recover_current_clearance(self, actual, current, predict) -> dict:
        gap = float(current.conservative_gap_mm)
        if self._clearance_lift_pending:
            return self._collision(gap, current, f"纯抬 Z 后重新识别的保守间隙仅 {gap:.3f} mm")
        try:
            target, prediction = self._raise_for_clearance(actual, current, predict)
        except (GuardError, ValueError, np.linalg.LinAlgError) as exc:
            return self._collision(gap, current, str(exc))
        if prediction.conservative_gap_mm < self.cfg.align_clearance_mm:
            return self._collision(gap, prediction, "纯抬 Z 三次预测仍未达到对准间隙")
        self._clearance_lift_pending = True
        return self._record_move(
            actual, target, "aligning" if self.jacobians else "probing", gap, prediction,
            kind="lift", lift_reason="当前间隙不足，已抬 Z 再识别", before_lift=current,
            probe_step=self.probe_index, align_iteration=self.align_iteration, delta_xy_mm=(0.0, 0.0),
        )

    def step(
        self,
        actual_xyz: tuple[float, float, float],
        tool_points: dict[str, tuple[float, float]],
        ref_points: dict[str, tuple[float, float]],
    ) -> dict:
        """处理一次 100/110 到位观测，返回 next_phase / target / converged / collision / failed 决策。"""
        actual = tuple(float(v) for v in actual_xyz)
        if self.jacobians and self.jacobian_estimator.initialized:
            self.jacobian_estimator.update(actual, tool_points)
            self.jacobians = self.jacobian_estimator.jacobians

        def predict(target):
            move = tuple(t - a for t, a in zip(target, actual))
            evaluation, _ = evaluate_collision_gap(
                tool_points, ref_points, jacs, move, **self._clearance_kwargs()
            )
            return evaluation

        try:
            jacs = self._preliminary_jacobians()
            cur_eval = predict(actual)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return {"status": "failed", "reason": str(exc)}
        cur_gap = float(cur_eval.conservative_gap_mm)
        self.last_gap_mm = cur_gap
        self.last_clearance_eval = cur_eval

        if self.p0 is None:
            self.p0 = actual
        try:
            if self.travel is None:
                self.travel = station_travel(
                    self.p0,
                    xy_half=self.station_xy_half_mm,
                    z_max=self.station_z_max_mm,
                )
            guard_position(actual, self.travel, "对刀相机对准当前坐标")
        except GuardError as exc:
            return {"status": "failed", "reason": str(exc)}

        if cur_gap < self.cfg.min_gap_mm:
            return self._recover_current_clearance(actual, cur_eval, predict)

        # 阶段 1：姿态探测，第四步可改为向上，拟合使用实际到达坐标。
        if not self.jacobians:
            self.probe_poses.append(actual)
            self.probe_tool_uv.append({k: tuple(map(float, v)) for k, v in tool_points.items()})
            self.probe_ref_uv.append({k: tuple(map(float, v)) for k, v in ref_points.items()})

            if len(self.probe_poses) <= 4:
                probe_origin = self.probe_poses[0]
                targets = self._probe_targets(probe_origin)
                nxt = targets[len(self.probe_poses) - 1]
                self.probe_index = len(self.probe_poses)
                self._clearance_lift_pending = False
                where = f"姿态测量第 {self.probe_index}/4 步"
                before_lift = None
                try:
                    jacs = self._preliminary_jacobians()
                    if self.probe_index < 4:
                        guard_position(nxt, self.travel, where)
                    pred_eval = predict(nxt)
                    if self.probe_index == 4 and pred_eval.conservative_gap_mm < self.cfg.align_clearance_mm:
                        before_lift = pred_eval
                        nxt = (*probe_origin[:2], probe_origin[2] + 2 * self.cfg.probe_step_z_mm)
                        guard_position(nxt, self.travel, where)
                        pred_eval = predict(nxt)
                    elif self.probe_index == 4:
                        guard_position(nxt, self.travel, where)
                except (GuardError, ValueError, np.linalg.LinAlgError) as exc:
                    if before_lift is not None:
                        return self._collision(cur_gap, before_lift, str(exc))
                    return {"status": "failed", "reason": str(exc)}
                pred_gap = float(pred_eval.conservative_gap_mm)
                self.last_predicted_gap_mm = pred_gap
                if pred_gap < self.cfg.min_gap_mm:
                    if before_lift is not None:
                        return self._collision(cur_gap, pred_eval, f"向上探测的预测间隙仅 {pred_gap:.3f} mm")
                    return {
                        "status": "collision",
                        "reason": (
                            f"标准尖间隙不足：执行探测步后预测保守竖直间隙 {pred_gap:.3f} mm"
                            f"（余量 {pred_eval.uncertainty_margin_mm:.3f} mm）< {self.cfg.min_gap_mm:g} mm"
                        ),
                        "current_gap_mm": cur_gap,
                        "predicted_gap_mm": pred_gap,
                        "uncertainty_margin_mm": pred_eval.uncertainty_margin_mm,
                        "clearance_eval": pred_eval.to_dict(),
                    }
                return self._record_move(
                    actual, nxt, "probing", cur_gap, pred_eval, probe_step=self.probe_index,
                    kind="lift" if before_lift is not None else "probe",
                    lift_reason="向下探测预测间隙不足，已改为抬 Z 探测再识别" if before_lift is not None else None,
                    before_lift=before_lift,
                )

            # 已集齐起始位置和四个探测点，拟合相机雅可比。
            try:
                self._fit_all_jacobians()
                jacs = self.jacobians
                cur_eval = predict(actual)
            except (ValueError, np.linalg.LinAlgError) as exc:
                return {"status": "failed", "reason": str(exc)}
            cur_gap = float(cur_eval.conservative_gap_mm)
            self.last_gap_mm = cur_gap
            self.last_clearance_eval = cur_eval
            if cur_gap < self.cfg.min_gap_mm:
                return self._recover_current_clearance(actual, cur_eval, predict)

        self._clearance_lift_pending = False
        # 阶段 2：用已拟合雅可比解算 Δx / Δy 并判收敛或下发对准移动
        dx, _, _ = solve_view_delta(tool_points["front"], ref_points["front"], self.jacobians["front"][:, 0], self.jacobians["front"][:, 2])
        dy, _, _ = solve_view_delta(tool_points["side"], ref_points["side"], self.jacobians["side"][:, 1], self.jacobians["side"][:, 2])
        self.last_delta_xy = (dx, dy)
        if abs(dx) <= self.cfg.align_tol_mm and abs(dy) <= self.cfg.align_tol_mm:
            self.p_final = actual
            offset_xy_uncorrected = (
                float(actual[0] - self.target_xy_mm[0]),
                float(actual[1] - self.target_xy_mm[1]),
            )
            self.offset_xy = (
                float(actual[0] + dx - self.target_xy_mm[0]),
                float(actual[1] + dy - self.target_xy_mm[1]),
            )
            self.history.append({
                "kind": "converged",
                "align_iteration": self.align_iteration,
                "actual_xyz": list(actual),
                "delta_xy_mm": [dx, dy],
                "current_gap_mm": cur_gap,
                "p_final_xyz": list(self.p_final),
                "offset_xy_uncorrected_mm": list(offset_xy_uncorrected),
                "offset_xy_mm": list(self.offset_xy),
            })
            return {
                "status": "converged",
                "align_iteration": self.align_iteration,
                "delta_xy_mm": (dx, dy),
                "current_gap_mm": cur_gap,
                "p_final": self.p_final,
                "offset_xy_uncorrected": offset_xy_uncorrected,
                "offset_xy": self.offset_xy,
            }

        self.align_iteration += 1
        if self.align_iteration > self.cfg.max_align_iterations:
            return {
                "status": "failed",
                "reason": f"对准超过最大轮次 {self.cfg.max_align_iterations} 仍未收敛（ΔX={dx:+.3f}, ΔY={dy:+.3f} mm）",
                "delta_xy_mm": (dx, dy),
                "current_gap_mm": cur_gap,
            }

        step_x = float(np.clip(dx, -self.cfg.max_step_mm, self.cfg.max_step_mm))
        step_y = float(np.clip(dy, -self.cfg.max_step_mm, self.cfg.max_step_mm))
        # 12-04 用户定：XY 对准在起始高度 P0 附近做（离标定尖近，雅可比 Z 列误差影响小），
        # 探测结束后无论停在高位还是低位都回到 P0 高度；间隙不足时由 _raise_for_clearance 再抬。
        nxt = (actual[0] + step_x, actual[1] + step_y, self.p0[2])

        try:
            guard_position(nxt, self.travel, f"对准第 {self.align_iteration} 轮")
            _clamp_relative_to_p0(nxt, self.p0, self.cfg.max_total_mm)
        except (GuardError, ValueError) as exc:
            return {
                "status": "failed",
                "reason": str(exc),
                "delta_xy_mm": (dx, dy),
                "current_gap_mm": cur_gap,
            }

        try:
            pred_eval = predict(nxt)
            before_lift = predict((*nxt[:2], actual[2])) if nxt[2] > actual[2] else pred_eval
        except (ValueError, np.linalg.LinAlgError) as exc:
            return {
                "status": "failed",
                "reason": str(exc),
                "delta_xy_mm": (dx, dy),
                "current_gap_mm": cur_gap,
            }
        try:
            nxt, pred_eval = self._raise_for_clearance(nxt, pred_eval, predict)
        except (GuardError, ValueError, np.linalg.LinAlgError) as exc:
            return self._collision(cur_gap, pred_eval, str(exc))
        pred_gap = pred_eval.conservative_gap_mm
        if pred_gap < self.cfg.min_gap_mm:
            return self._collision(cur_gap, pred_eval, f"三次抬升后预测保守间隙仅 {pred_gap:.3f} mm")

        lift_reason = None
        if nxt[2] > actual[2]:
            if before_lift.conservative_gap_mm < self.cfg.align_clearance_mm:
                lift_reason = "对准移动预测间隙不足，已抬 Z 再识别"
            else:
                lift_reason = "已抬 Z 回到 P0 高度再识别"
        return self._record_move(
            actual, nxt, "aligning", cur_gap, pred_eval,
            kind="lift" if lift_reason else "align", lift_reason=lift_reason, before_lift=before_lift,
            align_iteration=self.align_iteration, delta_xy_mm=(dx, dy), step_xy_mm=(step_x, step_y),
        )
