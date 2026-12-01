"""双相机对刀迭代子树及单一职责业务叶。"""

from dataclasses import replace
import logging
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import yaml
from autoweaver.motion_policy.nodes.control.fallback import Fallback
from autoweaver.motion_policy.nodes.control.sequence import Sequence
from autoweaver.motion_policy.nodes.node import TreeNode, Status

from nest_clear.comm.position import DEFAULT_FINAL_CHECK_TOL_MM, check_final_position, format_settle_diagnostic
from nest_clear.guard import GuardError, diagnostic, format_pose, station_travel
from nest_clear.plan.scan_path import guard_position
from nest_clear.record.summary import write_tooltip_summary
from nest_clear.tooltip import check_quality, compute_compensation, is_aligned, solve_correction, fit_view_jacobian
from nest_clear.tooltip.factory import baseline_detector_warning
from nest_clear.tooltip.jacobian_quality import check_station_jacobians
from nest_clear.baseline.tip_display import TipDisplay, TipDisplayConfig, display_frames
from nest_clear.baseline.runout import FRAME_COUNT, FRAME_QUALITY_PASSED, measure_station_tip_frames
from nest_clear.tooltip.store import load_baseline, save_tools
from nest_clear.tooltip.click import confirm_tip, _DISPLAY_ERROR
from .context import FlowContext
from .leaves import CallWorker, Instant, Predicate, SettlePosition
from .modes import Mode, transition
from nest_clear.preview.control import close_for_mode

logger = logging.getLogger("nest_clear.flow.calibration")


def save_session_record(ctx, session, result, reason=None):
    directory = getattr(ctx.events, 'run_directory', None)
    if directory is None:
        return
    path = Path(directory) / 'tooltip' / str(session['task_ids'][0]) / 'session_record.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**session, 'result': result, 'reason': reason}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def view_settings():
    from nest_clear.baseline.session import settings
    return settings(Path(__file__).resolve().parents[3] / 'config' / 'tooltip_baseline.yaml')


def _station_jacobian_quality(views):
    from nest_clear.baseline.session import station_scales_um_per_px

    return check_station_jacobians(
        {view.name: view.jacobian for view in views},
        {name: scale / 1000 for name, scale in station_scales_um_per_px(view_settings()).items()},
    )


def fail(reason: str, hint: str = "检查对刀基准、相机和设备位置。") -> None:
    """将对刀业务错误交给子树的 131 出口。"""
    raise GuardError("TOOLTIP-FAILED", reason, "对刀", hint)


def _session_station_travel(ctx: FlowContext, session: dict) -> tuple[tuple[float, float], ...]:
    """构造换针对刀会话的对刀站允许范围：以首个请求实际坐标为中心 XY±3、Z≤0。"""
    cfg = ctx.config.tool_calibration
    return station_travel(session["station_origin"], xy_half=cfg.station_xy_half_mm, z_max=cfg.station_z_max_mm)


def _correction_step(delta, cfg):
    """Z 下行前先消除超差的 XY；每轮执行后重新采图求解。"""
    step = np.clip(delta, -cfg.max_step_mm, cfg.max_step_mm)
    if step[2] < 0:
        if np.any(np.abs(delta[:2]) > cfg.tip_tolerance_mm):
            step[2] = 0
        else:
            step[:2] = 0
    return step


def change_mode(bb: object, ctx: FlowContext, target: Mode, name: str) -> None:
    """执行合法模式切换并记录请求上下文。"""
    current = bb.read("mode")
    if current != target:
        if current == Mode.IDLE:
            close_for_mode(ctx.events, target.value, bb.read('task_id'), bb.read('request_func'))
        bb.write("mode", transition(current, target), name)
        ctx.events.emit("mode_change", previous_mode=current.value, mode=target.value,
                        task_id=bb.read("task_id"), request_func=bb.read("request_func"),
                        scan_index=bb.read("next_index"))


class CheckSession(Instant):
    """130 仅接受已经返回完成码的会话。"""
    def __init__(self) -> None:
        super().__init__(name="检查对刀会话已结束")

    def perform(self) -> None:
        session = self._blackboard.read("tooltip_session")
        if not session or not session["ended"]:
            fail("收到 130 时对刀会话尚未结束（未回 111/121）")


class SaveCompensation(Instant):
    """核对最终位置，持久化后更新运行中的补偿。"""
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="核对最终坐标并保存补偿")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        session = bb.read("tooltip_session")
        baseline = bb.read("tooltip_baseline")
        actual = bb.read("actual")
        settle = bb.read("actual_settle", None)
        expected = session["aligned_position"]
        cfg = self.ctx.config.tool_calibration
        tol = float(getattr(cfg, "final_check_tol_mm", DEFAULT_FINAL_CHECK_TOL_MM))
        try:
            ok, diffs = check_final_position(actual, expected, tol)
        except ValueError:
            ok, diffs = False, ()
        self.ctx.events.emit("tooltip_consistency", task_id=bb.read("task_id"), tool=session["tool"],
                             expected=expected, actual=actual, realtime=actual,
                             tolerance_mm=tol, diffs=list(diffs), settle=settle, ok=ok)
        if not ok:
            diff_text = [round(d, 4) for d in diffs] if diffs else "无效"
            fail(
                f"130 最终坐标不一致：实测 {format_pose(actual)}，记录 {format_pose(expected)}，"
                f"各轴差 {diff_text} mm，允差 {tol:g} mm（{format_settle_diagnostic(settle)}）"
            )
        final = tuple(float(v) for v in actual)
        guard_position(final, _session_station_travel(self.ctx, session), "换针对刀130核对")
        _check_tooltip_collision(self.ctx, bb, bb.read("tooltip_points"),
                                 tuple(a - b for a, b in zip(final, expected)), observation_xyz=expected)
        # 同一基准像素对应同一工具尖空间点，新针所需的模组位移 Δ = P_final − P0。
        # 挑取坐标使用目标 + 工具补偿，故持久化的绝对补偿 = 基准补偿 + Δ。
        result = compute_compensation(baseline, final)
        new = tuple(float(x) for x in result.offset_xyz)
        delta = [float(x) for x in result.delta_xyz]
        tool = session["tool"]
        old = self.ctx.config.tools[tool - 1]
        try:
            save_tools(Path(cfg.directory) / "tools.yaml", tool, new, source="calibration",
                       task_id=bb.read("task_id"), details={"P0": list(baseline.p0), "P_final": list(final),
                       "delta": delta, "old_compensation": list(old), "new_compensation": list(new)})
        except Exception:
            logger.exception("对刀补偿保存失败，工具 %s", tool)
            raise
        offsets = list(self.ctx.config.tools)
        offsets[tool - 1] = new
        object.__setattr__(self.ctx.config, "tools", tuple(offsets))
        self.ctx.events.meta_update(task_id=bb.read("task_id"), request_func=bb.read("request_func"),
                                    tool=tool, old=old, new=new)
        self.ctx.events.emit("tooltip_compensation", task_id=bb.read("task_id"), tool=tool,
                             old=old, new=new, delta=delta)
        session.update(delta=delta, old_compensation=list(old), new_compensation=list(new))
        auto_confirmed = session.get('auto_confirmed', False)
        message = '已到位，自动完成' if auto_confirmed else '完成'
        warning = session.get('baseline_warning')
        self.ctx.events.emit('tooltip_state', phase='done', message=message,
                             tool=tool, plc_tool_id=bb.read('plc_tool_id'), auto_confirmed=auto_confirmed,
                             camera_settings_warning=f'{warning}　{message}' if warning else None,
                             old_compensation=list(old), new_compensation=list(new), compensation_difference=[n-o for n, o in zip(new, old)], rounds=session.get('rounds', []))
        save_session_record(self.ctx, session, '成功')
        write_tooltip_summary(self.ctx.events, session, "成功")
        change_mode(bb, self.ctx, Mode.IDLE, self.name)
        bb.write("tooltip_session", None, self.name)
        bb.write("tooltip_baseline", None, self.name)
        bb.write("reply_func", 130, self.name)
        bb.write("reply_coordinates", {}, self.name)
        bb.write("reply_tool", None, self.name)


def _record_tooltip_arrival(bb: object, res: object) -> None:
    session = bb.read("tooltip_session", None)
    if session is not None:
        session.setdefault("arrivals", []).append({
            "task_id": bb.read("task_id"),
            "request_func": bb.read("request_func"),
            "actual": list(res.xyz),
            **res.to_record(),
        })


def _tooltip_130_target(bb: object):
    return (bb.read("tooltip_session", None) or {}).get("aligned_position")


def finish_branch(ctx: FlowContext) -> TreeNode:
    """130 完成校验及保存；失败统一回 131。"""
    steps = [
        RecordTask(ctx),
        CheckSession(),
        SettlePosition(
            ctx.board,
            ctx.config,
            ctx.events,
            name="读取实时坐标",
            event_name="tooltip_arrival",
            where="换针对刀130核对",
            target_fn=_tooltip_130_target,
            tol_fn=lambda bb: float(getattr(ctx.config.tool_calibration, "final_check_tol_mm", DEFAULT_FINAL_CHECK_TOL_MM)),
            on_settled=_record_tooltip_arrival,
            timeout_statistic="median",
        ),
        SaveCompensation(ctx),
    ]
    return Fallback([Sequence(steps, name="完成对刀并保存"), CalibrationFailed(ctx)], name="完成对刀或 131")


class StartCalibration(Instant):
    """检查开关与基准并准备新会话。"""
    def __init__(self, ctx: FlowContext) -> None:
        """绑定对刀配置和事件记录器。"""
        super().__init__(name="检查对刀基准")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        tool = 1 if bb.read("request_func") == 100 else 2
        self.ctx.events.tooltip_display_trackers = None
        self.ctx.events.emit("tooltip_start", task_id=bb.read("task_id"), start_task_id=bb.read("task_id"),
                             start_token=self.ctx.events.clock().isoformat(), tool=tool, plc_tool_id=bb.read('plc_tool_id'),
                             phase='starting', message='检查基准和到位')
        session = {"tool": tool, "iterations": 0, "offset": False, "last_position": None,
                   "aligned_position": None,
                   "ended": False, "start_time": self.ctx.events.clock().isoformat(),
                   "task_ids": [bb.read("task_id")], "images": [], "delta": None,
                   "old_compensation": list(self.ctx.config.tools[tool - 1]), "new_compensation": None,
                   "station_origin": None}
        bb.write("tooltip_session", session, self.name)
        if not self.ctx.config.tool_calibration.enabled:
            fail("对刀功能未启用（tool_calibration.enabled=false）")
        path = Path(self.ctx.config.tool_calibration.directory) / f"tool{tool}_baseline.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("status") == "占位，未标定":
            fail(f"工具 {tool} 基准为占位，未标定：{path}")
        from nest_clear.devices.tooltip_camera_store import baseline_differences
        differences = baseline_differences(self.ctx.config, data.get('camera_settings')) if isinstance(data, dict) else []
        warnings = []
        if differences:
            warnings.append('对刀相机设置已变更（' + '、'.join(differences) + '），基准需重建')
        baseline = load_baseline(path)
        version_warning = baseline_detector_warning(baseline.detector, self.ctx.config.tool_calibration.detection)
        if version_warning:
            warnings.append(version_warning)
        if warnings:
            message = '；'.join(warnings)
            session['baseline_warning'] = message
            self.ctx.events.emit('tooltip_settings_warning', task_id=bb.read('task_id'), tool=tool,
                                 camera_settings_warning=message, reason=message, detector=baseline.detector)
        if baseline.tool_name != f"tool{tool}" or {v.name for v in baseline.views} != {"front", "side"}:
            fail(f"工具 {tool} 基准工具号或视图不匹配")
        has_matrices = all(v.jacobian is not None for v in baseline.views)
        quality = _station_jacobian_quality(baseline.views) if has_matrices else None
        session['probing'] = baseline.jacobian_pending or not has_matrices or not quality['passed']
        if session['probing']:
            reason = (quality or {}).get('reason') or (baseline.jacobian_quality or {}).get('reason')
            if reason:
                session['jacobian_rejection'] = reason
                self.ctx.events.emit('tooltip_jacobian_rejected', task_id=bb.read('task_id'), tool=tool,
                                     reason=reason, quality=quality or baseline.jacobian_quality)
            baseline = replace(baseline, views=tuple(replace(view, jacobian=None) for view in baseline.views),
                               jacobian_pending=True, jacobian_measured_at='', jacobian_session='')
        else:
            session['jacobian_quality'] = quality
        session['probe_samples'] = []
        session['rounds'] = []
        bb.write("tooltip_baseline", baseline, self.name)
        bb.write("tooltip_guard_jacobian_cache", None, self.name)
        bb.write("tooltip_session", session, self.name)
        self.ctx.events.emit("tooltip_target", target_uv={view.name: view.target_uv for view in baseline.views})


class RecordTask(Instant):
    """将继续和结束请求加入当前对刀会话。"""
    def __init__(self, ctx: FlowContext) -> None:
        """绑定记录上下文。"""
        super().__init__(name="记录对刀请求")
        self.ctx = ctx

    def perform(self) -> None:
        session = self._blackboard.read("tooltip_session")
        if session:
            session["task_ids"].append(self._blackboard.read("task_id"))


class ArchiveTips(Instant):
    """采图后先提交两个原图，保证检测失败仍可追查。"""
    def __init__(self, ctx: FlowContext) -> None:
        """绑定图片归档器。"""
        super().__init__(name="归档对刀原图")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        session = bb.read("tooltip_session")
        task = bb.read("task_id")
        iteration = len(session["images"]) + 1
        paths = {"task_id": task, "iteration": iteration, "raw": {}, "overlay": {}}
        archive = getattr(self.ctx.events, "archive", None)
        images = bb.read("tooltip_images")
        for view, image in images.items():
            if self.ctx.events.run_directory is not None:
                paths["raw"][view] = getattr(images, "raw_paths", {}).get(view)
            else:
                paths["raw"][view] = archive.calibration(image, session["tool"], task, iteration, view) if archive else None
        session["images"].append(paths)


class CheckPosition(Instant):
    """记录稳定的首轮坐标，或核对上次下发位置。"""
    def __init__(self, ctx: FlowContext, start: bool) -> None:
        """绑定对刀配置和事件记录器。"""
        super().__init__(name="检查对刀实时位置")
        self.ctx = ctx
        self.start = start

    def perform(self) -> None:
        bb = self._blackboard
        session = bb.read("tooltip_session")
        if not session or (not self.start and session["ended"]):
            fail("对刀会话不存在或已经结束")
        actual = bb.read("actual")
        expected = None if self.start else session["last_position"]
        tol = None if self.start else self.ctx.config.tool_calibration.position_tolerance_mm
        ok = False
        try:
            settle = bb.read("actual_settle", None)
            if self.start:
                if settle is not None and not settle["stable"]:
                    fail(f"对刀起点实时坐标未稳定（{format_settle_diagnostic(settle)}）")
                session["station_origin"] = session["last_position"] = tuple(float(v) for v in actual)
            elif not check_final_position(actual, expected, tol)[0]:
                fail(f"对刀位置超差：实际 {format_pose(actual)}，期望 {format_pose(expected)}，公差 {tol} mm")
            elif settle is not None and not settle["stable"]:
                fail(f"对刀到位后实时坐标未稳定（{format_settle_diagnostic(settle)}）")
            guard_position(
                actual,
                _session_station_travel(self.ctx, session),
                f"对刀实时位置 Task_ID={bb.read('task_id')} 工具 {session['tool']}",
            )
            ok = True
        finally:
            self.ctx.events.emit("tooltip_position_check", task_id=bb.read("task_id"), tool=session["tool"],
                                 actual=actual, expected=expected, tolerance_mm=tol, ok=ok)
        if self.start:
            target = Mode.CALIBRATING_1 if session["tool"] == 1 else Mode.CALIBRATING_2
            change_mode(bb, self.ctx, target, self.name)


def record_tip_attempt(ctx, bb, measurement, reason=None):
    session = bb.read('tooltip_session')
    task = bb.read('task_id')
    attempts = session.setdefault('measurements', [])
    attempt = 1 + sum(row['task_id'] == task for row in attempts)
    row = {'task_id': task, 'attempt': attempt, 'measurement': measurement, 'reason': reason}
    attempts.append(row)
    ctx.events.emit('tooltip_measure', tool=session['tool'], **row)


class CaptureTipFrames(CallWorker):
    """Send each attempt through the exclusive camera worker."""
    def __init__(self, ctx):
        self.ctx = ctx
        super().__init__(ctx.board, 'calib_camera', self.payload, 'tooltip_images',
                         name='采集对刀五帧双视图')

    @staticmethod
    def payload(bb):
        session = bb.read('tooltip_session')
        return {'task_id': bb.read('task_id'), 'request_func': bb.read('request_func'),
                'actual': bb.read('actual'), 'target': session['last_position'],
                'iteration': len(session['images']) + 1, 'frames_per_view': FRAME_COUNT,
                'capture_after': time.monotonic()}

    def on_start(self):
        self._blackboard.write('error', None, self.name)
        self._blackboard.write('error_type', None, self.name)
        self._blackboard.write('error_diagnostic', None, self.name)
        status = super().on_start()
        if status == Status.FAILURE:
            record_tip_attempt(self.ctx, self._blackboard, None, self._blackboard.read('error'))
        return status

    def on_running(self):
        status = super().on_running()
        if status == Status.FAILURE:
            record_tip_attempt(self.ctx, self._blackboard, None, self._blackboard.read('error'))
        return status


def _require_tooltip_reference(bb):
    ref_error = bb.read("tooltip_ref_error", None)
    if ref_error:
        fail(f"对刀标定尖不可识别：{ref_error}", "检查标定尖是否进入对刀相机视野及背光均匀性。")
    ref_points = bb.read("tooltip_ref_points", None)
    if not ref_points or any(ref_points.get(view) is None for view in ("front", "side")):
        fail("对刀标定尖不可识别：缺少双路标定尖坐标")
    return ref_points


def _check_tooltip_collision(ctx, bb, points, move_xyz=(0.0, 0.0, 0.0), *, observation_xyz=None):
    """换针对刀前复核标定尖，检查当前与移动后的保守竖直间隙并仅拦明显识别错误。"""
    ref_points = _require_tooltip_reference(bb)
    baseline = bb.read("tooltip_baseline", None)
    jacobians = {view.name: view.jacobian for view in baseline.views} if baseline is not None else {}
    align_cfg = ctx.config.tool_offset.get("align", {})
    min_gap = float(align_cfg.get("min_gap_mm", 1.0))
    from nest_clear.baseline.session import station_scales_um_per_px
    from nest_clear.tooloffset.alignment import AlignConfig, evaluate_collision_gap
    from nest_clear.tooltip.ref_cone_gap import ClearanceRecognitionError, OnlineJacobianEstimator

    gross_residual_px = float(align_cfg.get("gross_residual_px", AlignConfig.gross_residual_px))
    gross_gap_diff_mm = float(align_cfg.get("gross_gap_diff_mm", AlignConfig.gross_gap_diff_mm))
    gross_gap_diff_ratio = float(align_cfg.get("gross_gap_diff_ratio", AlignConfig.gross_gap_diff_ratio))
    scale_margin_mm = float(align_cfg.get("safety_margin_fallback_mm", AlignConfig.safety_margin_fallback_mm))
    scale_margin_ratio = float(align_cfg.get("scale_mode_relative_tol", AlignConfig.scale_mode_relative_tol))

    live_session = bb.read("tooltip_session", None)
    actual = observation_xyz if observation_xyz is not None else bb.read("actual", None)
    if (
        isinstance(live_session, dict)
        and all(jacobians.get(v) is not None for v in ("front", "side"))
        and actual is not None
    ):
        session_id = live_session.get("id") or id(live_session)
        cache = bb.read("tooltip_guard_jacobian_cache", None)
        if not isinstance(cache, dict) or cache.get("session_id") != session_id:
            estimator = OnlineJacobianEstimator(innovation_gate_px=gross_residual_px)
            try:
                estimator.set_prior(jacobians)
            except (ValueError, np.linalg.LinAlgError):
                estimator = None
            cache = {"session_id": session_id, "estimator": estimator}
            bb.write("tooltip_guard_jacobian_cache", cache, "换针对刀防撞")
        estimator = cache.get("estimator")
        if estimator is not None and estimator.initialized:
            estimator.update(actual, points)
            jacobians = estimator.jacobians

    params = {
        "scales_um_per_px": station_scales_um_per_px(view_settings()),
        "gross_residual_px": gross_residual_px,
        "gross_gap_diff_mm": gross_gap_diff_mm,
        "gross_gap_diff_ratio": gross_gap_diff_ratio,
        "scale_margin_mm": scale_margin_mm,
        "scale_margin_ratio": scale_margin_ratio,
    }
    try:
        cur_eval, _ = evaluate_collision_gap(points, ref_points, jacobians, **params)
        pred_eval, _ = evaluate_collision_gap(points, ref_points, jacobians, move_xyz, **params)
    except ClearanceRecognitionError as exc:
        fail(str(exc), "检查两路标定尖与针尖视野及识别状态。")
    except (ValueError, np.linalg.LinAlgError) as exc:
        fail(str(exc), "检查两路标定尖视野及识别状态。")

    # PLC 的 Z− 是下行。即使相机模型的 Z 符号相反，仍按至少相同的间隙缩减量约束下行。
    down_gap = cur_eval.conservative_gap_mm + min(0.0, float(move_xyz[2]))
    gap = min(down_gap, pred_eval.conservative_gap_mm)
    worst_eval = cur_eval if down_gap <= pred_eval.conservative_gap_mm else pred_eval
    if isinstance(live_session, dict):
        live_session["last_clearance"] = {**worst_eval.to_dict(), "conservative_gap_mm": gap}
    if gap < min_gap:
        # 保留当前实测间隙已不足的 999；拒绝尚未执行的危险目标属于业务失败。
        if isinstance(live_session, dict) and observation_xyz is None and cur_eval.conservative_gap_mm < min_gap:
            live_session["measurement_exception"] = True
        fail(
            f"标准尖间隙不足（保守竖直间隙 {gap:.3f} mm < {min_gap:g} mm，余量 {worst_eval.uncertainty_margin_mm:.3f} mm）",
            "请抬高工具 Z 坐标或调整工具高度后重试。",
        )


def publish_tip_display(ctx, points, focus, measurement=None):
    """Publish transient recognition readouts alongside the unfiltered flow state."""
    trackers = getattr(ctx.events, 'tooltip_display_trackers', None)
    if trackers is None:
        cfg = getattr(ctx.config.tool_calibration, 'tip_display', TipDisplayConfig())
        trackers = ctx.events.tooltip_display_trackers = {view: TipDisplay(cfg) for view in ('front', 'side')}
    holds, readings = {}, {}
    for view, point in points.items():
        readings[view] = values = {'tip_uv': point, 'edge_width_px': focus[view].get('edge_width_px')}
        report = (measurement or {}).get('views', {}).get(view, {})
        rows = report.get('frames', [])
        stamps = [row['capture_mono'] for row in rows if row.get('capture_mono') is not None]
        frames = display_frames([row.get('uv') for row in rows], stamps)
        holds[view] = trackers[view].observe(values, frames=frames or None)
    ctx.events.emit('tooltip_display', tip_readings=readings, tip_holds=holds)
    return holds


class DetectTips(Instant):
    """Check all ten frames and pass camera medians to the solver."""
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="检测两视图五帧针尖")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        images = bb.read("tooltip_images")
        cfg = self.ctx.config.tool_calibration
        try:
            _, measurement = measure_station_tip_frames(
                images.frames, cfg.detection, cfg.frame_std_max_px, capture_times=images.capture_times)
            from nest_clear.tooloffset.ref_tip_side import measure_ref_tip_frames, station_ref_config
            _, ref_measurement = measure_ref_tip_frames(
                images.frames,
                station_ref_config(self.ctx.config),
                std_max=cfg.frame_std_max_px,
            )
        except Exception as exc:
            record_tip_attempt(self.ctx, bb, None, str(exc))
            bb.read('tooltip_session')['measurement_exception'] = True
            bb.write('error', str(exc), self.name)
            bb.write('error_diagnostic', diagnostic(exc, where=self.name), self.name)
            return  # Leave the capture retry and send the exception through the reply path.
        finally:
            images.frames.clear()  # The worker retains its response. Keep only the representative images.
        ref_views = ref_measurement.get("views", {})
        ref_points = {v: tuple(ref_views[v]["median_uv"]) for v in ("front", "side") if ref_views.get(v, {}).get("median_uv")} if not ref_measurement.get("rejected") else None
        bb.write("tooltip_ref_points", ref_points, self.name)
        bb.write("tooltip_ref_error", ref_measurement.get("reason") or None, self.name)
        reason = measurement['reason']
        record_tip_attempt(self.ctx, bb, measurement, reason or None)
        points, focus = {}, {}
        for view, report in measurement['views'].items():
            points[view] = tuple(report['median_uv']) if report['accepted'] else None
            focus[view] = {'focused': report['accepted'], 'coarse': not report['accepted'],
                           'edge_width_px': report['median_edge_width_px'],
                           'width_px': report['median_width_px'],
                           'max_edge_width_px': report['max_edge_width_px'],
                           'diagnostic': '；'.join(report['reasons']) or FRAME_QUALITY_PASSED,
                           **report['detector']}
        bb.write("tooltip_focus", focus, self.name)
        session = bb.read("tooltip_session")
        holds = publish_tip_display(self.ctx, points, focus, measurement)
        paths = session["images"][-1]
        archive = getattr(self.ctx.events, "archive", None)
        targets = {view.name: view.target_uv for view in bb.read("tooltip_baseline").views}
        visual = view_settings()
        for view in ("front", "side"):
            paths["overlay"][view] = archive.calibration(
                images[view], session["tool"], bb.read("task_id"), paths["iteration"], view,
                points[view], targets[view], paths["raw"].get(view), focus=focus,
                um_per_px=visual['main_um_per_px' if view == 'front' else 'aux_um_per_px'],
                radius_mm=visual['main_tol_mm'], threshold=cfg.detection[view]['threshold'],
                hold=holds.get(view), ref_point=(ref_points or {}).get(view)) if archive else None
        bb.write("tooltip_points", points, self.name)
        if reason:
            self.ctx.events.emit("tooltip_reliability", task_id=bb.read("task_id"), reliable=False,
                                 reasons=[r for view in measurement['views'].values() for r in view['reasons']])
            fail(reason, "检查背光与曝光，以及针尖是否在画面内。")


class SolveTips(Instant):
    """求解修正量、以正面 Z 为准并记录质量诊断。"""
    def __init__(self, ctx: FlowContext) -> None:
        """绑定对刀配置和事件记录器。"""
        super().__init__(name="求解针尖修正并检查质量")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        baseline = bb.read("tooltip_baseline")
        points = bb.read("tooltip_points")
        cfg = self.ctx.config.tool_calibration
        focus = bb.read("tooltip_focus")
        reasons = []
        for view in baseline.views:
            f = focus[view.name]
            camera = {"front": "正面", "side": "侧面"}.get(view.name, view.name)
            if points[view.name] is None:
                diagnostic = {"no dark component": "图像中未找到暗色针尖区域",
                              "largest component is too small": "图像中的暗色针尖区域过小"}.get(f.get("diagnostic"), f.get("diagnostic") or "检测失败")
                reasons.append(f"{camera}相机无法识别针尖：{diagnostic}")
            if f["coarse"]: reasons.append(f"{camera}相机 coarse 粗定位：{f.get('diagnostic') or '识别不准'}")
            if view.width_px is not None and f["width_px"] is not None and abs(f["width_px"] / view.width_px - 1) > .3:
                reasons.append(f"{camera}相机针尖宽度超差")
        if any(points[v] is None for v in points):
            self.ctx.events.emit("tooltip_reliability", task_id=bb.read("task_id"), reliable=False, reasons=reasons)
            fail("；".join(reasons), "检查背光与曝光，以及针尖是否在画面内。")
        # J Δxyz = target_uv − measured_uv；解是从本轮实际位置出发的位移。
        result = solve_correction(points, baseline, primary_view="front")
        estimates = result.axis_estimates["z"]
        if "front" not in estimates:
            fail("正面相机基准无法观测 Z 轴")
        delta = result.delta_xyz.copy()
        delta[2] = estimates["front"]
        residuals = {}
        mm = {}
        for view in baseline.views:
            j = np.asarray(view.jacobian)
            residuals[view.name] = j @ delta - (np.asarray(view.target_uv) - points[view.name])
            mm[view.name] = np.linalg.pinv(j) @ residuals[view.name]
        result = replace(result, delta_xyz=delta, residuals_uv=residuals, residuals_mm=mm)
        cfg = self.ctx.config.tool_calibration
        quality = check_quality(result, cfg.max_residual_mm, cfg.max_condition)
        disagreement = result.axis_disagreement.get("z", 0.0)
        self.ctx.events.emit("tooltip_detect", task_id=bb.read("task_id"), tool=bb.read("tooltip_session")["tool"],
                             images=bb.read("tooltip_session")["images"][-1],
                             pixels=points, focus=bb.read("tooltip_focus"), delta=delta.tolist(),
                             residuals_uv={k: v.tolist() for k, v in residuals.items()},
                             residuals_mm=quality.residuals_mm, condition_number=result.condition_number,
                             z_disagreement_mm=disagreement)
        if not quality.ok or disagreement > cfg.z_disagreement_mm:
            logger.warning("对刀质量告警：残差=%s，条件数=%s，Z 分歧=%s",
                           quality.residuals_mm, quality.condition_number, disagreement)
            self.ctx.events.emit("tooltip_quality_warning", task_id=bb.read("task_id"),
                                 residuals_mm=quality.residuals_mm, condition_number=quality.condition_number,
                                 z_disagreement_mm=disagreement, quality_ok=quality.ok)
        if cfg.quality_hard_fail:
            for name, value in quality.residuals_mm.items():
                if value > cfg.max_residual_mm:
                    camera = {"front": "正面", "side": "侧面"}.get(name, name)
                    reasons.append(f"{camera}相机投影残差 {value:.3f} mm 超过阈值 {cfg.max_residual_mm:.3f} mm")
            if result.condition_number > cfg.max_condition:
                reasons.append(f"条件数 {result.condition_number:.3f} 超过阈值 {cfg.max_condition:.3f}")
            if disagreement > cfg.z_disagreement_mm:
                reasons.append(f"两视图 Z 分歧 {disagreement:.3f} mm 超过阈值 {cfg.z_disagreement_mm:.3f} mm")
        if is_aligned(result, cfg.tip_tolerance_mm):
            reasons.extend(f"{'正面' if v == 'front' else '侧面'}相机不清晰" for v in focus if not focus[v]["focused"])
        self.ctx.events.emit("tooltip_reliability", task_id=bb.read("task_id"), reliable=not reasons, reasons=reasons)
        if reasons: fail("对刀不可靠：" + "；".join(reasons))
        bb.write("tooltip_result", result, self.name)


def _click_process(connection, images, points, tool):
    try:
        results = {}
        for view in ("front", "side"):
            results[view] = confirm_tip(images[view], points[view], f"{view} 工具{tool} 对刀")
            if results[view].point_uv is None:
                break
        connection.send(results)
    except BaseException as exc:
        connection.send(str(exc))
    finally:
        connection.close()


class ReliableTips(TreeNode):
    """不可靠时在独立进程显示窗口，tick 只轮询管道。"""
    def __init__(self, ctx):
        super().__init__(name="针尖可靠性和人工确认")
        self.ctx = ctx
        self.process = None

    def on_start(self):
        self.process = None
        bb = self._blackboard
        try:
            detect = DetectTips(self.ctx); detect._blackboard = bb; detect.perform()
            solve = SolveTips(self.ctx); solve._blackboard = bb; solve.perform()
            return Status.SUCCESS
        except Exception as exc:
            bb.write("error", str(exc), self.name)
            self.reason = str(exc)
            focus = bb.read('tooltip_focus', {})
            if any(item.get('method') == 'trident' and (item.get('coarse') or not item.get('focused')) for item in focus.values()):
                return Status.FAILURE
            if not isinstance(exc, GuardError) or self.ctx.config.tool_calibration.unreliable_action != "click":
                return Status.FAILURE
            parent, child = mp.get_context("spawn").Pipe(False)
            self.connection = parent
            self.process = mp.get_context("spawn").Process(target=_click_process, args=(child, bb.read("tooltip_images"), bb.read("tooltip_points"), bb.read("tooltip_session")["tool"]))
            self.process.start(); child.close()
            self.started = time.monotonic()
            return Status.RUNNING

    def on_halted(self):
        if self.process is not None and self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=0.1)
        if self.process is not None:
            self.connection.close()

    def on_running(self):
        bb = self._blackboard
        if self.connection.poll():
            try: result = self.connection.recv()
            except EOFError: result = _DISPLAY_ERROR
            self.process.join(timeout=0)
            self.connection.close()
            if isinstance(result, dict) and (len(result) != 2 or any(r.point_uv is None for r in result.values())):
                for view, r in result.items():
                    auto = bb.read("tooltip_points")[view]
                    correction = float(np.linalg.norm(np.asarray(r.point_uv) - auto)) if r.point_uv is not None and auto is not None else None
                    info = dict(camera=view, tool=bb.read("tooltip_session")["tool"], auto_point=auto, manual_point=r.point_uv,
                                correction_px=correction, correction_mm=correction * view_settings()['main_um_per_px' if view == 'front' else 'aux_um_per_px'] / 1000 if correction is not None else None,
                                elapsed_s=r.elapsed_s, source=r.source)
                    self.ctx.events.emit("tip_click", task_id=bb.read("task_id"), **info)
                    bb.read("tooltip_session").setdefault("tip_clicks", []).append(info)
            if not isinstance(result, dict) or len(result) != 2 or any(r.point_uv is None for r in result.values()):
                bb.write("error", getattr(self, "reason", "") + "；人工点击取消或窗口失败：" + str(result), self.name)
                return Status.FAILURE
            points = bb.read("tooltip_points")
            focus = bb.read("tooltip_focus")
            session = bb.read("tooltip_session")
            for view, r in result.items():
                auto = points[view]
                correction = float(np.linalg.norm(np.asarray(r.point_uv) - auto)) if auto is not None else None
                info = dict(camera=view, tool=session["tool"], auto_point=auto, manual_point=r.point_uv,
                            correction_px=correction, correction_mm=correction * view_settings()['main_um_per_px' if view == 'front' else 'aux_um_per_px'] / 1000 if correction is not None else None,
                            elapsed_s=r.elapsed_s, source=r.source)
                self.ctx.events.emit("tip_click", task_id=bb.read("task_id"), **info)
                session.setdefault("tip_clicks", []).append(info)
                points[view] = r.point_uv
                focus[view].update(coarse=False, focused=True, width_px=None)
            bb.write("tooltip_points", points, self.name)
            bb.write("tooltip_focus", focus, self.name)
            publish_tip_display(self.ctx, points, focus)
            try:
                solve = SolveTips(self.ctx); solve._blackboard = bb; solve.perform()
                return Status.SUCCESS
            except Exception as exc:
                bb.write("error", str(exc), self.name); return Status.FAILURE
        if time.monotonic() - self.started >= self.ctx.config.tool_calibration.click_timeout_s or not self.process.is_alive():
            reason = "人工点击超时" if self.process.is_alive() else _DISPLAY_ERROR
            if self.process.is_alive(): self.process.terminate()
            self.process.join(timeout=0.1); self.connection.close()
            bb.write("error", getattr(self, "reason", "") + "；" + reason, self.name)
            return Status.FAILURE
        return Status.RUNNING


class PrepareCalibrationReply(Instant):
    """判断收敛或守卫并准备下一次偏移。"""
    def __init__(self, ctx: FlowContext) -> None:
        """绑定对刀配置和事件记录器。"""
        super().__init__(name="准备对刀偏移或完成")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        session = dict(bb.read("tooltip_session"))
        tool = session["tool"]
        result = bb.read("tooltip_result")
        focus = bb.read("tooltip_focus")
        aligned = is_aligned(result, self.ctx.config.tool_calibration.tip_tolerance_mm)
        focused = all(focus[v]["focused"] for v in ("front", "side"))
        session["final_edge_width_px"] = {v: focus[v]["edge_width_px"] for v in focus}
        if not focused:
            session["defocus_iterations"] = session.get("defocus_iterations", 0) + 1
        session["defocus_hold_count"] = session.get("defocus_hold_count", 0) + 1 if aligned and not focused else 0
        if aligned and not focused:
            details = "；".join(f"{'正面' if v == 'front' else '侧面'}相机边缘宽度 {focus[v]['edge_width_px']} px，阈值 {focus[v]['max_edge_width_px']} px" for v in focus if not focus[v]["focused"])
            logger.warning("对刀位置仍离焦：%s；检查对焦/针尖是否在景深内", details)
            self.ctx.events.emit("tooltip_defocus_hold", task_id=bb.read("task_id"), tool=tool, focus=focus, count=session["defocus_hold_count"])
            bb.write("tooltip_session", session, self.name)
            if session["defocus_hold_count"] >= 3:
                fail("针尖在对准位置仍不清晰，镜头焦点与基准位置不一致", "检查对焦/针尖是否在景深内。")
        if aligned and focused:
            _check_tooltip_collision(self.ctx, bb, bb.read("tooltip_points"), (0.0, 0.0, 0.0))
            session.update(ended=True, aligned_position=tuple(bb.read("actual")))
            func = 111 if tool == 1 else 121
            coordinates = {}
            self.ctx.events.emit("tooltip_aligned", task_id=bb.read("task_id"), tool=tool,
                                 iterations=session["iterations"])
        else:
            if session["iterations"] >= self.ctx.config.tool_calibration.max_iterations:
                fail(f"对刀偏移超过最大次数 {session['iterations']}")
            actual = bb.read("actual")
            travel = _session_station_travel(self.ctx, session)
            where = f"对刀 Task_ID={bb.read('task_id')} 工具 {tool}"
            guard_position(tuple(np.asarray(actual) + result.delta_xyz), travel, where)
            delta = _correction_step(result.delta_xyz, self.ctx.config.tool_calibration)
            xyz = tuple(float(a + d) for a, d in zip(actual, delta))
            guard_position(xyz, travel, where)
            _check_tooltip_collision(self.ctx, bb, bb.read("tooltip_points"), delta)
            func = 100 if tool == 1 else 110
            coordinates = {f"calibration{tool}_xyz": xyz}
            session.update(iterations=session["iterations"] + 1, offset=True, last_position=xyz)
            self.ctx.events.emit("tooltip_offset", task_id=bb.read("task_id"), tool=tool,
                                 coordinates=xyz, iteration=session["iterations"])
        bb.write("tooltip_session", session, self.name)
        bb.write("reply_func", func, self.name)
        bb.write("reply_coordinates", coordinates, self.name)
        bb.write("reply_tool", tool, self.name)


class CalibrationFailed(Instant):
    """清除对刀会话、恢复空闲并准备 PLC 应答。"""
    def __init__(self, ctx: FlowContext) -> None:
        """绑定对刀配置和事件记录器。"""
        super().__init__(name="对刀失败并准备 131")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        reason = bb.read("error")
        logger.warning("对刀失败：%s", reason)
        session = bb.read("tooltip_session")
        self.ctx.events.emit("tooltip_failed", task_id=bb.read("task_id"),
                             tool=session["tool"] if session else None,
                             images=session["images"] if session else [],
                             request_func=bb.read("request_func"), reason=reason)
        if session:
            warning = session.get('baseline_warning')
            self.ctx.events.emit('tooltip_state', phase='fail', message=str(reason), tool=session['tool'], plc_tool_id=bb.read('plc_tool_id'),
                                 rounds=session.get('rounds', []),
                                 camera_settings_warning=f'{warning}　{diagnostic(reason)["what"]}' if warning else None)
            save_session_record(self.ctx, session, '失败', str(reason))
            write_tooltip_summary(self.ctx.events, session, "失败", str(reason))
        change_mode(bb, self.ctx, Mode.IDLE, self.name)
        bb.write("tooltip_session", None, self.name)
        bb.write("tooltip_baseline", None, self.name)
        bb.write("reply_diagnostic", bb.read("error_diagnostic", None) or diagnostic(reason, code="TOOLTIP-FAILED", where="换针对刀", hint="检查对刀基准、相机和设备位置。"), self.name)
        error_type = bb.read("error_type", None)
        unexpected = (session and session.get("measurement_exception")) or error_type not in (None, "GuardError")
        bb.write("reply_func", 999 if unexpected else 131, self.name)
        bb.write("reply_coordinates", {}, self.name)
        bb.write("reply_tool", None, self.name)


class ConfirmCalibration(TreeNode):
    """自动下发安全的拆步移动，等待需要操作员确认的请求。"""
    def __init__(self, ctx):
        super().__init__('等待对刀人工确认')
        self.ctx = ctx
        self.process = None

    def on_start(self):
        self.process = None
        self.manual = False
        bb = self._blackboard
        if bb.read('tooltip_session').get('measurement_exception'):
            return Status.FAILURE
        try:
            self.ctx.events.emit('tooltip_observation', task_id=bb.read('task_id'), tool=bb.read('tooltip_session')['tool'],
                                 stage='探测' if bb.read('tooltip_session')['probing'] else '对准',
                                 pixels=bb.read('tooltip_points'), focus=bb.read('tooltip_focus'),
                                 images=bb.read('tooltip_session')['images'][-1], click=False)
            return self.prepare()
        except Exception as exc:
            self._blackboard.write('error', str(exc), self.name)
            self._blackboard.write('error_type', type(exc).__name__, self.name)
            self._blackboard.write('error_diagnostic', diagnostic(exc, where=self.name), self.name)
            return Status.FAILURE

    def publish(self, phase, message, **fields):
        from .tool_offset import reader
        bb = self._blackboard
        session = bb.read('tooltip_session')
        warning = session.get('baseline_warning')
        self.ctx.events.emit('tooltip_state', phase=phase, message=message, tool=session['tool'], plc_tool_id=bb.read('plc_tool_id'),
                             camera_settings_warning=f'{warning}　{message}' if warning else None,
                             command_seq=reader(self.ctx).last_seq, rounds=session['rounds'],
                             jacobian_status=session.get('jacobian_status', '未测' if session['probing'] else '已存'),
                             jacobian_quality=session.get('jacobian_quality'),
                             jacobian_rejection=session.get('jacobian_rejection') if session['probing'] else None,
                             **fields)

    def fit_probe(self):
        bb = self._blackboard; session = bb.read('tooltip_session'); baseline = bb.read('tooltip_baseline')
        samples = session['probe_samples'] + [{'actual': list(bb.read('actual')), 'points': dict(bb.read('tooltip_points'))}]
        try:
            quality_path = Path(__file__).resolve().parents[3] / 'config' / 'tooltip_baseline.yaml'
            quality_config = (yaml.safe_load(quality_path.read_text(encoding='utf-8')) or {}).get('quality', {})
            max_fit_rms = float(quality_config.get('max_fit_rms_px', 2.0))
            if not math.isfinite(max_fit_rms) or max_fit_rms <= 0:
                raise ValueError('拟合残差阈值无效')
            x = np.asarray([s['actual'] for s in samples], dtype=float)
            x -= x.mean(axis=0)
            views = []; rms = {}
            for view in baseline.views:
                y = np.asarray([s['points'][view.name] for s in samples], dtype=float)
                y -= y.mean(axis=0)
                fit = fit_view_jacobian(list(zip(x, y)))
                if fit.rms_px > max_fit_rms or fit.condition_number > self.ctx.config.tool_calibration.max_condition:
                    raise ValueError('拟合残差或位移矩阵条件数超限')
                rms[view.name] = float(fit.rms_px)
                views.append(replace(view, jacobian=fit.jacobian.tolist()))
            quality = _station_jacobian_quality(views)
            if not quality['passed']:
                raise ValueError(quality['reason'])
            if quality['condition_number'] > self.ctx.config.tool_calibration.max_condition:
                raise ValueError('联合雅可比条件数超限')
            quality['rms_px'] = rms
            measured = replace(baseline, views=tuple(views), jacobian_pending=False,
                               jacobian_measured_at=self.ctx.events.clock().isoformat(),
                               jacobian_session=str(session['task_ids'][0]), jacobian_quality=quality)
            from nest_clear.baseline.session import baseline_mapping
            from nest_clear.tooloffset.store import save_mapping
            mapping = baseline_mapping(measured)
            path = Path(self.ctx.config.tool_calibration.directory) / f"tool{session['tool']}_baseline.yaml"
            stored = yaml.safe_load(path.read_text(encoding='utf-8'))
            if 'camera_settings' in stored:
                mapping['camera_settings'] = stored['camera_settings']
            save_mapping(path, mapping, f"tool{session['tool']}_baseline")
            bb.write('tooltip_baseline', measured, self.name)
            session.update(probing=False, probe_samples=samples, jacobian_status='本次测得', jacobian_quality=quality)
            self.ctx.events.emit('tooltip_jacobian', tool=session['tool'], quality=session['jacobian_quality'], samples=samples)
        except (GuardError, ValueError, np.linalg.LinAlgError) as exc:
            fail('雅可比测量质量不合格：检查针尖识别/对焦', str(exc))

    def prepare(self):
        bb = self._blackboard; session = bb.read('tooltip_session'); cfg = self.ctx.config.tool_calibration
        points = bb.read('tooltip_points')
        if any(points[v] is None for v in ('front', 'side')):
            if not session['probing']:
                solve = SolveTips(self.ctx); solve._blackboard = bb; solve.perform()
            fail('相机无法识别针尖：检查针尖识别/对焦')
        _require_tooltip_reference(bb)
        if session['probing']:
            focus = bb.read('tooltip_focus')
            if any(focus[v]['coarse'] or not focus[v]['focused'] for v in ('front', 'side')):
                self.aligned = False; self.too_large = True
                self.publish('limit', '探测识别不可靠，请手动点击或放弃')
                return Status.RUNNING
        if session['probing'] and len(session['probe_samples']) == 4:
            self.fit_probe()
        baseline = bb.read('tooltip_baseline'); actual = np.asarray(bb.read('actual'), dtype=float)
        travel = _session_station_travel(self.ctx, session)
        where = f"对刀工具 {session['tool']}"
        self.take_probe_sample = session['probing']
        auto_move = False
        limit_reason = None
        if session['probing']:
            index = len(session['probe_samples'])
            target = np.array(session['station_origin'])
            if index < 3:
                target[index] += cfg.probe_step_mm
            delta = target - actual
            if delta[2] < 0 and np.any(delta[:2]):
                if np.any(np.abs(delta[:2]) > cfg.tip_tolerance_mm):
                    target[2] = actual[2]
                    self.take_probe_sample = False
                else:
                    target[:2] = actual[:2]
                delta = target - actual
            aligned = False
            if np.any(np.abs(delta) > cfg.max_step_mm + 1e-9):
                fail("雅可比探测移动超过单步上限", "检查探测步长及 PLC 到位误差。")
            message = f'探测中 第{index + 1}/4步：' + (
                '先恢复探测目标 XY' if not self.take_probe_sample else
                f'探测移动 +{cfg.probe_step_mm:g}mm {"XYZ"[index]}' if index < 3 else '返回会话起点')
            stage = '探测'
        else:
            solve = SolveTips(self.ctx); solve._blackboard = bb
            try:
                solve.perform()
            except GuardError as exc:
                self.aligned = False; self.too_large = True
                self.publish('limit', str(exc) + '，请手动点击或放弃')
                return Status.RUNNING
            result = bb.read('tooltip_result')
            aligned = is_aligned(result, cfg.tip_tolerance_mm)
            goal = actual + result.delta_xyz
            if not aligned:
                if np.any(np.abs(goal - baseline.p0) > cfg.max_total_mm + 1e-9):
                    limit_reason = f'对准目标相对 P0 超过 {cfg.max_total_mm:g} mm'
                else:
                    try:
                        guard_position(tuple(goal), travel, where)
                    except GuardError as exc:
                        limit_reason = exc.what
            if aligned:
                delta = np.zeros(3)
            elif limit_reason:
                delta = result.delta_xyz
            else:
                needs_split = np.any(np.abs(result.delta_xyz) > cfg.max_step_mm)
                auto_move = bool(needs_split or (session.get('auto_stepping') and not self.manual))
                delta = _correction_step(result.delta_xyz, cfg)
            target = actual + delta
            message = '已在范围内，请确认' if aligned else '等待确认移动'
            stage = '对准'
            if not aligned and session['iterations'] >= cfg.max_iterations:
                fail(f"对刀偏移超过最大次数 {session['iterations']}")
        too_large = limit_reason is not None
        if not aligned and not too_large:
            guard_position(tuple(target), travel, where)
        _check_tooltip_collision(self.ctx, bb, points, (0.0, 0.0, 0.0) if too_large else delta)
        if too_large:
            message = limit_reason + '，请手动点击或放弃'
        self.aligned, self.too_large, self.target, self.delta, self.stage = aligned, too_large, target, delta, stage
        self.sample = {'actual': actual.tolist(), 'points': {k: list(v) for k, v in points.items()}}
        visual = view_settings()
        deviations = {v.name: ((np.asarray(points[v.name]) - v.target_uv) * visual['main_um_per_px' if v.name == 'front' else 'aux_um_per_px'] / 1000).tolist() for v in baseline.views}
        session['pending'] = {'stage': stage, 'pixels': self.sample['points'], 'deviation_mm': deviations,
                              'delta': delta.tolist(), 'target': target.tolist(), 'cumulative': (target-baseline.p0).tolist(),
                              'click': self.manual, 'automatic': auto_move, 'images': session['images'][-1]}
        auto_confirmed = aligned and not session.get('tip_clicks')
        if auto_move or auto_confirmed:
            from .tool_offset import reader
            if reader(self.ctx).poll({'tooltip_abort'}, defer_unallowed=True):
                fail('用户放弃')
            return self.complete_step(auto_confirmed=auto_confirmed)
        save_session_record(self.ctx, session, '进行中')
        phase = 'limit' if too_large else 'in_range' if aligned else 'probe' if session['probing'] else 'confirm_move'
        self.publish(phase, message, pixels=self.sample['points'], deviation_mm=deviations,
                     delta=delta.tolist(), target=target.tolist(), cumulative=(target - baseline.p0).tolist(), click=self.manual)
        return Status.RUNNING

    def complete_step(self, *, auto_confirmed=False):
        bb = self._blackboard
        session = bb.read('tooltip_session')
        _check_tooltip_collision(self.ctx, bb, bb.read('tooltip_points'), self.delta)
        row = dict(session.pop('pending'), iteration=len(session['rounds']) + 1,
                   confirmed_at=self.ctx.events.clock().isoformat())
        coords = {}
        if self.aligned:
            row.update(target=None, auto_confirmed=auto_confirmed)
            session.update(ended=True, aligned_position=tuple(bb.read('actual')), auto_confirmed=auto_confirmed)
            func = 111 if session['tool'] == 1 else 121
        else:
            if self.take_probe_sample:
                session['probe_samples'].append(self.sample)
            elif not session['probing']:
                # 限幅步、XY/Z 分步及精对齐每下发一次都占用同一个计数。
                session['iterations'] += 1
            if row['automatic']:
                session['auto_stepping'] = True
            func = 100 if session['tool'] == 1 else 110
            target = tuple(float(v) for v in self.target)
            session.update(offset=True, last_position=target)
            coords = {f"calibration{session['tool']}_xyz": target}
        session['rounds'].append(row)
        save_session_record(self.ctx, session, '进行中')
        self.ctx.events.emit('tooltip_confirmed', task_id=bb.read('task_id'), tool=session['tool'], **row)
        if self.aligned:
            self.ctx.events.emit('tooltip_aligned', task_id=bb.read('task_id'), tool=session['tool'],
                                 iterations=session['iterations'], auto_confirmed=auto_confirmed)
            self.publish('wait130', '已到位，自动完成，等待 PLC 130' if auto_confirmed else '等待 PLC 130',
                         auto_confirmed=auto_confirmed)
        else:
            self.ctx.events.emit('tooltip_offset', task_id=bb.read('task_id'), tool=session['tool'],
                                 coordinates=target, iteration=session['iterations'], automatic=row['automatic'])
            if row['automatic']:
                self.publish('wait_plc', '自动拆步已下发，等待 PLC 到位',
                             **{key: row[key] for key in ('pixels', 'deviation_mm', 'delta', 'target', 'cumulative', 'click')})
            else:
                self.publish('wait_plc', '等待 PLC 到位')
        bb.write('reply_func', func, self.name)
        bb.write('reply_coordinates', coords, self.name)
        bb.write('reply_tool', session['tool'], self.name)
        return Status.SUCCESS

    def on_running(self):
        bb = self._blackboard; session = bb.read('tooltip_session')
        try:
            if self.process is not None:
                if not self.connection.poll():
                    if self.process.is_alive(): return Status.RUNNING
                    fail('人工点击窗口失败')
                result = self.connection.recv(); self.process.join(timeout=.1); self.connection.close(); self.process = None
                if not isinstance(result, dict) or len(result) != 2 or any(r.point_uv is None for r in result.values()):
                    self.publish('click_failed', '人工点击取消，请重试或放弃')
                    return Status.RUNNING
                points = bb.read('tooltip_points'); focus = bb.read('tooltip_focus')
                for view, r in result.items():
                    correction = float(np.linalg.norm(np.asarray(r.point_uv) - points[view])) if points[view] is not None else None
                    scale = view_settings()['main_um_per_px' if view == 'front' else 'aux_um_per_px'] / 1000
                    info = dict(camera=view, tool=session['tool'], auto_point=points[view], manual_point=r.point_uv,
                                correction_px=correction, correction_mm=correction * scale if correction is not None else None,
                                source=r.source, elapsed_s=r.elapsed_s)
                    self.ctx.events.emit('tip_click', task_id=bb.read('task_id'), **info)
                    session.setdefault('tip_clicks', []).append(info)
                    points[view] = r.point_uv; focus[view].update(coarse=False, focused=True, width_px=None)
                bb.write('tooltip_points', points, self.name); bb.write('tooltip_focus', focus, self.name)
                publish_tip_display(self.ctx, points, focus)
                archive = getattr(self.ctx.events, 'archive', None)
                if archive:
                    visual = view_settings(); paths = session['images'][-1]
                    for view in bb.read('tooltip_baseline').views:
                        paths['overlay'][view.name] = archive.calibration(bb.read('tooltip_images')[view.name], session['tool'], bb.read('task_id'), paths['iteration'], view.name,
                                            points[view.name], view.target_uv, paths['raw'].get(view.name), focus=focus,
                                            um_per_px=visual['main_um_per_px' if view.name == 'front' else 'aux_um_per_px'], radius_mm=visual['main_tol_mm'], manual=True,
                                            threshold=self.ctx.config.tool_calibration.detection[view.name]['threshold'],
                                            ref_point=(bb.read('tooltip_ref_points') or {}).get(view.name))
                self.manual = True
                return self.prepare()
            from .tool_offset import reader
            allowed = {'tooltip_abort'}
            if self.too_large:
                allowed.add('tooltip_click')
            else:
                allowed.add('tooltip_confirm_result' if self.aligned else 'tooltip_confirm_move')
            command = reader(self.ctx).poll(allowed)
            if not command: return Status.RUNNING
            name, _ = command
            if name == 'tooltip_abort': fail('用户放弃')
            if name == 'tooltip_click':
                focus = bb.read('tooltip_focus')
                invalid = [f for f in focus.values() if f.get('method') == 'trident' and (f.get('coarse') or not f.get('focused'))]
                if invalid:
                    self.publish('limit', '识别不可靠：' + '；'.join(f.get('diagnostic') or '识别不准' for f in invalid))
                    return Status.RUNNING
                parent, child = mp.get_context('spawn').Pipe(False); self.connection = parent
                self.process = mp.get_context('spawn').Process(target=_click_process, args=(child, bb.read('tooltip_images'), bb.read('tooltip_points'), session['tool']))
                self.process.start(); child.close(); self.publish('clicking', '请依次点选两台相机的针尖'); return Status.RUNNING
            return self.complete_step()
        except Exception as exc:
            bb.write('error', str(exc), self.name)
            bb.write('error_type', type(exc).__name__, self.name)
            bb.write('error_diagnostic', diagnostic(exc, where=self.name), self.name)
            return Status.FAILURE

    def on_halted(self):
        if self.process is not None:
            if self.process.is_alive(): self.process.terminate()
            self.process.join(timeout=.1); self.connection.close(); self.process = None


def calibration_branch(ctx: FlowContext, start: bool) -> TreeNode:
    """组合启动或继续的对刀步骤，失败统一走 131。"""
    steps = []
    if start:
        steps.append(StartCalibration(ctx))
    else:
        steps.append(RecordTask(ctx))
    steps.extend([
        SettlePosition(
            ctx.board,
            ctx.config,
            ctx.events,
            name="读取对刀实时坐标",
            event_name="tooltip_arrival",
            where="换针对刀到位监督",
            target_fn=None if start else lambda bb: (bb.read("tooltip_session", None) or {}).get("last_position"),
            tol_fn=lambda bb: ctx.config.tool_calibration.position_tolerance_mm,
            on_settled=_record_tooltip_arrival,
        ),
        CheckPosition(ctx, start),
        Sequence([CaptureTipFrames(ctx), ArchiveTips(ctx), DetectTips(ctx)],
                 name="采集并检查对刀五帧").retry(3),
        ConfirmCalibration(ctx),
    ])
    return Fallback([Sequence(steps, name="对刀迭代"), CalibrationFailed(ctx)], name="对刀业务或 131")



def change_tool_branch(ctx: FlowContext) -> TreeNode:
    """同一功能码在空闲时开始，进入对应工具会话后继续。"""
    return Fallback([
        Sequence([Predicate("空闲时开始对刀", lambda bb: bb.read("mode") == Mode.IDLE),
                  calibration_branch(ctx, True)], name="开始对刀"),
        calibration_branch(ctx, False),
    ], name="启动或继续对刀")
