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

from nest_clear.display.calibration import calibration_publisher, publish_pair, publish_result
from nest_clear.comm.position import DEFAULT_FINAL_CHECK_TOL_MM, check_final_position, format_settle_diagnostic
from nest_clear.guard import GuardError, diagnostic, format_pose
from nest_clear.record.summary import write_tooltip_summary
from nest_clear.tooltip import (
    LARGE_CAMERA_DRIFT_WARNING,
    MISSING_REF_CONE_WARNING,
    apply_camera_drift,
    check_quality,
    compute_compensation,
    fit_view_jacobian,
    is_aligned,
    solve_correction,
)
from nest_clear.tooltip.factory import baseline_detector_warning
from nest_clear.tooltip.jacobian_quality import check_station_jacobians
from nest_clear.baseline.tip_display import TipDisplay, TipDisplayConfig, display_frames
from nest_clear.baseline.runout import FRAME_COUNT, FRAME_QUALITY_PASSED, measure_station_tip_frames
from nest_clear.tooltip.store import save_tools
from nest_clear import calibration_chain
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
    record = {key: value for key, value in session.items() if key != 'push_result_views'}
    path.write_text(json.dumps({**record, 'result': result, 'reason': reason}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def view_settings():
    from nest_clear.baseline.session import settings
    return settings(Path(__file__).resolve().parents[3] / 'config' / 'tooltip_baseline.yaml')


def _view_scales_mm_per_px(visual=None):
    visual = visual or view_settings()
    return {
        'front': visual['main_um_per_px'] / 1000.0,
        'side': visual['aux_um_per_px'] / 1000.0,
    }


def _bb_read(bb, key, default=None):
    try:
        return bb.read(key, default)
    except TypeError:
        value = bb.read(key)
        return default if value is None else value


def _station_jacobian_quality(views):
    from nest_clear.baseline.session import station_scales_um_per_px

    return check_station_jacobians(
        {view.name: view.jacobian for view in views},
        {name: scale / 1000 for name, scale in station_scales_um_per_px(view_settings()).items()},
    )


def fail(reason: str, hint: str = "检查对刀基准、相机和设备位置。") -> None:
    """将对刀业务错误交给子树的 131 出口。"""
    raise GuardError("TOOLTIP-FAILED", reason, "对刀", hint)


def _guard_tooltip_position(position, cfg, where, *, check_z=True):
    if len(position) != 3 or not all(math.isfinite(v) for v in position):
        raise GuardError("POSITION-TRAVEL", f"对刀坐标 {format_pose(position)} 无效或不是有限数",
                         where, "检查 PLC 实时坐标及对刀求解结果。")
    z_min, z_max = cfg.change_z_min_mm, cfg.station_z_max_mm
    if check_z and not z_min <= position[2] <= z_max:
        raise GuardError("POSITION-TRAVEL",
                         f"针尖安装位置导致 Z 超出换针对刀范围 {z_min:g}~{z_max:g}，请重新安装针尖",
                         where, f"请求位置 Z={position[2]:.3f} mm。")


def _check_move_budget(session, cfg):
    if session.get("moves", 0) >= cfg.max_moves:
        fail(f"换针对刀移动达到硬上限 max_moves={cfg.max_moves}，仍需移动")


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


def _push_tooltip_result(ctx, bb, session, *, passed, label):
    publisher = calibration_publisher(ctx)
    if publisher is None:
        return
    tool = session.get('tool')
    title = f'工具{tool} 换针对刀 {label}' if tool else f'换针对刀 {label}'
    batch = f"tooltip-{session.get('start_time') or bb.read('task_id')}-result"
    views = session.get('push_result_views', {})
    if views.keys() >= {'front', 'side'}:
        publish_pair(publisher, views, title, batch, final=True)
    else:
        publish_result(ctx, title, batch, passed=passed)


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
        final = tuple(float(v) for v in actual)
        _guard_tooltip_position(final, cfg, "换针对刀130核对")
        ok, diffs = check_final_position(final, expected, tol)
        session['final_position_check'] = dict(expected=expected, actual=final, diffs=diffs, ok=ok, tolerance_mm=tol)
        if not ok:
            _note_tooltip_quality(self.ctx, bb, [f'130 实时位置偏差 {max(diffs):.3f} mm 超过 {tol:g} mm'])
        self.ctx.events.emit("tooltip_consistency", task_id=bb.read("task_id"), tool=session["tool"],
                             expected=expected, actual=actual, realtime=actual,
                             tolerance_mm=tol, diffs=list(diffs), settle=settle, ok=ok)
        _check_tooltip_collision(self.ctx, bb, bb.read("tooltip_points"),
                                 tuple(a - b for a, b in zip(final, expected)), observation_xyz=expected)
        # 同一基准像素对应同一工具尖空间点，新针所需的模组位移 Δ = P_final − P0。
        # 相机相对机架漂移时，target_live = target_uv + (cone_live − ref_cone_uv) 只改变“对准像素”，
        # 使针尖仍对准同一机架物理空间点；到位后的 P_final 仍为采图确认对准时的 PLC 实时坐标，补偿公式不变。
        # 130 时坐标可能已漂移，补偿使用采图确认对准时的位置。
        # 挑取坐标使用目标 + 工具补偿，故持久化的绝对补偿 = 基准补偿 + Δ。
        result = compute_compensation(baseline, expected)
        new = tuple(float(x) for x in result.offset_xyz)
        delta = [float(x) for x in result.delta_xyz]
        tool = session["tool"]
        state = calibration_chain.inspect(self.ctx.config, getattr(self.ctx, 'calibration_path', None))[tool]
        state.require('change', '换针对刀保存补偿')
        if (baseline.tool_offset_lineage_id != state.offset_lineage or
                baseline.baseline_chain_id != state.baseline.baseline_chain_id or
                baseline.p0 != state.baseline.p0 or baseline.offset_xyz != state.baseline.offset_xyz):
            raise GuardError("CALIBRATION-CHAIN", f"工具{tool}对刀基准在会话期间已变更，请重新开始换针对刀",
                             "换针对刀保存补偿", "重新执行换针对刀。")
        old = self.ctx.config.tools[tool - 1]
        try:
            save_tools(Path(cfg.directory) / "tools.yaml", tool, new, source="calibration",
                       task_id=bb.read("task_id"), details={"P0": list(baseline.p0), "P_final": list(expected),
                       "delta": delta, "old_compensation": list(old), "new_compensation": list(new)})
        except Exception:
            logger.exception("对刀补偿保存失败，工具 %s", tool)
            raise
        offsets = list(self.ctx.config.tools)
        offsets[tool - 1] = new
        object.__setattr__(self.ctx.config, "tools", tuple(offsets))
        calibration_chain.refresh(self.ctx.events, self.ctx.config, getattr(self.ctx, 'calibration_path', None))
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
                             quality_warning='；'.join(session.get('round_warnings', [])),
                             camera_drift=session.get('camera_drift'),
                             old_compensation=list(old), new_compensation=list(new), compensation_difference=[n-o for n, o in zip(new, old)], rounds=session.get('rounds', []))
        _push_tooltip_result(self.ctx, bb, session, passed=True, label=message)
        save_session_record(self.ctx, session, '成功')
        write_tooltip_summary(self.ctx.events, session, "成功")
        change_mode(bb, self.ctx, Mode.IDLE, self.name)
        bb.write("tooltip_session", None, self.name)
        bb.write("tooltip_baseline", None, self.name)
        bb.write("reply_func", 130, self.name)
        bb.write("reply_coordinates", {}, self.name)
        bb.write("reply_tool", None, self.name)


def _note_tooltip_quality(ctx, bb, reasons):
    if reasons:
        session = bb.read('tooltip_session')
        session.setdefault('round_warnings', []).extend(reasons)
        row = {'task_id': bb.read('task_id'), 'reasons': list(reasons)}
        session.setdefault('quality_notes', []).append(row)
        ctx.events.emit('tooltip_advisory', quality_warning='；'.join(session['round_warnings']), **row)


def _record_tooltip_arrival(bb: object, res: object) -> None:
    session = bb.read("tooltip_session", None)
    if session is not None:
        session.setdefault("arrivals", []).append({
            "task_id": bb.read("task_id"),
            "request_func": bb.read("request_func"),
            "actual": list(res.xyz),
            **res.to_record(),
        })


class SettleTooltipPosition(SettlePosition):
    """Keep sampling on jitter timeout so the next image has a stable PLC pose."""

    def _on_unstable(self, res):
        bb = self._blackboard
        if not bb.read("tooltip_session", None):
            return super()._on_unstable(res)
        _note_tooltip_quality(self, bb, [f'实时坐标尚未稳定，继续采样（{format_settle_diagnostic(res.to_record())}）'])
        return self.on_start()


def finish_branch(ctx: FlowContext) -> TreeNode:
    """130 完成校验及保存。"""
    steps = [
        RecordTask(ctx),
        CheckSession(),
        SettleTooltipPosition(
            ctx.board,
            ctx.config,
            ctx.events,
            name="读取实时坐标",
            event_name="tooltip_arrival",
            where="换针对刀130核对",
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
        session = {"tool": tool, "iterations": 0, "moves": 0, "offset": False, "last_position": None,
                   "aligned_position": None,
                   "ended": False, "start_time": self.ctx.events.clock().isoformat(),
                   "task_ids": [bb.read("task_id")], "images": [], "delta": None,
                   "old_compensation": list(self.ctx.config.tools[tool - 1]), "new_compensation": None,
                   "station_origin": None}
        bb.write("tooltip_session", session, self.name)
        if not self.ctx.config.tool_calibration.enabled:
            fail("对刀功能未启用（tool_calibration.enabled=false）")
        state = calibration_chain.inspect(self.ctx.config, getattr(self.ctx, 'calibration_path', None))[tool]
        state.require('change', '换针对刀')
        baseline = state.baseline
        path = Path(self.ctx.config.tool_calibration.directory) / f"tool{tool}_baseline.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        from nest_clear.devices.tooltip_camera_store import baseline_differences
        differences = baseline_differences(self.ctx.config, data.get('camera_settings')) if isinstance(data, dict) else []
        warnings = []
        if differences:
            warnings.append('对刀相机设置已变更（' + '、'.join(differences) + '），基准需重建')
        version_warning = baseline_detector_warning(baseline.detector, self.ctx.config.tool_calibration.detection)
        if version_warning:
            warnings.append(version_warning)
        session['drift_compensation_enabled'] = baseline.ref_cone_uv is not None
        if baseline.ref_cone_uv is None:
            warnings.append(MISSING_REF_CONE_WARNING)
            session['camera_drift'] = {'enabled': False, 'reason': MISSING_REF_CONE_WARNING}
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
        bb.write("tooltip_target_live", None, self.name)
        bb.write("tooltip_camera_drift", session.get('camera_drift'), self.name)
        bb.write("tooltip_session", session, self.name)
        self.ctx.events.emit("tooltip_target", target_uv={view.name: view.target_uv for view in baseline.views},
                             camera_drift=session.get('camera_drift'))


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
            session["round_warnings"] = []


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
        if self.start:
            session["station_origin"] = session["last_position"] = tuple(float(v) for v in actual)
        _guard_tooltip_position(actual, self.ctx.config.tool_calibration,
                                f"对刀实时位置 Task_ID={bb.read('task_id')} 工具 {session['tool']}",
                                check_z=False)
        ok, diffs = (True, None) if self.start else check_final_position(actual, expected, tol)
        row = dict(task_id=bb.read("task_id"), actual=actual, expected=expected,
                   tolerance_mm=tol, ok=ok, diffs=diffs)
        session.setdefault('position_checks', []).append(row)
        self.ctx.events.emit("tooltip_position_check", tool=session["tool"], **row)
        if not ok:
            _note_tooltip_quality(self.ctx, bb, [f'PLC 到位偏差 {max(diffs):.3f} mm 超过 {tol:g} mm'])
        if self.start:
            target = Mode.CALIBRATING_1 if session["tool"] == 1 else Mode.CALIBRATING_2
            change_mode(bb, self.ctx, target, self.name)


def record_tip_attempt(ctx, bb, measurement, reason=None, ref_measurement=None):
    session = bb.read('tooltip_session')
    task = bb.read('task_id')
    attempts = session.setdefault('measurements', [])
    attempt = 1 + sum(row['task_id'] == task for row in attempts)
    row = {'task_id': task, 'attempt': attempt, 'measurement': measurement, 'ref_measurement': ref_measurement, 'reason': reason}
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
    ref_points = bb.read("tooltip_ref_points", None)
    if not ref_points or any(ref_points.get(view) is None for view in ("front", "side")):
        fail("对刀标定尖不可识别：缺少双路标定尖坐标")
    return ref_points


def _evaluate_tooltip_collision(ctx, bb, points, move_xyz=(0.0, 0.0, 0.0), *, observation_xyz=None):
    """计算换针对刀当前与移动后的保守竖直间隙，并在识别异常时直接报错。"""
    ref_points = _require_tooltip_reference(bb)
    baseline = bb.read("tooltip_baseline", None)
    jacobians = {view.name: view.jacobian for view in baseline.views} if baseline is not None else {}
    align_cfg = ctx.config.tool_offset.get("align", {})
    min_gap = float(align_cfg.get("min_gap_mm", 1.0))
    align_clearance = float(align_cfg.get("align_clearance_mm", 2.0))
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

    pure_up = abs(float(move_xyz[0])) <= 1e-9 and abs(float(move_xyz[1])) <= 1e-9 and float(move_xyz[2]) > 0.0
    if pure_up:
        gap = pred_eval.conservative_gap_mm
        worst_eval = pred_eval
    else:
        # PLC 的 Z− 是下行。即使相机模型的 Z 符号相反，仍按至少相同的间隙缩减量约束下行。
        down_gap = cur_eval.conservative_gap_mm + min(0.0, float(move_xyz[2]))
        gap = min(down_gap, pred_eval.conservative_gap_mm)
        worst_eval = cur_eval if down_gap <= pred_eval.conservative_gap_mm else pred_eval
    if isinstance(live_session, dict):
        live_session["last_clearance"] = {**worst_eval.to_dict(), "conservative_gap_mm": gap}
    return gap, min_gap, align_clearance, worst_eval, cur_eval, jacobians, params


def _check_tooltip_collision(ctx, bb, points, move_xyz=(0.0, 0.0, 0.0), *, observation_xyz=None):
    """换针对刀前复核标定尖，检查当前与移动后的保守竖直间隙并仅拦明显识别错误。"""
    gap, min_gap, _, worst_eval, _, _, _ = _evaluate_tooltip_collision(
        ctx, bb, points, move_xyz, observation_xyz=observation_xyz,
    )
    if gap < min_gap:
        fail(
            f"标准尖间隙不足（保守竖直间隙 {gap:.3f} mm < {min_gap:g} mm，余量 {worst_eval.uncertainty_margin_mm:.3f} mm）",
            "请抬高工具 Z 坐标或调整工具高度后重试。",
        )


def _plan_tooltip_clearance_lift(ctx, bb, session, actual, points, delta, cfg, where):
    """当保守间隙低于安全下限时，按 T170 原则先保持 XY 只抬 Z 至 align_clearance_mm；抬不上去或连抬 2 次仍不足才失败。"""
    gap, min_gap, align_clearance, worst_eval, cur_eval, jacobians, params = _evaluate_tooltip_collision(
        ctx, bb, points, delta,
    )
    current_gap = cur_eval.conservative_gap_mm
    current_safe = current_gap >= min_gap
    if current_safe and gap >= min_gap:
        return None
    lifts = int(session.get("clearance_lifts", 0))
    hint = "请抬高工具 Z 坐标或调整工具高度后重试。"
    has_xy = bool(np.any(np.abs(delta[:2]) > 1e-9))
    if current_safe and not has_xy:
        suffix = f"（已抬升 Z {lifts} 次）" if lifts else ""
        fail(
            f"标准尖间隙不足（保守竖直间隙 {gap:.3f} mm < {min_gap:g} mm，余量 {worst_eval.uncertainty_margin_mm:.3f} mm）{suffix}",
            hint,
        )
    failure = f"标准尖间隙不足：已尝试抬高 Z 仍不足（已抬升 Z {lifts} 次"
    if lifts >= 2:
        fail(
            f"{failure}，最新保守竖直间隙 {min(current_gap, gap):.3f} mm < {min_gap:g} mm）",
            hint,
        )
    try:
        _check_move_budget(session, cfg)
    except GuardError as exc:
        fail(f"{failure}，{exc.what}）", hint)

    from nest_clear.baseline.focus_rules import FOCUS_DEFAULTS
    from nest_clear.tooloffset.alignment import evaluate_collision_gap

    visual = view_settings()
    edge_margin_px = float(visual.get("edge_margin_px", FOCUS_DEFAULTS["edge_margin_px"]))
    mm_per_px = _view_scales_mm_per_px(visual)
    ceilings = []
    for view in ("front", "side"):
        uv = points.get(view)
        if uv is None:
            continue
        jac = jacobians.get(view)
        slope = float(jac[1][2]) if jac is not None and jac[1][2] else (-1.0 / mm_per_px[view])
        margin = float(uv[1]) - edge_margin_px
        ceilings.append(float(actual[2]) + max(0.0, margin) / -slope if slope < 0 else (float(actual[2]) if margin < 0 else math.inf))
    z_ceiling = min(ceilings) if ceilings else math.inf

    ref_points = _require_tooltip_reference(bb)
    lift_target = np.array([float(actual[0]), float(actual[1]), float(actual[2])], dtype=float)
    pred_gap = current_gap
    lift_gap = max(align_clearance, min_gap)
    if current_safe and current_gap >= lift_gap:
        lift_gap = current_gap + (min_gap - gap)
    for _ in range(3):
        if pred_gap >= lift_gap:
            break
        lift_mm = (lift_gap - pred_gap) + 0.2
        lift_target[2] += lift_mm
        try:
            _guard_tooltip_position(lift_target, cfg, f"{where}（间隙不足抬升 Z）")
        except GuardError as exc:
            fail(f"{failure}，{exc.what}）", hint)
        if lift_target[2] > z_ceiling:
            fail(
                f"{failure}，抬升目标 Z={lift_target[2]:.3f} mm 超出两路相机上边缘允许范围 {z_ceiling:.3f} mm）",
                hint,
            )
        lift_delta = tuple(float(t - a) for t, a in zip(lift_target, actual))
        try:
            pred_eval, _ = evaluate_collision_gap(points, ref_points, jacobians, lift_delta, **params)
        except (ValueError, np.linalg.LinAlgError) as exc:
            fail(f"{failure}，{exc}）", hint)
        pred_gap = pred_eval.conservative_gap_mm
    if pred_gap < lift_gap:
        fail(
            f"{failure}，纯抬 Z 后预测保守间隙仅 {pred_gap:.3f} mm < {lift_gap:g} mm）",
            hint,
        )
    return lift_target, pred_gap, gap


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


def _tooltip_push(ctx, session, paths, result, *, revision=0):
    publisher = calibration_publisher(ctx)
    if publisher is None:
        return {}
    start_task = session['task_ids'][0]
    run = getattr(ctx.events, 'run_id', None) or session['start_time']
    iteration = paths['iteration']
    batch = f"tooltip-{run}-{start_task}-{iteration}"
    if revision:
        batch += f'-manual-{revision}'
    return dict(publisher=publisher, push_batch=batch,
                push_title=f"工具{session['tool']} 换针对刀 第{iteration}轮 {result}",
                push_images=session.setdefault("push_result_views", {}))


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
                images.frames, cfg.detection, cfg.frame_std_max_px, capture_times=images.capture_times,
                use_all_detected=True)
            from nest_clear.tooloffset.ref_tip_side import measure_ref_tip_frames, station_ref_config
            _, ref_measurement = measure_ref_tip_frames(
                images.frames,
                station_ref_config(self.ctx.config),
                std_max=cfg.frame_std_max_px, use_all_detected=True,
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
        ref_points = {v: tuple(report['median_uv']) for v, report in ref_views.items()
                      if report.get('median_uv') is not None}
        bb.write("tooltip_ref_points", ref_points, self.name)
        baseline = bb.read("tooltip_baseline")
        visual = view_settings()
        effective_baseline, camera_drift = apply_camera_drift(
            baseline, ref_points, _view_scales_mm_per_px(visual),
        )
        target_live = {view.name: view.target_uv for view in effective_baseline.views}
        bb.write("tooltip_target_live", target_live, self.name)
        bb.write("tooltip_camera_drift", camera_drift, self.name)
        session = bb.read("tooltip_session")
        if camera_drift is not None:
            session["camera_drift"] = camera_drift
        self.ctx.events.emit(
            "tooltip_target",
            target_uv={name: list(uv) for name, uv in target_live.items()},
            camera_drift=camera_drift,
        )
        warnings = [report['reason'] for report in (measurement, ref_measurement) if report.get('reason')]
        if camera_drift and camera_drift.get("large_drift"):
            warnings.append(LARGE_CAMERA_DRIFT_WARNING)
        record_tip_attempt(self.ctx, bb, measurement, '；'.join(warnings) or None, ref_measurement)
        _note_tooltip_quality(self.ctx, bb, warnings)
        points, focus = {}, {}
        for view, report in measurement['views'].items():
            points[view] = tuple(report['median_uv']) if report['median_uv'] is not None else None
            focus[view] = {'focused': report['accepted'], 'coarse': not report['accepted'],
                           'edge_width_px': report['median_edge_width_px'],
                           'width_px': report['median_width_px'],
                           'max_edge_width_px': report['max_edge_width_px'],
                           'diagnostic': '；'.join(report['reasons']) or FRAME_QUALITY_PASSED,
                           **report['detector']}
        bb.write("tooltip_focus", focus, self.name)
        holds = publish_tip_display(self.ctx, points, focus, measurement)
        paths = session["images"][-1]
        archive = getattr(self.ctx.events, "archive", None)
        targets = target_live
        recognized = all(points.get(view) is not None and view in ref_points for view in ('front', 'side'))
        phase = '测姿' if session.get('probing') else '检测'
        if not recognized:
            result = '失败'
        else:
            result = '通过' if all(item['focused'] for item in focus.values()) else '待复核'
        push = _tooltip_push(self.ctx, session, paths, f'{phase}{result}')
        for view in ("front", "side"):
            paths["overlay"][view] = archive.calibration(
                images[view], session["tool"], bb.read("task_id"), paths["iteration"], view,
                points[view], targets[view], paths["raw"].get(view), focus=focus,
                um_per_px=visual['main_um_per_px' if view == 'front' else 'aux_um_per_px'],
                radius_mm=visual['main_tol_mm'], threshold=cfg.detection[view]['threshold'],
                hold=holds.get(view), ref_point=(ref_points or {}).get(view), **push) if archive else None
        bb.write("tooltip_points", points, self.name)
        missing = []
        for view, label in (('front', '正面'), ('side', '侧面')):
            if points[view] is None:
                missing.append(f'{label}相机无法识别针尖')
            if view not in ref_points:
                missing.append(f'{label}相机无法识别标定尖')
        if missing:
            fail('；'.join(missing), "检查背光与曝光，以及针尖是否在画面内。")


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
            if not f["focused"]:
                reasons.append(f"{camera}相机不清晰")
            if f["coarse"]: reasons.append(f"{camera}相机 coarse 粗定位：{f.get('diagnostic') or '识别不准'}")
            if view.width_px is not None and f["width_px"] is not None and abs(f["width_px"] / view.width_px - 1) > .3:
                reasons.append(f"{camera}相机针尖宽度超差")
        if any(points[v] is None for v in points):
            self.ctx.events.emit("tooltip_reliability", task_id=bb.read("task_id"), reliable=False, reasons=reasons)
            fail("；".join(reasons), "检查背光与曝光，以及针尖是否在画面内。")
        # J Δxyz = target_live − measured_uv；target_live 含标定尖漂移平移，解是从本轮实际位置出发的位移。
        target_live = _bb_read(bb, "tooltip_target_live", None)
        camera_drift = _bb_read(bb, "tooltip_camera_drift", None)
        if target_live is None:
            effective_baseline, camera_drift = apply_camera_drift(
                baseline, _bb_read(bb, "tooltip_ref_points", None), _view_scales_mm_per_px(),
            )
            target_live = {view.name: view.target_uv for view in effective_baseline.views}
            bb.write("tooltip_target_live", target_live, self.name)
            bb.write("tooltip_camera_drift", camera_drift, self.name)
        else:
            effective_baseline = replace(
                baseline,
                views=tuple(replace(view, target_uv=target_live[view.name]) for view in baseline.views),
            )
        result = solve_correction(points, effective_baseline, primary_view="front")
        estimates = result.axis_estimates["z"]
        if "front" not in estimates:
            fail("正面相机基准无法观测 Z 轴")
        delta = result.delta_xyz.copy()
        delta[2] = estimates["front"]
        residuals = {}
        mm = {}
        for view in effective_baseline.views:
            j = np.asarray(view.jacobian)
            residuals[view.name] = j @ delta - (np.asarray(view.target_uv) - points[view.name])
            mm[view.name] = np.linalg.pinv(j) @ residuals[view.name]
        result = replace(result, delta_xyz=delta, residuals_uv=residuals, residuals_mm=mm)
        session = bb.read("tooltip_session")
        residual_limit = cfg.max_residual_mm
        disagreement_limit = cfg.z_disagreement_mm
        quality = check_quality(result, residual_limit, cfg.max_condition)
        disagreement = result.axis_disagreement.get("z", 0.0)
        target_live_json = {name: list(uv) for name, uv in target_live.items()}
        session['solve_diagnostics'] = dict(
            residuals_mm=quality.residuals_mm, condition_number=result.condition_number,
            z_estimates_mm=estimates, z_disagreement_mm=disagreement,
            target_live=target_live_json, camera_drift=camera_drift)
        self.ctx.events.emit("tooltip_detect", task_id=bb.read("task_id"), tool=session["tool"],
                             images=session["images"][-1],
                             pixels=points, focus=bb.read("tooltip_focus"), delta=delta.tolist(),
                             residuals_uv={k: v.tolist() for k, v in residuals.items()},
                             residuals_mm=quality.residuals_mm, condition_number=result.condition_number,
                             z_estimates_mm=estimates, z_disagreement_mm=disagreement,
                             target_live=target_live_json, camera_drift=camera_drift)
        if not quality.ok or disagreement > disagreement_limit:
            logger.warning("对刀质量告警：残差=%s，条件数=%s，Z 分歧=%s",
                           quality.residuals_mm, quality.condition_number, disagreement)
            self.ctx.events.emit("tooltip_quality_warning", task_id=bb.read("task_id"),
                                 residuals_mm=quality.residuals_mm, condition_number=quality.condition_number,
                                 z_disagreement_mm=disagreement, quality_ok=quality.ok)
        for name, value in quality.residuals_mm.items():
            if value > residual_limit:
                camera = {"front": "正面", "side": "侧面"}.get(name, name)
                reasons.append(f"{camera}相机投影残差 {value:.3f} mm 超过阈值 {residual_limit:.3f} mm")
        if result.condition_number > cfg.max_condition:
            reasons.append(f"条件数 {result.condition_number:.3f} 超过阈值 {cfg.max_condition:.3f}")
        if disagreement > disagreement_limit:
            reasons.append(f"两视图 Z 分歧 {disagreement:.3f} mm 超过阈值 {disagreement_limit:.3f} mm")
        self.ctx.events.emit("tooltip_reliability", task_id=bb.read("task_id"), reliable=not reasons, reasons=reasons)
        _note_tooltip_quality(self.ctx, bb, reasons)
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
        if aligned:
            _check_tooltip_collision(self.ctx, bb, bb.read("tooltip_points"), (0.0, 0.0, 0.0))
            session.update(ended=True, aligned_position=tuple(bb.read("actual")))
            func = 111 if tool == 1 else 121
            coordinates = {}
            self.ctx.events.emit("tooltip_aligned", task_id=bb.read("task_id"), tool=tool,
                                 iterations=session["iterations"])
        else:
            cfg = self.ctx.config.tool_calibration
            fine_alignment = bool(np.all(np.abs(result.delta_xyz) <= cfg.max_step_mm))
            _check_move_budget(session, cfg)
            actual = bb.read("actual")
            where = f"对刀 Task_ID={bb.read('task_id')} 工具 {tool}"
            _guard_tooltip_position(np.asarray(actual) + result.delta_xyz, cfg, where)
            delta = _correction_step(result.delta_xyz, cfg)
            xyz = tuple(float(a + d) for a, d in zip(actual, delta))
            _guard_tooltip_position(xyz, cfg, where)
            _check_tooltip_collision(self.ctx, bb, bb.read("tooltip_points"), delta)
            func = 100 if tool == 1 else 110
            coordinates = {f"calibration{tool}_xyz": xyz}
            session.update(iterations=session["iterations"] + int(fine_alignment),
                           moves=session.get("moves", 0) + 1, offset=True, last_position=xyz)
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
        _push_tooltip_result(self.ctx, bb, session or {}, passed=False, label=f"失败：{reason}")
        self.ctx.events.emit("tooltip_failed", task_id=bb.read("task_id"),
                             tool=session["tool"] if session else None,
                             images=session["images"] if session else [],
                             request_func=bb.read("request_func"), reason=reason)
        if session:
            warning = session.get('baseline_warning')
            self.ctx.events.emit('tooltip_state', phase='fail', message=str(reason), tool=session['tool'], plc_tool_id=bb.read('plc_tool_id'),
                                 rounds=session.get('rounds', []),
                                 camera_drift=session.get('camera_drift'),
                                 camera_settings_warning=f'{warning}　{diagnostic(reason)["what"]}' if warning else None)
            save_session_record(self.ctx, session, '失败', str(reason))
            write_tooltip_summary(self.ctx.events, session, "失败", str(reason))
        change_mode(bb, self.ctx, Mode.IDLE, self.name)
        bb.write("tooltip_session", None, self.name)
        bb.write("tooltip_baseline", None, self.name)
        details = bb.read("error_diagnostic", None) or diagnostic(
            reason, code="TOOLTIP-FAILED", where="换针对刀", hint="检查对刀基准、相机和设备位置。",
        )
        bb.write("reply_diagnostic", details, self.name)
        error_type = bb.read("error_type", None)
        unexpected = (session and session.get("measurement_exception")) or error_type not in (None, "GuardError")
        blocked = details["reason_code"] == "CALIBRATION-CHAIN"
        bb.write("reply_func", 999 if blocked or unexpected else 131, self.name)
        bb.write("reply_failure", True, self.name)
        bb.write("reply_coordinates", {}, self.name)
        bb.write("reply_tool", None, self.name)


class ConfirmCalibration(TreeNode):
    """自动下发探测和对准移动，处理需要操作员介入的轮次。"""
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
            from .tool_offset import reader
            command = reader(self.ctx).poll({'tooltip_abort', 'tooltip_click'}, defer_unallowed=True)
            if command:
                if command[0] == 'tooltip_abort':
                    fail('用户放弃')
                return self.start_click()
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
                             quality_warning='；'.join(session.get('round_warnings', [])),
                             camera_drift=session.get('camera_drift'),
                             jacobian_status=session.get('jacobian_status', '未测' if session['probing'] else '已存'),
                             jacobian_quality=session.get('jacobian_quality'),
                             jacobian_rejection=session.get('jacobian_rejection') if session['probing'] else None,
                             **fields)

    def fit_probe(self):
        bb = self._blackboard; session = bb.read('tooltip_session'); baseline = bb.read('tooltip_baseline')
        samples = session['probe_samples'] + [{'actual': list(bb.read('actual')), 'points': dict(bb.read('tooltip_points'))}]
        quality_path = Path(__file__).resolve().parents[3] / 'config' / 'tooltip_baseline.yaml'
        quality_config = (yaml.safe_load(quality_path.read_text(encoding='utf-8')) or {}).get('quality', {})
        max_fit_rms = float(quality_config.get('max_fit_rms_px', 2.0))
        max_condition = self.ctx.config.tool_calibration.max_condition
        warnings = []
        try:
            x = np.asarray([s['actual'] for s in samples], dtype=float)
            x -= x.mean(axis=0)
            views, rms = [], {}
            for view in baseline.views:
                y = np.asarray([s['points'][view.name] for s in samples], dtype=float)
                y -= y.mean(axis=0)
                fit = fit_view_jacobian(list(zip(x, y)))
                if fit.rms_px > max_fit_rms or fit.condition_number > max_condition:
                    warnings.append(f'{view.name} 探测拟合残差 {fit.rms_px:.3f} px，位移矩阵条件数 {fit.condition_number:.3f}，超过阈值')
                rms[view.name] = float(fit.rms_px)
                views.append(replace(view, jacobian=fit.jacobian.tolist()))
            quality = _station_jacobian_quality(views)
            if quality['reason']:
                warnings.append(quality['reason'])
            condition = quality['condition_number']
            if condition is not None and condition > max_condition:
                warnings.append(f'联合雅可比条件数 {condition:.3f} 超过 {max_condition:g}')
            # A fit must provide both lateral/Z projections for the collision guard
            # and three independent axes for the correction solver.
            if condition is None or np.linalg.matrix_rank(np.vstack([view.jacobian for view in views])) < 3:
                raise ValueError('缺少可观测的三轴雅可比')
        except (GuardError, ValueError, np.linalg.LinAlgError) as exc:
            _note_tooltip_quality(self.ctx, bb, [*warnings, f'本组探测无法求解，自动重新探测：{exc}'])
            session['probe_samples'] = []
            return

        quality.update(rms_px=rms, passed=not warnings, reason='；'.join(warnings))
        _note_tooltip_quality(self.ctx, bb, warnings)
        measured = replace(baseline, views=tuple(views), jacobian_pending=False,
                           jacobian_measured_at=self.ctx.events.clock().isoformat(),
                           jacobian_session=str(session['task_ids'][0]), jacobian_quality=quality)
        status = '本次测得'
        if quality['passed']:
            from nest_clear.baseline.session import baseline_mapping
            from nest_clear.tooloffset.store import save_mapping
            mapping = baseline_mapping(measured)
            path = Path(self.ctx.config.tool_calibration.directory) / f"tool{session['tool']}_baseline.yaml"
            stored = yaml.safe_load(path.read_text(encoding='utf-8'))
            if 'camera_settings' in stored:
                mapping['camera_settings'] = stored['camera_settings']
            save_mapping(path, mapping, f"tool{session['tool']}_baseline")
        else:
            status = '本次测得（仅用于本次对刀）'
        bb.write('tooltip_baseline', measured, self.name)
        session.update(probing=False, probe_samples=samples, jacobian_status=status, jacobian_quality=quality)
        self.ctx.events.emit('tooltip_jacobian', tool=session['tool'], quality=quality, samples=samples)

    def prepare(self):
        bb = self._blackboard; session = bb.read('tooltip_session'); cfg = self.ctx.config.tool_calibration
        points = bb.read('tooltip_points')
        if any(points[v] is None for v in ('front', 'side')):
            fail('相机无法识别针尖')
        _require_tooltip_reference(bb)
        if session['probing'] and len(session['probe_samples']) == 4:
            self.fit_probe()
        baseline = bb.read('tooltip_baseline'); actual = np.asarray(bb.read('actual'), dtype=float)
        where = f"对刀工具 {session['tool']}"
        _guard_tooltip_position(actual, cfg, where)
        self.take_probe_sample = session['probing']
        self.fine_alignment = False
        if session['probing']:
            index = len(session['probe_samples'])
            target = np.array(session['station_origin'])
            if index < 3:
                if index == 2 and target[2] + cfg.probe_step_mm > cfg.station_z_max_mm:
                    target[2] = max(cfg.change_z_min_mm, target[2] - cfg.probe_step_mm)
                else:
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
                self.take_probe_sample = False
                delta = np.clip(delta, -cfg.max_step_mm, cfg.max_step_mm)
                target = actual + delta
            message = f'探测中 第{index + 1}/4步：' + (
                '分步到探测目标' if not self.take_probe_sample else
                f'探测 {"XYZ"[index]} 轴' if index < 3 else '返回会话起点')
            stage = '探测'
        else:
            solve = SolveTips(self.ctx); solve._blackboard = bb
            solve.perform()
            result = bb.read('tooltip_result')
            aligned = is_aligned(result, cfg.tip_tolerance_mm)
            if not aligned:
                _guard_tooltip_position(actual + result.delta_xyz, cfg, where)
                self.fine_alignment = bool(np.all(np.abs(result.delta_xyz) <= cfg.max_step_mm))
            delta = np.zeros(3) if aligned else _correction_step(result.delta_xyz, cfg)
            target = actual + delta
            message = '已在范围内，请确认' if aligned else '等待确认移动'
            stage = '对准'
        if not aligned:
            _check_move_budget(session, cfg)
        _guard_tooltip_position(target, cfg, where)
        lift = _plan_tooltip_clearance_lift(self.ctx, bb, session, actual, points, delta, cfg, where)
        self.clearance_lift = lift is not None
        if lift is not None:
            lift_target, pred_gap, before_gap = lift
            self.take_probe_sample = False
            self.fine_alignment = False
            aligned = False
            target = lift_target
            delta = target - actual
            stage = '防撞抬升'
            message = f'标准尖间隙不足，先抬高 Z 再识别（Z {actual[2]:.3f}→{target[2]:.3f} mm，预测间隙 {before_gap:.3f}→{pred_gap:.3f} mm）'
            logger.warning('工具 %s 换针对刀%s', session['tool'], message)
            self.ctx.events.emit(
                'tooltip_clearance_lift',
                task_id=bb.read('task_id'),
                tool=session['tool'],
                actual=actual.tolist(),
                target=target.tolist(),
                gap_before_mm=before_gap,
                gap_after_mm=pred_gap,
                lift_count=int(session.get('clearance_lifts', 0)) + 1,
            )
        self.aligned, self.target, self.delta, self.stage = aligned, target, delta, stage
        self.sample = {'actual': actual.tolist(), 'points': {k: list(v) for k, v in points.items()}}
        visual = view_settings()
        target_live = _bb_read(bb, 'tooltip_target_live', None) or {v.name: v.target_uv for v in baseline.views}
        deviations = {v.name: ((np.asarray(points[v.name]) - target_live[v.name]) * visual['main_um_per_px' if v.name == 'front' else 'aux_um_per_px'] / 1000).tolist() for v in baseline.views}
        used_click = bool(session.get('tip_clicks'))
        auto_move = not (aligned or used_click)
        auto_confirmed = aligned and not used_click
        session['pending'] = {'stage': stage, 'pixels': self.sample['points'], 'deviation_mm': deviations,
                              'delta': delta.tolist(), 'target': target.tolist(), 'cumulative': (target-baseline.p0).tolist(),
                              'click': self.manual, 'automatic': auto_move, 'images': session['images'][-1],
                              'target_live': {k: list(v) for k, v in target_live.items()},
                              'camera_drift': _bb_read(bb, 'tooltip_camera_drift', None),
                              'warnings': list(session.get('round_warnings', []))}
        if not session['probing']:
            session['pending'].update(session['solve_diagnostics'])
        if auto_move or auto_confirmed:
            from .tool_offset import reader
            command = reader(self.ctx).poll({'tooltip_abort', 'tooltip_click'}, defer_unallowed=True)
            if command:
                if command[0] == 'tooltip_abort':
                    fail('用户放弃')
                return self.start_click()
            return self.complete_step(auto_confirmed=auto_confirmed)
        save_session_record(self.ctx, session, '进行中')
        phase = 'in_range' if aligned else 'probe' if session['probing'] else 'confirm_move'
        self.publish(phase, message, pixels=self.sample['points'], deviation_mm=deviations,
                     delta=delta.tolist(), target=target.tolist(), cumulative=(target - baseline.p0).tolist(), click=self.manual)
        return Status.RUNNING

    def start_click(self):
        bb = self._blackboard
        context = mp.get_context('spawn')
        parent, child = context.Pipe(False)
        self.connection = parent
        self.process = context.Process(target=_click_process, args=(
            child, bb.read('tooltip_images'), bb.read('tooltip_points'), bb.read('tooltip_session')['tool']))
        self.process.start()
        child.close()
        self.click_started = time.monotonic()
        self.publish('clicking', '请依次点选两台相机的针尖')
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
            session.update(ended=True, aligned_position=tuple(bb.read('actual')), auto_confirmed=auto_confirmed, clearance_lifts=0)
            func = 111 if session['tool'] == 1 else 121
        else:
            if getattr(self, 'clearance_lift', False):
                session['clearance_lifts'] = int(session.get('clearance_lifts', 0)) + 1
            else:
                session['clearance_lifts'] = 0
            if self.take_probe_sample:
                session['probe_samples'].append(self.sample)
            if self.fine_alignment:
                session['iterations'] += 1
            session['moves'] += 1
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
                self.publish('wait_plc', '自动移动已下发，等待 PLC 到位',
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
                if self.connection.poll():
                    try:
                        result = self.connection.recv()
                    except EOFError:
                        result = _DISPLAY_ERROR
                elif self.process.is_alive() and time.monotonic() - self.click_started < self.ctx.config.tool_calibration.click_timeout_s:
                    return Status.RUNNING
                else:
                    result = '人工点击超时' if self.process.is_alive() else _DISPLAY_ERROR
                    if self.process.is_alive():
                        self.process.terminate()
                self.process.join(timeout=.1)
                self.connection.close()
                self.process = None
                if not isinstance(result, dict) or len(result) != 2 or any(r.point_uv is None for r in result.values()):
                    _note_tooltip_quality(self.ctx, bb, [f'人工点击未完成：{result}'])
                    return self.prepare()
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
                    baseline = bb.read('tooltip_baseline')
                    target_live = _bb_read(bb, 'tooltip_target_live', None) or {v.name: v.target_uv for v in baseline.views}
                    revision = paths.get('manual_revision', 0) + 1
                    push = _tooltip_push(self.ctx, session, paths, '人工修订', revision=revision)
                    if push:
                        paths['manual_revision'] = revision
                    for view in baseline.views:
                        paths['overlay'][view.name] = archive.calibration(bb.read('tooltip_images')[view.name], session['tool'], bb.read('task_id'), paths['iteration'], view.name,
                                            points[view.name], target_live[view.name], paths['raw'].get(view.name), focus=focus,
                                            um_per_px=visual['main_um_per_px' if view.name == 'front' else 'aux_um_per_px'], radius_mm=visual['main_tol_mm'], manual=True,
                                            threshold=self.ctx.config.tool_calibration.detection[view.name]['threshold'],
                                            ref_point=(bb.read('tooltip_ref_points') or {}).get(view.name), **push)
                self.manual = True
                return self.prepare()
            from .tool_offset import reader
            allowed = {'tooltip_abort', 'tooltip_click',
                       'tooltip_confirm_result' if self.aligned else 'tooltip_confirm_move'}
            command = reader(self.ctx).poll(allowed)
            if not command:
                return Status.RUNNING
            name, _ = command
            if name == 'tooltip_abort':
                fail('用户放弃')
            if name == 'tooltip_click':
                return self.start_click()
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
    """组合启动或继续的对刀步骤及失败处理。"""
    steps = []
    if start:
        steps.append(StartCalibration(ctx))
    else:
        steps.append(RecordTask(ctx))
    steps.extend([
        SettleTooltipPosition(
            ctx.board,
            ctx.config,
            ctx.events,
            name="读取对刀实时坐标",
            event_name="tooltip_arrival",
            where="换针对刀到位监督",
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
