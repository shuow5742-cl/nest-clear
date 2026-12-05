"""主相机标定的单次请求行为树。"""
import json
import math
import logging
import time
from hashlib import sha256
from pathlib import Path

from autoweaver.motion_policy.nodes.node import Status

from autoweaver.motion_policy.nodes.control.fallback import Fallback
from autoweaver.motion_policy.nodes.control.sequence import Sequence

from nest_clear.display.calibration import publish_result
from nest_clear.config import DEFAULT_CAMERA_CALIBRATION_TRAVEL
from nest_clear.plan.scan_path import guard_position
from nest_clear.guard import GuardError, diagnostic, format_pose
from .calibration import change_mode
from .leaves import CallWorker, Instant, Predicate, SettlePosition
from .modes import Mode


logger = logging.getLogger(__name__)


def _camcal_travel(config):
    return config.camera_calibration.get("travel") or DEFAULT_CAMERA_CALIBRATION_TRAVEL


def write_session_record(ctx, session, engine=None):
    """写出相机标定会话记录与到位摘要（优先在 CamcalWorker 后台线程调用，避免阻塞行为树 tick）。"""
    if ctx.events.run_directory is None or session.get("timed_out") or session.get("record_written"):
        return
    try:
        path = ctx.events.run_directory / "camcal" / session["directory"] / "session_record.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = engine.session_record() if engine is not None else {"version": 1, "observations": []}
        record["arrivals"] = session.get("arrivals", [])
        path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        from nest_clear.camcal.probe import summarize
        (path.parent / "plc_actual_summary.json").write_text(
            json.dumps(summarize(session.get("probes", [])), ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        session["record_written"] = True
    except Exception as exc:
        ctx.events.emit("error", operation="camcal_record", reason=str(exc))


def finish(ctx, bb, outcome, **fields):
    session = bb.read("camcal_session", None)
    if session:
        engine = session.get("engine")
        terminal = session.get("push_terminal")
        expected = "done" if outcome == "done" else "fail"
        if terminal and terminal[0] == expected:
            _, title, batch = terminal
        else:
            title = "相机标定 完成" if outcome == "done" else f"相机标定 失败：{fields.get('reason', '')}"
            batch = f"camcal-{session['directory']}-result"
        publish_result(ctx, title, batch, passed=outcome == "done", image=session.get("push_image"))
        write_session_record(ctx, session, engine)
        ctx.events.emit("camcal_" + outcome, task_id=bb.read("task_id"), start_time=session["start_time"],
                        end_time=ctx.events.clock().isoformat(), n_images=session["shots"], **fields)
    if bb.read("mode") == Mode.CAMERA_CALIBRATING:
        change_mode(bb, ctx, Mode.IDLE, "结束相机标定")
    bb.write("camcal_session", None, "结束相机标定")
    ctx.events.active_camcal = None
    ctx.events.abort_camcal = None


class Prepare(Instant):
    def __init__(self, ctx):
        super().__init__(name="检查相机标定位置")
        self.ctx = ctx

    def perform(self):
        bb = self._blackboard
        session = bb.read("camcal_session", None)
        actual = bb.read("actual")
        if not isinstance(actual, (tuple, list)) or len(actual) != 3 or not all(math.isfinite(x) for x in actual):
            reason = "相机标定实时坐标无效"
            if session is not None:
                finish(self.ctx, bb, "aborted", reason=reason)
            raise ValueError(reason)
        bb.write("camcal_goto_start", False, self.name)
        tolerance = self.ctx.config.camera_calibration.get("position_tolerance_mm", 0.05)
        if session is None:
            start = self.ctx.config.camera_calibration.get("start_xyz")
            if start is None:
                raise GuardError("CAMCAL-START-UNSET", "未配置相机标定起始坐标", "相机标定", "在配置 camera_calibration.start_xyz 填写起始坐标。")
            target = tuple(start)
            move = any(abs(a-b) > tolerance for a, b in zip(actual, target))
            if move:
                guard_position(target, _camcal_travel(self.ctx.config), "相机标定")
            now = self.ctx.events.clock()
            initial_settle = bb.read("actual_settle", None)
            arrivals = [{"task_id": bb.read("task_id"), "actual": list(actual), **initial_settle}] if isinstance(initial_settle, dict) else []
            session = {"start": None if move else tuple(actual), "target": target if move else None, "shots": 0, "engine": None,
                       "start_time": now.isoformat(), "directory": now.strftime("%Y%m%d_%H%M%S_%f"), "arrivals": arrivals}
            bb.write("camcal_session", session, self.name)
            self.ctx.events.active_camcal = session
            self.ctx.events.abort_camcal = lambda reason: finish(self.ctx, bb, "aborted", reason=reason)
            change_mode(bb, self.ctx, Mode.CAMERA_CALIBRATING, self.name)
            self.ctx.events.emit("camcal_start", task_id=bb.read("task_id"), start_xyz=target)
            if move:
                bb.write("camcal_goto_start", True, self.name)
                bb.write("reply_coordinates", {"scan_xyz": target}, self.name)
                bb.write("reply_func", 80, self.name)
                bb.write("reply_tool", None, self.name)
                self.ctx.events.emit("camcal_goto_start", task_id=bb.read("task_id"), actual=actual, target=target)
        elif session["target"] is not None:
            if any(abs(a-b) > tolerance for a,b in zip(actual, session["target"])):
                reason = f"相机标定到位超差：期望 {format_pose(session['target'])}，实际 {format_pose(actual)}，公差 {tolerance} mm"
                finish(self.ctx, bb, "aborted", reason=reason)
                raise ValueError(reason)
            if session["start"] is None:
                session["start"] = tuple(actual)


class RecordProbe(Instant):
    def __init__(self, ctx, after=False):
        super().__init__(name="记录拍照后坐标" if after else "记录拍照前坐标")
        self.ctx, self.after = ctx, after

    def perform(self):
        from nest_clear.camcal.probe import make_probe
        bb = self._blackboard
        session = bb.read("camcal_session")
        probes = session.setdefault("probes", [])
        if self.after:
            previous = probes[-1]
            probe = make_probe(previous['sequence'], previous['target_xyz'], previous['before'], bb.read('camcal_probe_after'), previous['algorithm_actual_xyz'])
            probes[-1] = probe
        else:
            probe = make_probe(session['shots'] + 1, session['target'] or session['start'], bb.read('camcal_probe_before'), [], bb.read('actual'))
            probes.append(probe)
        if self.ctx.events.run_directory is not None:
            path = self.ctx.events.run_directory / 'camcal' / session['directory'] / f"s{probe['sequence']:02d}_plc_actual.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(probe, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


class TimedCamcal(CallWorker):
    def __init__(self, ctx, payload):
        super().__init__(ctx.board, "camcal", payload, "camcal_result", name="异步相机标定")
        self.ctx = ctx

    def on_start(self):
        self.started = time.monotonic()
        return super().on_start()

    def on_running(self):
        status = super().on_running()
        if status == Status.RUNNING and time.monotonic() - self.started >= self.ctx.config.camera_calibration.get('solve_timeout_s', 60.0):
            elapsed = time.monotonic() - self.started
            reason = f"相机标定 worker 超时（{elapsed:.3f}s）"
            self._blackboard.read('camcal_session')['timed_out'] = True
            self._blackboard.write('error', reason, self.name)
            self._blackboard.write('error_diagnostic', diagnostic(reason, code='CAMCAL-TIMEOUT', where='相机标定', hint='检查求解耗时和程序日志。'), self.name)
            logger.error("%s Task_ID=%s", reason, self._blackboard.read('task_id'))
            self.ctx.events.emit('camcal_timeout', task_id=self._blackboard.read('task_id'), code='CAMCAL-TIMEOUT', reason=reason, elapsed_s=elapsed)
            return Status.FAILURE
        return status


class Process(Instant):
    def __init__(self, ctx):
        super().__init__(name="相机标定采样及求解")
        self.ctx = ctx

    def perform(self):
        bb, ctx = self._blackboard, self.ctx
        session = bb.read("camcal_session")
        result = bb.read("camcal_result")
        step, raw = result['step'], result['raw_path']
        bb.write("raw_path", raw, self.name)
        if step.kind == "fail":
            hint = "请" + step.reason.rsplit("请", 1)[1] if step.reason and "请" in step.reason else "检查标定板、相机光照和运动位置。"
            bb.write("reply_diagnostic", diagnostic(step.reason, code=step.code or "CAMCAL-FAILED", where="相机标定", hint=hint), self.name)
            finish(ctx, bb, "failed", code=step.code, reason=step.reason, detail=step.detail, raw_path=raw)
            reply = 82
        elif step.kind == "done":
            if ctx.camcal_save is None:
                from nest_clear.camcal.session import save_calibration
                save = save_calibration
            else:
                save = ctx.camcal_save
            path = Path(ctx.calibration_path or ctx.config.vision.calibration)
            backup = save(step.result, path, path.parent / "history")
            if ctx.calibration_updated:
                ctx.calibration_updated(step.result.calibration)
            ctx.calibration = step.result.calibration
            ctx.events.calibration_placeholder = False
            ctx.events.camera_calibration_sha256 = sha256(path.read_bytes()).hexdigest()
            from .pick_accuracy import refresh_existing
            refresh_existing(ctx)
            from .tool_offset import _existing
            from nest_clear.baseline.session import refresh_existing as refresh_baseline
            ctx.events.emit('tooloffset_state', existing=_existing(ctx))
            refresh_baseline(ctx)
            ctx.events.meta_update(task_id=bb.read("task_id"), request_func=80, calibration=str(path), backup=str(backup) if backup else None, report=step.result.report)
            report = dict(step.result.report)
            calibration = step.result.calibration
            if hasattr(calibration, "K"):
                report.update(K=calibration.K.tolist(), distortion=calibration.distortion.tolist())
            finish(ctx, bb, "done", report=report, calibration_path=str(path), backup_path=str(backup) if backup else None)
            reply = 81
        elif step.kind == "move":
            target = tuple(step.target_xyz)
            cfg = session["cfg"]
            if len(target) != 3 or any(not math.isfinite(v) for v in target) or any(abs(target[i]-session["start"][i]) > (cfg.xy_limit_mm if i < 2 else cfg.z_limit_mm) for i in range(3)):
                raise ValueError(f"相机标定目标超出起始位置相对行程：{format_pose(target)}")
            session["target"] = target
            bb.write("reply_coordinates", {"scan_xyz": target}, self.name)
            reply = 80
        else:
            raise ValueError(f"未知相机标定步骤 {step.kind!r}")
        if reply != 80:
            bb.write("reply_coordinates", {}, self.name)
        bb.write("reply_func", reply, self.name)
        bb.write("reply_failure", reply == 82, self.name)
        bb.write("reply_tool", None, self.name)


class CheckTarget(Instant):
    def __init__(self, ctx):
        super().__init__(name="检查相机标定终点")
        self.ctx = ctx

    def perform(self):
        bb = self._blackboard
        if bb.read("reply_func") == 80:
            try:
                guard_position(bb.read("reply_coordinates")["scan_xyz"], _camcal_travel(self.ctx.config), "相机标定")
            except GuardError as exc:
                finish(self.ctx, bb, "failed", code=exc.code, reason=exc.what)
                raise


class Failed(Instant):
    def __init__(self, ctx):
        super().__init__(name="相机标定失败并准备 82")
        self.ctx = ctx

    def perform(self):
        bb = self._blackboard
        reason = str(bb.read("error"))
        if bb.read("camcal_session", None):
            finish(self.ctx, bb, "failed", code=(bb.read("error_diagnostic", None) or {}).get("reason_code", "CAMCAL-FLOW"), reason=reason, detail={}, raw_path=bb.read("raw_path"))
        elif bb.read("mode") != Mode.CAMERA_CALIBRATING:
            publish_result(self.ctx, f"相机标定 失败：{reason}", f"camcal-{bb.read('task_id')}", passed=False)
        bb.write("reply_diagnostic", bb.read("error_diagnostic", None) or diagnostic(reason, code="CAMCAL-FLOW", where="相机标定", hint="检查相机连接、标定板和光照。"), self.name)
        bb.write("reply_func", 82, self.name)
        bb.write("reply_failure", True, self.name)
        bb.write("reply_coordinates", {}, self.name)
        bb.write("reply_tool", None, self.name)


def _record_camcal_arrival(ctx, bb, res):
    session = bb.read("camcal_session", None)
    if session is not None:
        session.setdefault("arrivals", []).append({
            "task_id": bb.read("task_id"),
            "actual": list(res.xyz),
            **res.to_record(),
        })
        if not res.stable:
            finish(ctx, bb, "aborted", reason="相机标定实时坐标稳定等待超时")


class _SettleCamcalPosition(SettlePosition):
    """读坐标失败或坐标无效时同步中止活动中的相机标定会话并回到空闲。"""

    def __init__(self, ctx, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ctx = ctx

    def _abort_if_failed(self, status: Status) -> Status:
        if status == Status.FAILURE and self._blackboard.read("camcal_session", None) is not None:
            reason = str(self._blackboard.read("error") or "相机标定实时坐标读取失败")
            finish(self.ctx, self._blackboard, "aborted", reason=reason)
        return status

    def on_start(self) -> Status:
        return self._abort_if_failed(super().on_start())

    def on_running(self) -> Status:
        return self._abort_if_failed(super().on_running())


def camera_branch(ctx):
    # 位置检查失败由统一 999 出口处理；采图和业务失败返回 82。
    def probe(count):
        return lambda bb: {"operation": "actual_probe", "count": count, "settle": ctx.config.arrival_settle}

    sample = Fallback([Sequence([CallWorker(ctx.board, "plc", probe(5), "camcal_probe_before", name="拍照前坐标诊断"), RecordProbe(ctx), CallWorker(ctx.board, "camera", lambda bb: {"stage":"camcal", "task_id":bb.read("task_id")}, "image", name="采集相机标定图"), CallWorker(ctx.board, "plc", probe(1), "camcal_probe_after", name="拍照后坐标诊断"), RecordProbe(ctx, after=True), TimedCamcal(ctx, lambda bb: {
        "context": ctx, "session": bb.read("camcal_session"), "captured": bb.read("image"),
        "actual": bb.read("actual"), "probe_before": bb.read("camcal_probe_before"), "probe_after": bb.read("camcal_probe_after"), "task_id": bb.read("task_id")}),
        Process(ctx)], name="采样及求解"), Failed(ctx)], name="相机标定或 82")
    read_actual = _SettleCamcalPosition(
        ctx,
        ctx.board,
        ctx.config,
        ctx.events,
        name="读取相机标定坐标",
        event_name="camcal_arrival",
        where="相机标定到位监督",
        target_fn=lambda bb: (bb.read("camcal_session", None) or {}).get("target"),
        tol_fn=lambda bb: ctx.config.camera_calibration.get("position_tolerance_mm", 0.05),
        on_settled=lambda bb, res: _record_camcal_arrival(ctx, bb, res),
    )
    return Sequence([read_actual, Prepare(ctx), Fallback([Predicate("前往起始位", lambda bb: bb.read("camcal_goto_start")), sample]), CheckTarget(ctx)], name="相机标定")
