"""菲林十字对准、移动守卫与逐次记录。"""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import logging
import math

import cv2
from autoweaver.motion_policy.nodes.node import Status

from nest_clear.guard import GuardError, diagnostic
from nest_clear.plan.scan_path import guard_position
from nest_clear.record.images import record_image_error
from nest_clear.record.repeat_position import append_result, last_plc_init, reserve_round
from nest_clear.vision.fine import fine_camera_xy
from nest_clear.vision.hair_integration import _chinese
from .leaves import CheckArrival, Instant
from .work_cycle import Reply, XYZ

logger = logging.getLogger(__name__)
PREPOSITION = "repeat_preposition"
ALIGN = "repeat_align"


@dataclass
class Alignment:
    """同一标签从某一方向开始的一次独立对准。"""

    approach: tuple[float, float]
    command: XYZ | None = None
    preposition: XYZ | None = None
    corrections: int = 0


class RepeatPosition:
    def __init__(self, config, events, calibration, tray, started_at):
        self.settings = config.repeat_position
        self.travel = config.travel
        self.directory = config.record_directory
        self.events = events
        self.calibration = calibration
        self.tray = tray
        self.day = datetime.fromtimestamp(started_at).date()
        self.last_init = last_plc_init(self.directory, started_at)
        self.round = reserve_round(self.directory, self.day)
        self.principal = (float(calibration.K[0, 2]), float(calibration.K[1, 2]))
        step = self.settings["approach_offset_mm"]
        self.directions = ((-step, -step),) if self.settings["approach"] == "same" else (
            (-step, 0.), (step, 0.), (0., -step), (0., step))
        self.completed = set()
        self.stage = PREPOSITION
        self.target = None
        self.attempt = None
        self.events.emit("repeat_position_tray", tray=tray, round=self.round,
                         last_plc_init_at=self.last_init, settings=self.settings)

    def start_view(self, cycle, pose, observations, capture_id):
        """按配置顺序选靶，同一标签在重叠视野中只测一组。"""
        by_label = {}
        for obs in observations:
            label = getattr(obs, "film_label", None)
            if obs.status != "other_view" and label not in self.completed:
                by_label.setdefault(label, obs)
        self.queue = deque((by_label[label], approach) for label in self.settings["targets"]
                           if label in by_label for approach in self.directions)
        self.coarse_pose = pose
        self.coarse_capture_id = capture_id
        event = {"type": "coarse", "view_index": cycle.view_index,
                 "coarse_shots": cycle.coarse_shots, "removable_count": 0}
        return self._next(cycle, event)

    def _where(self, cycle):
        return f"重复定位第 {self.round} 轮／盘 {self.tray}／视野 {cycle.view_index + 1}／{self.target.film_label}／方向 {self.attempt.approach}"

    def can_reach(self, xyz):
        return all(low <= value <= high and math.isfinite(value)
                   for value, (low, high) in zip(xyz, self.travel))

    def _move(self, cycle, xyz, event):
        dx, dy = self.attempt.approach
        preposition = xyz[0] + dx, xyz[1] + dy, xyz[2]
        for position, name in ((xyz, "目标位"), (preposition, "预位")):
            if not cycle.can_reach(position):
                where = f"{self._where(cycle)}／{name}"
                guard_position(position, self.travel, where)
                raise GuardError("POSITION-TRAVEL", f"坐标 {position} 超出配置的可作业区域", where,
                                 "检查菲林位置、预位偏移和 vision.pick_region_mm。")
        self.attempt.command, self.attempt.preposition = xyz, preposition
        self.stage = PREPOSITION
        return Reply(1, scan_xyz=preposition, removable_count=0, event=event)

    def _next(self, cycle, event):
        while self.queue:
            self.target, approach = self.queue.popleft()
            self.attempt = Alignment(approach)
            xyz = None
            try:
                xyz = cycle._fine_coord(self.target.target.xyz, self.coarse_pose)
                return self._move(cycle, xyz, event)
            except GuardError as exc:
                outcome = "超行程" if exc.code == "POSITION-TRAVEL" else "识别失败"
                self._record(cycle, outcome, proposed_xyz=xyz, details=diagnostic(exc))
        self.target = self.attempt = None
        return cycle.next_repeat_view(event)

    def after_preposition(self, cycle):
        self.stage = ALIGN
        return Reply(1, scan_xyz=self.attempt.command, event=self._capture_event(cycle, PREPOSITION))

    def _capture_event(self, cycle, reason):
        return {"type": "repeat_position", "view_index": cycle.view_index, "reason": reason,
                "removable_count": 0, "label": self.target.film_label}

    def after_alignment(self, cycle, bb):
        event = self._capture_event(cycle, ALIGN)
        settle = bb.read("actual_settle")
        actual = bb.read("actual")
        detection = bb.read("detection") or {}
        result = detection.get("fine_result")
        fields = dict(plc_actual_xyz=actual, settle_jitter_mm=settle["range_mm"],
                      settle=settle, raw_path=bb.read("raw_path"), capture_id=bb.read("capture_id"),
                      task_id=bb.read("task_id"), request_func=bb.read("request_func"))

        def failure(outcome, code, what, hint):
            fields["details"] = diagnostic(what, code=code, where=self._where(cycle), hint=hint)
            self._record(cycle, outcome, **fields)
            return self._next(cycle, event), None

        if not settle["stable"]:
            return failure("坐标不稳定", "REPEAT-POSITION-UNSTABLE",
                           f"实时坐标等待 {settle['wait_s']} 秒仍未稳定，XYZ 抖动 {settle['range_mm']} mm",
                           "检查模组振动、PLC 到位时序和 arrival_settle 配置后重测。")
        if result is None or result.status != "ok" or result.pick_uv is None or result.target_xyz is None:
            reason = result.reason if result is not None else bb.read("error")
            return failure("识别失败", "REPEAT-POSITION-CROSS", reason or "精拍未检出指定标签的十字中心",
                           "检查菲林标签、光照、遮挡和 pick_accuracy.sheet 后重测。")

        cross = tuple(float(v) for v in result.pick_uv)
        residual = math.dist(cross, self.principal)
        fields.update(cross_px=cross, residual_px=residual)
        try:
            corrected = fine_camera_xy(result.target_xyz, actual, self.calibration)
        except GuardError as exc:
            return failure("识别失败", exc.code, exc.what, exc.hint)
        fields["pixel_corrected_xyz"] = corrected
        if residual <= self.settings["tolerance_px"]:
            row = self._record(cycle, "重合", **fields)
            return self._next(cycle, event), row

        command = self.attempt.command
        # 像素换算使用本帧实测位姿；真正下发的 Z 始终使用第一次精拍指令的 Z。
        proposed = (*corrected[:2], command[2])
        distance = math.dist(proposed[:2], command[:2])
        fields.update(proposed_xyz=proposed, step_mm=distance)
        if distance > self.settings["max_step_mm"]:
            return failure("修正量过大", "REPEAT-POSITION-STEP",
                           f"单步 XY 修正 {distance:.3f} mm，超过 {self.settings['max_step_mm']} mm",
                           "检查菲林靶点、相机标定和 PLC 到位坐标。")
        if self.attempt.corrections >= self.settings["max_corrections"]:
            return failure("未收敛", "REPEAT-POSITION-CONVERGENCE",
                           f"修正 {self.attempt.corrections} 次后残差仍为 {residual:.3f} px",
                           "检查模组重复性、十字识别质量和像素容差后重测。")
        try:
            reply = self._move(cycle, proposed, event)
        except GuardError as exc:
            fields["details"] = diagnostic(exc)
            self._record(cycle, "超行程", **fields)
            return self._next(cycle, event), None
        self.attempt.corrections += 1
        return reply, None

    def _record(self, cycle, outcome, **fields):
        row = {
            "time": datetime.now().astimezone().isoformat(), "tray": self.tray, "round": self.round,
            "view": cycle.view_index + 1, "label": self.target.film_label,
            "approach": self.attempt.approach, "outcome": outcome,
            "corrections": self.attempt.corrections, "residual_px": None, "cross_px": None,
            "principal_px": self.principal, "plc_actual_xyz": None, "settle_jitter_mm": None,
            "command_xyz": self.attempt.command, "preposition_xyz": self.attempt.preposition,
            "pixel_corrected_xyz": None, "last_plc_init_at": self.last_init, "raw_path": None,
            "coarse_capture_id": self.coarse_capture_id,
            **fields,
        }
        try:
            append_result(self.directory, self.day, row)
        except OSError as exc:
            details = diagnostic(exc, code="REPEAT-POSITION-RECORD", where=self._where(cycle),
                                 hint="检查重复定位记录目录的权限和剩余空间，从事件日志查找本次结果。")
            logger.error("重复定位结果写入失败：%s", details)
            row["record_error"] = details
        self.events.emit("repeat_position", **row)
        if self.attempt.approach == self.directions[-1]:
            self.completed.add(self.target.film_label)
        return row


class RepeatArrival(CheckArrival):
    """沿用异步取样，稳定性由重复定位按次处理。"""

    def finish(self, res):
        bb = self._blackboard
        bb.write("actual_settle", {**res.to_record(), "samples": res.samples}, self.name)
        bb.write("actual", res.xyz if res.stable else None, self.name)
        return Status.SUCCESS


class PrepareRepeatCapture(Instant):
    def __init__(self):
        super().__init__(name="准备重复定位拍照")

    def perform(self):
        bb = self._blackboard
        bb.write("actual", None, self.name)
        bb.write("actual_settle", None, self.name)
        bb.write("detection", None, self.name)


def show_alignment(ctx, bb, row, *, final=False):
    """将重合图走菲林精拍的图像归档及主相机推送路径。"""
    archive = getattr(ctx.events, "archive", None)
    pushing = getattr(ctx.publisher, "enabled", True)
    if not (archive or pushing):
        return
    try:
        image = bb.read("image")
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
        principal = tuple(map(round, row["principal_px"]))
        cross = tuple(map(round, row["cross_px"]))
        size = max(18, overlay.shape[1] // 60)
        cv2.drawMarker(overlay, principal, (0, 255, 255), cv2.MARKER_CROSS, size, 2, cv2.LINE_AA)
        cv2.circle(overlay, cross, 4, (0, 0, 255), -1, cv2.LINE_AA)
        _chinese(overlay, "视野中心", (principal[0] + size // 2, principal[1]), (0, 255, 255), size // 2)
        x, y, z = row["plc_actual_xyz"]
        text = (f"{row['label']}   residual={row['residual_px']:.3f} px   PLC X={x:.3f} Y={y:.3f} Z={z:.3f}"
                f"   corrections={row['corrections']}")
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(1.5, max(.25, (overlay.shape[1] - 16) / cv2.getTextSize(text, font, 1., 2)[0][0]))
        cv2.putText(overlay, text, (8, max(16, round(32 * scale))), font, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(overlay, text, (8, max(16, round(32 * scale))), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
        if pushing:
            title = f"盘{row['tray']} 菲林 重复定位 {row['label']} 重合"
            ctx.publisher.publish("main", overlay, title=f"{title}，盘完成" if final else title,
                                  batch_id=row["tray"], final=final)
        if archive:
            archive.rendered(overlay, row["view"], row["task_id"], row["raw_path"],
                             ctx.config.vision.preview_window,
                             **({"capture_id": row["capture_id"]} if ctx.events.run_directory is not None else {}))
    except Exception as exc:
        record_image_error(ctx.events, f"重复定位重合图 {row['raw_path']}", exc, row["task_id"])
