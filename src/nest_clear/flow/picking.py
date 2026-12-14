"""将工作模式请求接入纯状态机及异步视觉处理。"""
import logging
from collections import Counter
from contextlib import contextmanager
from copy import copy
import math
from datetime import datetime
from pathlib import Path
import time
from typing import Any

from autoweaver.motion_policy.nodes.control.sequence import Sequence
from autoweaver.motion_policy.nodes.node import TreeNode

from nest_clear.display.calibration import publish_result
from nest_clear.guard import GuardError
from nest_clear.plan.scan_path import guard_position
from nest_clear.record.images import record_image_error
from nest_clear.tooltip.store import current_tools_offsets
from nest_clear import calibration_chain, exposure_gate_mode, hair_mode
from nest_clear.vision.fine import fine_camera_xy
from nest_clear.vision.hair_integration import (
    COLORS, boxes_intersect, draw_fine_view, gate_reason_text, render, render_film_locate, render_fine, select_coarse_boxes,
)
from .context import FlowContext
from .leaves import CallWorker, CheckArrival, Instant, Predicate, RecordCapture
from .modes import Mode
from .repeat_position import ALIGN, PREPOSITION, PrepareRepeatCapture, RepeatArrival, RepeatPosition, show_alignment
from .work_cycle import ProtocolViolation, State, WorkCycle

logger = logging.getLogger("nest_clear.flow.picking")

FILM_COLOR_OVERRIDES = {"rejected": COLORS["fine_failed"]}


def _file_signature(path: Path) -> tuple[int, int, int] | None:
    """返回文件的修改时间、大小和 inode，缺失时返回 None。"""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def calculate_pick_coords(target, offsets, pick_depth_z, travel, *, task_id=None, tool=None, compensation=None):
    """计算并校验两把工具的生产挑取坐标。"""
    selected = tool
    result = []
    for tool, offset in enumerate(offsets, 1):
        if selected is not None and tool != selected:
            continue
        delta = compensation(tool, target[:2]) if compensation else (0., 0.)
        # delta 是在对刀参考偏移下测得的残差，换针后仍叠加到实时对刀偏移。
        xyz = (target[0] + offset[0] + delta[0], target[1] + offset[1] + delta[1], pick_depth_z + offset[2])
        for axis, value, bounds in zip("XYZ", xyz, travel):
            if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise GuardError("POSITION-TRAVEL", f"工具 {tool} 的 {axis} 轴目标值 {value} 超出行程范围 {bounds}", f"挑取坐标 Task_ID={task_id}", "检查工具补偿、目标和设备行程。")
        result.append(xyz)
    return result[0] if selected is not None else (result[0], result[1])


def record_detection(ctx: FlowContext, bb: Any, cycle: WorkCycle, detection: dict,
                     stage: str, view: int, coarse_target: Any = None) -> None:
    """记录可复核的候选信息；日志失败不会改变状态转移。"""
    try:
        observations = detection.get("observations", [])
        result = detection.get("fine_result")
        if stage == "fine" and result is not None and coarse_target is not None:
            cycle.match_observations(observations, bb.read("capture_id"), create=False)
        ranked = {id(o): i for i, o in enumerate(cycle.targets, 1)}
        candidates = []
        for obs in observations:
            candidate = obs.candidate
            reason = gate_reason_text(obs.reason, candidate.source)
            candidates.append({"target_id": getattr(obs, "target_id", None), "bbox_px": candidate.bbox,
                "source": candidate.source,
                "identity_px": candidate.identity_uv, "identity_xyz": obs.identity,
                "pick_px": candidate.pick_uv, "pick_xyz": obs.target.xyz,
                "length_mm": obs.length, "area_mm2": obs.area,
                "width_mm": obs.area / obs.length if obs.length else 0,
                "gray_ratio": candidate.gray_ratio, "dark_frac": candidate.dark_frac,
                "gate_passed": obs.reason is None, "reject_reason": "超出可挑范围" if obs.status == "out_of_range" else reason,
                "responsibility": "OTHER" if obs.status == "other_view" else "本视野",
                "status": obs.status, "rank": ranked.get(id(obs))})
            if getattr(obs, "rank_value", None) is not None:
                candidates[-1]["span_mm"] = obs.rank_value
        counts = Counter(c["status"] for c in candidates)
        rejections = Counter(c["reject_reason"] for c in candidates if c["reject_reason"] and c["status"] not in ("covered", "hard"))
        fields = {"task_id": bb.read("task_id"), "request_func": bb.read("request_func"),
                  "capture_id": bb.read("capture_id"), "kind": stage, "view": view + 1,
                  "hair_mode": getattr(cycle, "hair_mode", "small"),
                  "elapsed_ms": detection.get("elapsed_ms"), "count": len(candidates),
                  "status_counts": dict(counts), "eligible_count": counts["eligible"],
                  "other_view_count": counts["other_view"], "rejections": dict(rejections),
                  "um_per_px": detection.get("um_per_px"), "z_mm": bb.read("actual")[2],
                  "candidates": candidates}
        if "film_window" in detection:
            fields["film_window"] = detection["film_window"]
        if "fine_roi" in detection:
            fields["fine_roi"] = detection["fine_roi"]
        if "foreign" in detection:
            foreign = detection.get("foreign_detections", detection["foreign"])
            summary = fields["foreign"] = {"count": len(foreign), "elapsed_ms": detection["foreign_elapsed_ms"]}
            if stage == "coarse":
                summary.update({
                    "by_kind": dict(Counter(obj.kind for obj in foreign)),
                    "objects": [
                        {"kind": obj.kind, "bbox_px": obj.bbox, "xyz": obj.xyz,
                         "length_mm": obj.length_mm, "area_mm2": obj.area_mm2, "strength": obj.strength,
                         "core_length_mm": obj.core_length_mm, "core_area_mm2": obj.core_area_mm2,
                         "core_width_mm": obj.core_width_mm, "aspect": obj.aspect,
                         "is_hair": obj.is_hair, "pick_px": obj.pick_uv,
                         "red_strength": obj.red_strength, "thickness_mm": obj.thickness_mm}
                        for obj in foreign
                    ],
                    "eligible_not_foreign": [
                        candidate["target_id"] for candidate in candidates
                        if candidate["status"] == "eligible" and candidate["target_id"] is not None
                        and not any(boxes_intersect(candidate["bbox_px"], obj.bbox) for obj in foreign)
                    ],
                })
                if "foreign_error" in detection:
                    summary["error"] = detection["foreign_error"]
        gate_event = detection.get("exposure_gate_event")
        if gate_event is not None:
            event, decisions = gate_event
            if event == "exposure_gate_frame":
                fields["covered_count"] = counts["covered"]
                fields["hard_count"] = counts["hard"]
            ctx.events.emit(event, task_id=fields["task_id"], capture_id=fields["capture_id"],
                            kind=stage, view=view + 1, candidates=decisions)
        for event, shadow_fields in detection.get("exposure_gate_shadow_events", ()):
            ctx.events.emit(event, **shadow_fields)
        if stage == "fine" and result is not None:
            selected = next((obs for obs in observations if obs.candidate is result.candidate), None)
            if selected is not None and getattr(selected, "target_id", None) != getattr(coarse_target, "target_id", None):
                ctx.events.emit("match_ambiguous", task_id=bb.read("task_id"), capture_id=bb.read("capture_id"),
                                target_id=getattr(coarse_target, "target_id", None),
                                selected_target_id=getattr(selected, "target_id", None), reason="精定位选中目标与粗拍身份不一致")
            fields.update(fine_box_half_mm=detection.get("fine_box_half_mm", ctx.config.vision.fine_box_half_mm),
                          selected_target_id=getattr(selected, "target_id", None),
                          selected_source=getattr(result.candidate, "source", None),
                          requested_target_id=getattr(coarse_target, "target_id", None),
                          box_candidate_count=result.box_candidate_count,
                          coarse_xyz=coarse_target.target.xyz if coarse_target else None,
                          fine_xyz=result.target_xyz,
                          coarse_fine_delta_mm=[b - a for a, b in zip(coarse_target.target.xyz, result.target_xyz)] if coarse_target and result.target_xyz is not None else None,
                          offset_mm=math.dist(coarse_target.target.xyz[:2], result.target_xyz[:2]) if coarse_target and result.target_xyz is not None else None,
                          failure_reason=None if result.status in ("ok", "fine_covered", "fine_hard")
                          else getattr(result, "reason", None) or result.status)
            prior_diag = getattr(result, "prior_diagnostics", None)
            if prior_diag is not None:
                fields["fine_prior"] = prior_diag.as_dict()
        ctx.events.emit("detection", **fields)
    except Exception:
        logger.exception("检测事件记录失败")


def _reset_tray_blackboard(bb: Any, writer: str) -> None:
    """复位 Blackboard 中全部盘级字段，防止上一盘残留进入新盘。"""
    defaults: dict[str, Any] = {
        "work_cycle": None,
        "next_index": 0,
        "scan": None,
        "targets": [],
        "attempted": [],
        "pending": None,
        "view_picks": 0,
        "tool_index": 0,
        "last_action": 0,
        "fine_render_data": None,
        "coarse_render_submit": None,
        "reply_coordinates": {},
        "reply_tool": None,
        "image": None,
        "capture_meta": None,
        "capture_shot": None,
        "detection": None,
        "raw_path": None,
        "actual": None,
    }
    for key, value in defaults.items():
        bb.write(key, value, writer)


def finish_tray(events: Any, bb: Any, cycle: WorkCycle | None, *, record_directory: Any = None) -> None:
    """幂等完成一盘收尾：结清待判挑取、清理菲林活动盘标记并发出一次 tray_end。"""
    if cycle is not None and getattr(cycle, "tray_ended", False):
        return
    flush_render = getattr(getattr(events, "archive", None), "flush_render", None)
    if flush_render is not None:
        flush_render()
    directory = record_directory if record_directory is not None else getattr(events, "directory", None)
    if cycle is not None:
        cycle.pending()
        from nest_clear.film_mode import end_tray
        try:
            end_tray(directory)
        except (OSError, AttributeError):
            logger.exception("清理上一盘菲林状态失败")
        current_tray = getattr(events, "tray_id", None)
        if current_tray is None or current_tray == cycle.tray:
            events.emit("tray_end", task_id=bb.read("task_id"), scans=bb.read("next_index"))
        cycle.tray_ended = True
        return
    from nest_clear.film_mode import end_tray
    try:
        end_tray(directory)
    except (OSError, AttributeError):
        logger.exception("清理菲林盘状态失败")
    events.emit("tray_end", task_id=bb.read("task_id"), scans=bb.read("next_index"))


class WorkRequest(Instant):
    """检查请求与状态，并在无需拍照时准备状态机应答。"""

    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="检查工作状态")
        self.ctx = ctx

    def _create_work_cycle(
        self,
        bb: Any,
        *,
        restarted: bool = False,
        previous_tray_id: str | None = None,
    ) -> WorkCycle:
        """按新盘规则完整初始化 WorkCycle、菲林模式、补偿与下针 Z 检查。"""
        from nest_clear.film_mode import end_tray, start_tray
        from nest_clear.pickaccuracy.store import evaluate, read, resolve_pick_z

        states = calibration_chain.require_tray(
            self.ctx.events, self.ctx.config, getattr(self.ctx, "calibration_path", None), bb.read("task_id"),
        )
        # 先获取新盘菲林模式，失败时不破坏原有状态。
        film_mode, repeat_position = start_tray(self.ctx.config.record_directory, include_repeat=True)
        try:
            exposure_gate = exposure_gate_mode.start_tray(self.ctx.config.record_directory) and not film_mode
            tray_hair_mode = hair_mode.start_tray(self.ctx.config.record_directory)
        except (OSError, ValueError):
            # 盘级模式状态读取失败时，本盘还未启动。
            try:
                end_tray(self.ctx.config.record_directory)
            except OSError:
                logger.exception("清理未启动的活动盘状态失败")
            raise
        if restarted:
            _reset_tray_blackboard(bb, self.name)
        config = self.ctx.config
        window = getattr(config.vision, "film_window", None)
        locate_positions = ()
        if not (film_mode or repeat_position) and window and window.enabled and config.vision.detector == "hair":
            locate_positions = tuple((*xy, config.scan.z) for xy in window.locate_xy)
            for index, xyz in enumerate(locate_positions, 1):
                guard_position(xyz, config.travel, f"标定框定位位 {index}")
        tray_start_at = time.time()
        start_fields: dict[str, Any] = {
            "task_id": bb.read("task_id"),
            "tray_start_at": tray_start_at,
            "film_mode": film_mode,
            "exposure_gate": exposure_gate,
            "reason": "restart_without_init" if restarted else "start",
        }
        if restarted:
            start_fields["previous_tray_id"] = previous_tray_id
        if locate_positions:
            start_fields.update(total_views=0, state=State.WAIT_LOCATE.value)
        self.ctx.events.emit("tray_start", **start_fields)
        tray_id = getattr(self.ctx.events, "tray_id", None)
        if restarted:
            self.ctx.events.emit(
                "tray_restart_without_init",
                task_id=bb.read("task_id"),
                previous_tray_id=previous_tray_id,
                tray_id=tray_id,
                tray_start_at=tray_start_at,
                film_mode=film_mode,
                reason="回 9 后直接开新盘",
            )
        tool_check_disabled = film_mode or not getattr(config.vision, "tool_check_enabled", True)
        self.ctx.events.emit("film_mode_tray", enabled=film_mode, tool_check_disabled=tool_check_disabled, tray=tray_id)
        self.ctx.events.emit("exposure_gate_tray", enabled=exposure_gate, tray=tray_id)
        self.ctx.events.emit("hair_mode_tray", mode=tray_hair_mode, tray=tray_id)

        calibration = self.ctx.calibration
        comp_path = Path(self.ctx.config.tool_calibration.directory) / 'pick_compensation.yaml'
        cycle: WorkCycle | None = None

        def fine_coord(target: tuple[float, float, float], pose: tuple[float, float, float]) -> tuple[float, float, float]:
            """按标定主点计算精定位拍照坐标。"""
            target_calibration = getattr(cycle, "film_calibration", None) if getattr(cycle, "film_mode", False) else calibration
            if target_calibration is None:
                raise GuardError("FILM-CONFIG", "菲林模式缺少平面标定", "精定位拍照坐标", "检查本盘测试模式配置。")
            xyz = fine_camera_xy(target, pose, target_calibration)
            if not repeat_position:
                guard_position(xyz, self.ctx.config.travel, "精定位拍照坐标")
            return xyz

        def z_entry(entry: Any, tool: int) -> Any:
            selected = calibration_chain.selected_pick_z(
                entry, states[tool].references, self.ctx.config.pick_accuracy.get('use_for_pick_z', False),
            )
            if selected is None:
                raise GuardError("PICK-Z-CALIBRATION", f"工具{tool}缺少当前标定链的下针 Z 标定",
                                 "挑取坐标守卫", "请做挑取精度标定。")
            return selected

        def pick_coords(target: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            """分别补偿两把工具的 XY 与下针 Z（含换针 Z_ref 跟随）并守卫行程。"""
            if getattr(self.ctx.events, "calibration_placeholder", False) and not self.ctx.config.vision.allow_placeholder_calibration:
                raise GuardError("CALIBRATION-PLACEHOLDER", "相机标定为占位值，拒绝下发挑取坐标", "挑取坐标守卫", "完成相机标定。")
            data = read(comp_path)
            used = {}
            z_sources = {}

            def compensation(tool: int, xy: tuple[float, float]) -> tuple[float, float]:
                delta = evaluate(data.get(f'tool{tool}'), xy)
                used[f'tool{tool}'] = delta
                return delta

            offsets = current_tools_offsets(self.ctx.config)
            result = []
            for tool in (1, 2):
                entry = z_entry(data.get(f'tool{tool}'), tool)
                pick_z = resolve_pick_z(entry, target[:2], offsets[tool - 1][2])
                # calculate_pick_coords 内部计算 z = pick_depth_z + offset[2]；
                # 传入 base_z = pick_z - offset[2]，使最终下发 Z = z_calib(xy) + (offset_z_now - Z_ref)。
                base_z = pick_z - offsets[tool - 1][2]
                xyz = calculate_pick_coords(
                    target, offsets, base_z,
                    self.ctx.config.travel, task_id=bb.read('task_id'), tool=tool, compensation=compensation,
                )
                result.append(xyz)
                z_sources[f'tool{tool}'] = {
                    'source': 'pick_compensation',
                    'z_type': entry['z_type'],
                    'z_mm': float(xyz[2]),
                    'z_ref': entry['z_ref'],
                }
            result_tuple = (result[0], result[1])
            if getattr(cycle, "film_mode", False):
                cycle.film_pending = {
                    'tray': cycle.tray, 'view': cycle.view_index + 1,
                    'target': getattr(cycle.current_target(), 'film_label', None), 'pickable': True,
                    'target_xy': target[:2], 'pick1_xyz': result_tuple[0], 'pick2_xyz': result_tuple[1], 'z_sources': z_sources,
                }
            self.ctx.events.emit('pick_compensation_used', task_id=bb.read('task_id'), target_xy=target[:2], compensation=used, z_sources=z_sources)
            return result_tuple

        cached_inputs = None

        @contextmanager
        def reachability_inputs(cfg):
            """按两份文件的签名复用本盘只读数据，读取和判断成功后才保留缓存。"""
            nonlocal cached_inputs
            previous, cached_inputs = cached_inputs, None
            tools_path = Path(cfg.tool_calibration.directory) / 'tools.yaml'
            try:
                # 先取签名，读取期间的原子替换会在下次判断时触发重读。
                key = (tools_path, _file_signature(comp_path), _file_signature(tools_path))
            except OSError:
                # 无法确认签名时直接读取，沿用原读取函数的异常处理。
                key = None
            if previous is not None and previous[0] == key:
                inputs = previous[1]
            else:
                inputs = read(comp_path), current_tools_offsets(cfg)
            yield inputs
            if key is not None:
                cached_inputs = key, inputs

        def reachable(target: tuple[float, float, float]) -> bool:
            # 与实际下发使用同一标定、XY 补偿与下针 Z（含 Z_ref 跟随），但不写事件或 film_pending。
            cfg = self.ctx.config
            cal = getattr(cycle, "film_calibration", None) if cycle.film_mode else calibration
            if cal is None:
                return True  # 交给原有配置错误守卫处理
            camera = fine_camera_xy(target, cycle._coarse_pose, cal)

            def inside(xyz: tuple[float, float, float]) -> bool:
                return all(math.isfinite(value) and low + margin <= value <= high - margin
                           for value, (low, high), margin in zip(xyz, cfg.travel, (0.2, 0.2, 0.0)))

            if not inside(camera):
                return False
            with reachability_inputs(cfg) as (data, offsets):
                for tool, offset in enumerate(offsets, 1):
                    entry = data.get(f'tool{tool}')
                    z = resolve_pick_z(z_entry(entry, tool), target[:2], offset[2])
                    delta = evaluate(entry, target[:2])
                    if not inside((target[0] + offset[0] + delta[0],
                                   target[1] + offset[1] + delta[1], z)):
                        return False
            return True

        def record(event: str, **fields: Any) -> None:
            fields.setdefault("task_id", bb.read("task_id"))
            fields.setdefault("request_func", bb.read("request_func"))
            fields.setdefault("xid", getattr(self.ctx.events, "xid", 0))
            self.ctx.events.emit(event, **fields)

        cycle = WorkCycle(
            self.ctx.path,
            fine_coord,
            pick_coords,
            self.ctx.config.vision,
            record=record,
            tray=tray_id or "0000",
            film_mode=film_mode,
            reachable=reachable,
            exposure_gate=exposure_gate,
            locate_positions=locate_positions,
            hair_mode=tray_hair_mode,
        )
        if film_mode:
            from nest_clear.tooloffset.session import film_calibration
            cycle.film_calibration = film_calibration(
                calibration,
                self.ctx.config.tool_offset["card_thickness_mm"],
                self.ctx.config.camera_calibration["board_thickness_mm"],
            )
            cycle.film_non_pickable = set(self.ctx.config.test_mode["non_pickable"])
            if repeat_position:
                try:
                    cycle.repeat_position = RepeatPosition(self.ctx.config, self.ctx.events, cycle.film_calibration,
                                                           cycle.tray, tray_start_at)
                except (OSError, ValueError) as exc:
                    end_tray(self.ctx.config.record_directory)
                    raise GuardError("REPEAT-POSITION-ROUND", f"无法登记重复定位轮次：{exc}", "重复定位开盘",
                                     "检查记录目录的权限和 state/repeat_position_rounds.json 后重新开盘。") from exc
        self.ctx.events.active_cycle = cycle
        bb.write("work_cycle", cycle, self.name)
        return cycle

    def perform(self) -> None:
        bb = self._blackboard
        cycle = bb.read("work_cycle")
        request_func = bb.read("request_func")
        if cycle is None:
            if request_func != 1:
                raise ProtocolViolation(State.IDLE, 1, request_func, -1)
            prev = getattr(self.ctx.events, "active_cycle", None)
            if prev is not None:
                finish_tray(self.ctx.events, bb, prev, record_directory=self.ctx.config.record_directory)
                cycle = self._create_work_cycle(bb, restarted=True, previous_tray_id=prev.tray)
            else:
                cycle = self._create_work_cycle(bb, restarted=False)
        if getattr(cycle, "film_mode", False) and getattr(cycle, "film_failure", None):
            raise GuardError("FILM-PICK-Z", getattr(cycle, "film_failure"), "菲林测试挑取坐标", "完成对应工具的工具偏移标定。")
        action = cycle.expect(request_func)
        bb.write("work_action", action, self.name)
        if action == "start":
            apply_reply(bb, cycle.start(), self.ctx)
        elif action == "picked":
            cycle.mark_done(bb.read("task_id"), getattr(self.ctx.events, "xid", 0))
            apply_reply(bb, cycle.on_picked(), self.ctx)
        elif action == "next":
            apply_reply(bb, cycle.on_next(), self.ctx)


def apply_reply(bb: Any, reply: Any, ctx: FlowContext) -> None:
    """将状态机应答映射到统一握手出口。"""
    payload = {}
    if reply.scan_xyz is not None:
        payload["scan_xyz"] = reply.scan_xyz
        bb.write("scan", reply.scan_xyz, "工作状态机")
    if reply.tool1_xyz is not None:
        payload["pick1_xyz"] = reply.tool1_xyz
        payload["pick2_xyz"] = reply.tool2_xyz
    if reply.removable_count is not None:
        payload["removable_count"] = reply.removable_count
    bb.write("reply_func", reply.func_code, "工作状态机")
    bb.write("reply_coordinates", payload, "工作状态机")
    bb.write("reply_tool", None, "工作状态机")
    bb.write("next_index", bb.read("work_cycle").view_index + 1, "工作状态机")
    if reply.event.get("warning"):
        logger.warning("视野 %s 粗拍次数超限，强制离开", reply.event.get("view_index"))
        ctx.events.emit("warning", task_id=bb.read("task_id"), reason="粗拍次数超限", scan_index=reply.event.get("view_index"))
    cycle = bb.read("work_cycle")
    progress = {"film_mode": getattr(cycle, "film_mode", False), "non_pickable_count": getattr(cycle, "film_non_pickable_count", 0),
                "failed_count": sum(a["outcome"] == "failed" for a in cycle.attempts_ledger),
                "sent_count": sum(bool(a["sent"]) for a in cycle.attempts_ledger), "state": cycle.state.value, "total_views": len(cycle.views), "tray_id": cycle.tray, "removable_count": cycle.n0, "red_count": cycle.red_count, **reply.event}
    ctx.events.emit("work_cycle", task_id=bb.read("task_id"), reply_func=reply.func_code, **progress)


class UnpackCapture(Instant):
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="记录采图元数据")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        value = bb.read("image")
        if not isinstance(value, tuple):
            return
        image, meta = value
        bb.write("image", image, self.name)
        bb.write("capture_meta", meta, self.name)
        if self.ctx.events.run_directory is None:
            stage = bb.read("work_action")
            kind = {"kind": stage} if stage == "locate" else {}
            self.ctx.events.emit("capture", task_id=bb.read("task_id"), stage=stage, **kind, **meta)


class BeginCapture(Instant):
    """在采图前建立身份，采图失败时仍能结束精定位尝试。"""
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="分配拍照身份")
        self.ctx = ctx

    def perform(self) -> None:
        if getattr(self.ctx.events, "run_directory", None) is None:
            return
        bb = self._blackboard
        sequence, capture_id = self.ctx.events.next_capture()
        bb.write("capture_sequence", sequence, self.name)
        bb.write("capture_id", capture_id, self.name)
        if bb.read("work_action") == "fine":
            bb.read("work_cycle").begin_fine(capture_id, bb.read("task_id"),
                                             bb.read("request_func"), self.ctx.events.xid)


class PlaceholderWarning(Instant):
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="检查占位标定放行")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        if bb.read("work_action") == "coarse" and self.ctx.config.vision.allow_placeholder_calibration and getattr(self.ctx.events, "calibration_placeholder", False):
            logger.warning("占位标定放行中，Task_ID=%s", bb.read("task_id"))
            self.ctx.events.emit("placeholder_calibration", task_id=bb.read("task_id"), reason="占位标定放行中，请完成相机标定。")


class FinishLocateCapture(Instant):
    """记录定位证据，再下发下一定位位或第一个粗拍位。"""

    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="处理标定框定位")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        cycle, result = bb.read("work_cycle"), bb.read("detection")
        frame = result["frame"]
        index = len(cycle.locate_frames) + 1
        pairs = [{"frames": (a + 1, b + 1), "max_corner_delta_mm": diff}
                 for (a, b), diff in result["differences"].items()]
        cycle.record("film_locate", capture_id=bb.read("capture_id"), index=index, pose=frame.camera_pose,
                     markers=len(frame.markers), inlier_markers=frame.inlier_markers, residual_px=frame.residual_px,
                     corners_xyz=result["corners_xyz"], differences=pairs, reason=frame.reason)
        self._render(bb, frame, cycle.tray, index)
        if "error" in result:
            raise result["error"]
        plan = result.get("plan")
        reply = cycle.on_locate(frame, result["calibration_token"], plan)
        if plan is not None:
            cycle.record("film_window_plan", corners_xyz=plan.corners_xyz, pick_window_xy=plan.pick_window,
                         views=cycle.views, total_views=len(cycle.views), fov_mm=plan.scan.fov_mm,
                         overlap_mm=plan.scan.overlap_mm, frame_indices=plan.frame_indices,
                         residual_px=plan.residual_px)
        apply_reply(bb, reply, self.ctx)

    def _render(self, bb, frame, tray, index):
        """按统一的归档和上位机接口保存定位叠加图。"""
        archive = getattr(self.ctx.events, "archive", None)
        pushing = getattr(self.ctx.publisher, "enabled", True)
        if not (archive or pushing):
            return
        try:
            overlay = render_film_locate(bb.read("image"), frame)
            if archive:
                archive.rendered(overlay, 0, bb.read("task_id"), bb.read("raw_path"),
                                 self.ctx.config.vision.preview_window, capture_id=bb.read("capture_id"))
            if pushing:
                self.ctx.publisher.publish("main", overlay, title=f"盘{tray} 定位标定框 第{index}拍", batch_id=tray)
        except Exception as exc:
            record_image_error(self.ctx.events, "标定框定位叠加图", exc, bb.read("task_id"))


class FinishCapture(Instant):
    """把视觉结果送入相应状态转移。"""
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="处理工作拍照")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        cycle = bb.read("work_cycle")
        detection = bb.read("detection")
        stage = bb.read("work_action")
        view = cycle.view_index
        film = getattr(cycle, "film_mode", False)
        pushing = getattr(self.ctx.publisher, "enabled", True)
        review = False
        coarse_target = cycle.current_target() if stage == "fine" else None
        if stage == "coarse":
            if film:
                cycle.film_non_pickable_count = sum(o.reason == "不可去" for o in detection["observations"])
            elif pushing:
                review = any(a["view_index"] == view and a["done"] and a["outcome"] is None
                             for a in cycle.attempts_ledger)
            reply = cycle.on_coarse(bb.read("actual"), detection["observations"], bb.read("capture_id"))
        elif stage == "fine":
            from dataclasses import replace
            result = detection["fine_result"]
            if result.status == "ok" and result.target_xyz is not None and not cycle.can_reach(result.target_xyz):
                result = replace(result, status="fine_out_of_range")
                detection["fine_result"] = result
            if result.status == "fine_out_of_range":
                for observation in detection.get("observations", []):
                    if observation.candidate is result.candidate and result.candidate is not None:
                        observation.status = "out_of_range"
            reply = cycle.on_fine(bb.read("actual"), result)
        else:
            raise ValueError(f"工作拍照处理收到未知阶段：{stage}")
        record_detection(self.ctx, bb, cycle, detection, stage, view, coarse_target)
        terminal = reply.func_code in (9, 10)
        conclusion_queued = False
        tray = str(getattr(self.ctx.events, "tray_id", None) or cycle.tray)
        conclusion = f"盘{tray} {'菲林' if film else '挑毛'} {'完成' if reply.func_code == 9 else '需换针'}"
        # 状态转移和应答不受可选画面处理的异常影响。
        archive = getattr(self.ctx.events, "archive", None)
        run_directory = getattr(self.ctx.events, "run_directory", None)
        if archive or pushing:
            info = {"capture_id": bb.read("capture_id"), "wall": "",
                    "tray": getattr(self.ctx.events, "tray_id", None), "view": view + 1,
                    "shot": bb.read("capture_shot"), "task_id": bb.read("task_id"),
                    "eligible": reply.removable_count if stage == "coarse" else None,
                    "failed": None, "um_per_px": None, "hair_mode": getattr(cycle, "hair_mode", "small")}
            foreign = detection.get("foreign") if "foreign_error" not in detection else None
            film_window = detection.get("film_window_outline")
            exposure_gate_enabled = getattr(cycle, "exposure_gate", False)
            coarse_boxes = None
            try:
                capture_meta = bb.read("capture_meta") or {}
                timestamp = capture_meta.get("pc_time_after")
                wall = datetime.fromtimestamp(timestamp).astimezone().isoformat() if timestamp is not None else ""
                scale = detection.get("um_per_px")
                if scale is None:
                    try:
                        from nest_clear.vision.geometry import scale_um_per_px
                        scale = scale_um_per_px(self.ctx.calibration, self.ctx.calibration.plane_z, bb.read("actual")[2])
                    except Exception:
                        logger.warning("无法计算画面尺度", exc_info=True)
                info.update(wall=wall,
                            eligible=reply.removable_count if stage == "coarse" else sum(o.status == "eligible" for o in detection.get("observations", [])),
                            failed=sum(o.status == "failed" for o in detection.get("observations", [])),
                            um_per_px=round(scale, 3) if scale is not None else None)
                if film:
                    import cv2
                    overlay = bb.read("image").copy()
                    if overlay.ndim == 2:
                        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
                    if stage == "fine":
                        draw_fine_view(overlay, bb.read("actual"), self.ctx.calibration,
                                       self.ctx.config.vision.fine_box_half_mm)
                    selected = detection.get("fine_result")
                    for obs in detection.get("observations", []):
                        color = FILM_COLOR_OVERRIDES.get(obs.status, COLORS.get(obs.status, COLORS["eligible"]))
                        x1, y1, x2, y2 = map(round, obs.candidate.bbox)
                        highlight = stage == "fine" and selected is not None and selected.candidate is obs.candidate and reply.func_code == 3
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255) if highlight else color, 4 if highlight else 2)
                        cv2.putText(overlay, getattr(obs, "film_label", ""), (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2)
                elif stage == "coarse":
                    selected = None
                    observations = detection["observations"]
                    if foreign is not None or any(getattr(obs, "rank_value", None) is not None for obs in observations):
                        coarse_boxes = select_coarse_boxes(observations, foreign or (), cycle.in_pick_region,
                                                           exposure_gate=exposure_gate_enabled)
                        if cycle.targets:
                            selected = cycle.targets[0]
                    image_arr = bb.read("image")
                    snapshots = {id(obs): copy(obs) for obs in (*observations, *cycle.targets)}
                    obs_snap = tuple(snapshots[id(obs)] for obs in observations)
                    targets_snap = tuple(snapshots[id(obs)] for obs in cycle.targets)
                    selected = snapshots[id(selected)] if selected is not None else None
                    ignore_regions = self.ctx.config.vision.ignore_regions_px
                    pick_region = self.ctx.config.vision.pick_region_mm
                    pose_snap = bb.read("actual")
                    cal_snap = self.ctx.calibration
                    raw_path = bb.read("raw_path")
                    task_id = bb.read("task_id")
                    scan_idx = bb.read("next_index")
                    capture_id = bb.read("capture_id") if run_directory is not None else None
                    preview_win = self.ctx.config.vision.preview_window
                    tray_label = str(info["tray"] or cycle.tray)
                    label = "复检" if review else f"粗拍 第{reply.event['coarse_shots']}拍"
                    title = f"盘{tray_label} {label}"
                    passed = reply.func_code == 9

                    def render_coarse_overlay():
                        return render(image_arr, obs_snap, selected,
                                      ignore_regions, targets_snap, info=info,
                                      pick_region=pick_region, pose=pose_snap,
                                      calibration=cal_snap, film_window=film_window,
                                      coarse_boxes=coarse_boxes, exposure_gate=exposure_gate_enabled)

                    def render_coarse_fallback():
                        return render(image_arr, [], info=info,
                                      film_window=film_window, coarse_boxes=coarse_boxes,
                                      exposure_gate=exposure_gate_enabled)

                    def on_rendered(rendered_img):
                        if terminal:
                            publish_result(self.ctx, conclusion, tray_label, passed=passed, image=rendered_img)
                        else:
                            self.ctx.publisher.publish("main", rendered_img, title=title, batch_id=tray_label)

                    def on_failed():
                        if terminal and pushing:
                            try:
                                publish_result(self.ctx, conclusion, tray_label, passed=passed)
                            except Exception as exc:
                                record_image_error(self.ctx.events, conclusion, exc, task_id)

                    image_name = f"{stage}叠加图 {raw_path}"

                    def submit_coarse_render():
                        try:
                            if archive:
                                archive.rendered_deferred(
                                    render_coarse_overlay, scan_idx, task_id, raw_path,
                                    preview_win, capture_id=capture_id,
                                    image_name=image_name, fallback_fn=render_coarse_fallback,
                                    fallback_name="粗拍信息栏", on_rendered=on_rendered if pushing else None,
                                    on_failed=on_failed if terminal and pushing else None,
                                )
                            elif pushing:
                                on_rendered(render_coarse_overlay())
                        except Exception as exc:
                            record_image_error(self.ctx.events, image_name, exc, task_id)
                            on_failed()

                    bb.write("coarse_render_submit", submit_coarse_render, self.name)
                    conclusion_queued = terminal and pushing
                else:
                    import cv2
                    import numpy as np
                    coarse_uv = None
                    if coarse_target is not None:
                        camera_xyz = (np.asarray(coarse_target.target.xyz) - (np.asarray(bb.read("actual")) + self.ctx.calibration.translation)) @ self.ctx.calibration.rotation
                        uv, _ = cv2.projectPoints(camera_xyz.reshape(1, 3), np.zeros(3), np.zeros(3), self.ctx.calibration.K, self.ctx.calibration.distortion)
                        coarse_uv = tuple(uv.reshape(2))
                    info.update(attempt_id=cycle.active_attempt["attempt_id"] if cycle.active_attempt else None,
                                tool1=None, tool2=None, not_sent_reason=detection["fine_result"].status)
                    result = detection["fine_result"]
                    foreign_display = detection.get("foreign_display", False)
                    half_mm = detection.get("fine_box_half_mm", self.ctx.config.vision.fine_box_half_mm)
                    foreign_boxes = None
                    if foreign is not None:
                        rejected = [o for o in detection["observations"] if o.reason == "not_hair"
                                    or (getattr(o, "rank_value", None) is not None and o.status == "rejected")]
                        foreign_boxes = select_coarse_boxes(rejected, foreign, cycle.in_pick_region)
                    if run_directory is not None or pushing:
                        bb.write("fine_render_data", {"image": bb.read("image"), "observations": detection.get("observations", []),
                                 "result": result, "pose": bb.read("actual"), "calibration": self.ctx.calibration,
                                 "half_mm": half_mm, "info": info,
                                 "coarse_uv": coarse_uv, "capture_id": bb.read("capture_id"),
                                 "film_window": film_window, "foreign_display": foreign_display, "foreign_boxes": foreign_boxes,
                                 "raw_path": bb.read("raw_path"), "scan": bb.read("next_index"),
                                 "preview": self.ctx.config.vision.preview_window}, self.name)
                    if archive and run_directory is None:
                        overlay = render_fine(bb.read("image"), detection.get("observations", []), result,
                                              bb.read("actual"), self.ctx.calibration, half_mm,
                                              info=info, coarse_uv=coarse_uv, film_window=film_window,
                                              foreign_display=foreign_display, foreign_boxes=foreign_boxes)
                if pushing and film:
                    tray = str(info["tray"] or cycle.tray)
                    label = f"粗拍 第{reply.event['coarse_shots']}拍" if stage == "coarse" else "精拍"
                    title = f"盘{tray} 菲林 {label}"
                    if terminal:
                        publish_result(self.ctx, conclusion, tray, passed=reply.func_code == 9, image=overlay)
                        conclusion_queued = True
                    else:
                        self.ctx.publisher.publish("main", overlay, title=title, batch_id=tray)
                if archive and (film or (stage != "coarse" and run_directory is None)):
                    archive.rendered(overlay, bb.read("next_index"), bb.read("task_id"), bb.read("raw_path"),
                                     self.ctx.config.vision.preview_window,
                                     **({"capture_id": bb.read("capture_id")} if run_directory is not None else {}))
            except Exception as exc:
                record_image_error(self.ctx.events, f"{stage}叠加图 {bb.read('raw_path')}", exc, bb.read("task_id"))
                if stage == "coarse" and archive:
                    try:
                        fallback = render(bb.read("image"), [], info=info,
                                          film_window=film_window, coarse_boxes=coarse_boxes,
                                          exposure_gate=exposure_gate_enabled)
                        archive.rendered(fallback, bb.read("next_index"), bb.read("task_id"), bb.read("raw_path"),
                                         self.ctx.config.vision.preview_window,
                                         **({"capture_id": bb.read("capture_id")} if getattr(self.ctx.events, "run_directory", None) is not None else {}))
                    except Exception as fallback_exc:
                        record_image_error(self.ctx.events, "粗拍信息栏", fallback_exc, bb.read("task_id"))
        if terminal and not conclusion_queued:
            publish_result(self.ctx, conclusion, tray, passed=reply.func_code == 9)
        apply_reply(bb, reply, self.ctx)


class FinishRepeatCapture(Instant):
    def __init__(self, ctx: FlowContext) -> None:
        super().__init__(name="处理重复定位拍照")
        self.ctx = ctx

    def perform(self) -> None:
        bb = self._blackboard
        cycle = bb.read("work_cycle")
        repeat = cycle.repeat_position
        row = None
        if bb.read("work_action") == PREPOSITION:
            reply = repeat.after_preposition(cycle)
        else:
            reply, row = repeat.after_alignment(cycle, bb)
        if row is not None:
            show_alignment(self.ctx, bb, row, final=reply.func_code == 9)
        elif reply.func_code == 9:
            publish_result(self.ctx, f"盘{cycle.tray} 菲林 完成", cycle.tray, passed=True)
        apply_reply(bb, reply, self.ctx)


def work_branch(ctx: FlowContext) -> TreeNode:
    """状态校验后按需校验到位、拍照并处理视觉结果。"""
    from autoweaver.motion_policy.nodes.control.fallback import Fallback
    def capture_nodes():
        return [
            BeginCapture(ctx),
            CallWorker(ctx.board, "camera", lambda bb: {"stage": bb.read("work_action"), "task_id": bb.read("task_id")}, "image", name="拍照"),
            UnpackCapture(ctx),
            RecordCapture(ctx.events),
        ]

    def vision_payload(bb):
        cycle, action = bb.read("work_cycle"), bb.read("work_action")
        payload = {"image": bb.read("image"), "pose": bb.read("actual"), "work_action": action,
                   "capture_id": bb.read("capture_id"), "task_id": bb.read("task_id"), "cycle": cycle}
        if action == "locate":
            return dict(payload, scan_z=ctx.config.scan.z, min_overlap_mm=ctx.config.scan.min_overlap_mm,
                        travel=ctx.config.travel)
        return dict(payload, scan=cycle.views[cycle.view_index], scan_path=cycle.views)

    def detect():
        return CallWorker(ctx.board, "vision", vision_payload, "detection", name="检测并换算目标")

    locate_capture = Sequence([
        Predicate("定位标定框", lambda bb: bb.read("work_action") == "locate"),
        CheckArrival(ctx.board, ctx.config, ctx.events),
        *capture_nodes(),
        detect(),
        FinishLocateCapture(ctx),
    ], name="到位定位标定框")
    capture = Sequence([
        Predicate("需要拍照", lambda bb: bb.read("work_action") in ("coarse", "fine")),
        CheckArrival(ctx.board, ctx.config, ctx.events),
        PlaceholderWarning(ctx),
        *capture_nodes(),
        detect(),
        FinishCapture(ctx),
    ], name="到位拍照")
    repeat_capture = Sequence([
        Predicate("重复定位拍照", lambda bb: bb.read("work_action") in (PREPOSITION, ALIGN)),
        PrepareRepeatCapture(),
        Fallback([Predicate("预位拍照", lambda bb: bb.read("work_action") == PREPOSITION),
                  RepeatArrival(ctx.board, ctx.config, ctx.events)]),
        *capture_nodes(),
        Fallback([Sequence([
            Predicate("对准位已稳定", lambda bb: (bb.read("actual_settle") or {}).get("stable", False)),
            detect(),
        ], name="识别十字中心"), Predicate("交由本次对准处理", lambda bb: True)]),
        FinishRepeatCapture(ctx),
    ], name="重复定位精拍")
    return Sequence([WorkRequest(ctx), Fallback([
        locate_capture, capture, repeat_capture,
        Predicate("无需拍照", lambda bb: bb.read("work_action") in ("start", "picked", "next")),
    ])], name="工作模式")


scan_branch = work_branch
next_branch = work_branch
