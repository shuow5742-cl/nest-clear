"""从盘内事件维护可恢复的摘要。"""

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

from nest_clear.paths import daily_file
from .events import EventRecorder


@dataclass(frozen=True)
class _TrayIndex:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    offset: int
    number: int


class TraySummary:
    """每次业务事件后保存检查点，异常退出后可补写中断摘要。"""

    def __init__(self, events: EventRecorder) -> None:
        """恢复未完成盘，随后等待首个请求再创建新盘。"""
        self.events = events
        self.checkpoint = events.directory / "tray_active.json"
        self.data: dict[str, Any] | None = None
        self._tray_index: dict[Path, _TrayIndex] = {}
        if self.checkpoint.exists():
            try:
                self.data = json.loads(self.checkpoint.read_text(encoding="utf-8"))
                self.finish("interrupted", self.data.get("last_ts", self.data["start_time"]), None)
            except (OSError, ValueError, KeyError) as exc:
                import logging

                logging.getLogger("nest_clear.record.summary").warning("恢复中断盘失败：%s", exc)
        events.before_emit = self.before
        events.listener = self.observe

    def start(self, row: dict[str, Any]) -> None:
        """按当天已有摘要和事件分配盘号。"""
        day = row["ts"][:10]
        day_date = datetime.fromisoformat(row["ts"]).date()
        paths = [daily_file(self.events.directory, "events.jsonl", day_date)]
        paths += list((self.events.directory / day).glob("*/events.jsonl"))
        number = 0
        index = {}
        own_events = self.events.run_directory / "events.jsonl" if self.events.run_directory else None
        for path in paths:
            try:
                with path.open("rb") as file:
                    state = os.fstat(file.fileno())
                    previous = self._tray_index.get(path)
                    offset = highest = 0
                    if previous and (previous.device, previous.inode) == (state.st_dev, state.st_ino):
                        if (previous.size, previous.mtime_ns, previous.ctime_ns) == (
                            state.st_size, state.st_mtime_ns, state.st_ctime_ns
                        ):
                            if previous.offset == previous.size:
                                index[path] = previous
                                number = max(number, previous.number)
                                continue
                            offset, highest = previous.offset, previous.number
                        elif path == own_events and previous.size < state.st_size:
                            # 本进程的运行日志通过 O_APPEND 追加，旧内容不会重写。
                            offset, highest = previous.offset, previous.number
                    file.seek(offset)
                    rows = file.read(state.st_size - offset)
            except FileNotFoundError:
                continue
            end_of_rows = rows.rfind(b"\n") + 1
            for line in rows[:end_of_rows].splitlines():
                highest = max(highest, self._tray_number(line, day))
            index[path] = _TrayIndex(state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns,
                                     offset + end_of_rows, highest)
            # 兼容末行没有换行符的已有日志。下次仍从这行开头读取。
            number = max(number, highest, self._tray_number(rows[end_of_rows:], day))
        self._tray_index = index
        tray_id = f"{day}_{number + 1:04d}"
        self.events.tray_id = tray_id
        self.data = {
            "tray_id": tray_id,
            "start_time": row["ts"],
            "start_mono": row["mono"],
            "scans": 0,
            "targets": 0,
            "eligible": 0, "success": 0, "failed": 0, "pending": 0, "not_sent": 0,
            "rejections": {}, "detection_ms": 0.0,
            "picks": 0,
            "coarse_shots": 0, "fine_shots": 0, "fine_failures": {},
            "errors_999": 0,
            "reasons_999": {},
            "pause_count": 0,
            "pause_s": 0.0,
            "pause_start": None,
            "last_error": "",
            "images_dropped": 0,
        }

    @staticmethod
    def _tray_number(line: bytes, day: str) -> int:
        if line:
            try:
                tray = json.loads(line).get("tray_id")
                if tray and tray.startswith(day + "_"):
                    return int(tray.rsplit("_", 1)[1])
            except (ValueError, AttributeError):
                pass
        return 0

    def before(self, row: dict[str, Any]) -> None:
        """在首个请求或新盘开始写入前分配盘号。"""
        if row["event"] in ("request", "tray_start") and self.data is None:
            self.start(row)

    def observe(self, row: dict[str, Any]) -> None:
        """消费握手、检测及暂停事件，完成时落一行摘要。"""
        event = row["event"]
        if event in ("request", "tray_start") and self.data is None:
            self.start(row)
        if self.data is None:
            return
        d = self.data
        if event.startswith("image_") or (event == "error" and row.get("operation") == "image"):
            if row["tray_id"] != d["tray_id"]:
                return
        d["last_mono"] = row["mono"]
        d["last_ts"] = row["ts"]
        if event == "detection":
            for key in ("covered_count", "hard_count"):
                if key in row:
                    d[key] = d.get(key, 0) + row[key]
            d["out_of_range"] = d.get("out_of_range", 0) + row.get("status_counts", {}).get("out_of_range", 0)
            d["other_view"] = d.get("other_view", 0) + row.get("other_view_count", 0)
            d["scans"] += 1
            d["targets"] += row["count"]
            d["eligible"] = d.get("eligible", 0) + row.get("eligible_count", 0)
            d["detection_ms"] = d.get("detection_ms", 0) + (row.get("elapsed_ms") or 0)
            for reason, count in row.get("rejections", {}).items():
                reasons = d.setdefault("rejections", {})
                reasons[reason] = reasons.get(reason, 0) + count
        elif event == "pick_result":
            key = row.get("outcome")
            if key in ("success", "failed", "pending", "not_sent"):
                outcomes = d.setdefault("outcome_by_attempt", {})
                attempt_id = row.get("attempt_id")
                previous = outcomes.get(attempt_id) if attempt_id else None
                if previous in ("success", "failed", "pending", "not_sent"):
                    d[previous] = max(0, d.get(previous, 0) - 1)
                d[key] = d.get(key, 0) + 1
                if attempt_id:
                    outcomes[attempt_id] = key
        elif event == "image_dropped":
            d["images_dropped"] = d.get("images_dropped", 0) + 1
        elif event == "reply_sent":
            d["picks"] = (d.get("picks") if isinstance(d.get("picks"), int) else 0) + 1
        elif event in ("error", "fault_latch_rejected"):
            d["last_error"] = row.get("reason", "未知")
        elif event == "work_cycle" and row.get("type") == "coarse":
            d["coarse_shots"] = d.get("coarse_shots", 0) + 1
        elif event == "film_locate":
            d["locate_shots"] = d.get("locate_shots", 0) + 1
        elif event == "film_window_plan":
            d["planned_views"] = row["total_views"]
        elif event == "work_cycle" and row.get("type") == "fine":
            d["fine_shots"] = d.get("fine_shots", 0) + 1
            if row.get("reason") not in ("ok", "fine_covered", "fine_hard"):
                reasons = d.setdefault("fine_failures", {})
                reason = row.get("reason", "未知")
                reasons[reason] = reasons.get(reason, 0) + 1
        elif event == "reply" and row.get("func") == 999:
            d["errors_999"] += 1
            reason = row.get("reason") or d["last_error"] or row.get("what") or "未知"
            d["reasons_999"][reason] = d["reasons_999"].get(reason, 0) + 1
        elif event == "device_pause_begin":
            d["pause_count"] += 1
            d["pause_start"] = row["mono"]
        elif event == "device_pause_end" and d["pause_start"] is not None:
            d["pause_s"] += max(0, row["mono"] - d["pause_start"])
            d["pause_start"] = None
        if event == "tray_end":
            self.finish("normal", row["ts"], row["mono"])
        else:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temp = self.checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, self.checkpoint)

    def finish(self, status: str, timestamp: str, mono: float | None) -> None:
        """写入结束摘要；恢复时使用最近一次检查点避免跨进程单调时钟误算。"""
        if self.data is None:
            return
        d = self.data
        end_mono = mono if mono is not None else d.get("last_mono", d["start_mono"])
        pause = d["pause_s"]
        if d["pause_start"] is not None:
            pause += max(0, end_mono - d["pause_start"])
        duration = max(0, end_mono - d["start_mono"])
        row = {
            **d,
            "end_time": timestamp,
            "status": status,
            "pause_s": pause,
            "duration_s": duration,
            "net_s": max(0, duration - pause),
        }
        path = (self.events.run_directory / "summary.jsonl" if self.events.run_directory else daily_file(
            self.events.directory, "summary.jsonl", datetime.fromisoformat(d["start_time"]).date()
        ))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.checkpoint.unlink(missing_ok=True)
        self.events.tray_id = None
        self.data = None


def write_tooltip_summary(events: EventRecorder, session: dict[str, Any], result: str,
                          reason: str | None = None) -> None:
    """按会话结束日期追加对刀摘要，与日报的日期保持一致。"""
    now = events.clock()
    # push_result_views 是待推上位机的结果图（ndarray），不进摘要（T181 缓存，12-05 现场摘要写入失败）。
    record = {key: value for key, value in session.items() if key != "push_result_views"}
    row = {**record, "end_time": now.isoformat(), "result": result, "reason": reason}
    path = (events.run_directory / "tooltip_summary.jsonl" if events.run_directory else
            daily_file(events.directory, "tooltip_summary.jsonl", now.date()))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError):
        import logging
        logging.getLogger("nest_clear.record.summary").exception("对刀摘要写入失败")
