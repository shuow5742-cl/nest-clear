"""统一等待 PLC 实时坐标（40911/40913/40915）稳定后取数。"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import statistics
import time
from typing import Any

DEFAULT_FINAL_CHECK_TOL_MM = 0.10

DEFAULT_SETTLE_CONFIG: dict[str, float | int] = {
    "sample_interval_s": 0.05,
    "settle_samples": 4,
    "jitter_tol_mm": 0.02,
    "settle_timeout_s": 1.0,
}


def settle_params_from_config(config: Any = None, **overrides: Any) -> dict[str, Any]:
    """从 Config.arrival_settle（或映射）提取默认稳定读取参数并应用覆盖项。"""
    base = dict(DEFAULT_SETTLE_CONFIG)
    if config is not None:
        raw = getattr(config, "arrival_settle", config)
        if isinstance(raw, Mapping):
            for key in DEFAULT_SETTLE_CONFIG:
                if key in raw and raw[key] is not None:
                    base[key] = raw[key]
    params: dict[str, Any] = {
        "interval_s": float(base["sample_interval_s"]),
        "samples": int(base["settle_samples"]),
        "jitter_mm": float(base["jitter_tol_mm"]),
        "timeout_s": float(base["settle_timeout_s"]),
    }
    for key, value in overrides.items():
        if value is not None:
            params[key] = value
    return params


class InvalidPositionError(ValueError):
    """读数或目标无法表示有限的三轴坐标。"""


def _validate_xyz(value: Any, label: str = "实时坐标") -> tuple[float, float, float]:
    try:
        if len(value) != 3:
            raise ValueError(f"{label}无效")
        xyz = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise InvalidPositionError(f"{label}无效") from exc
    if not all(math.isfinite(v) for v in xyz):
        raise InvalidPositionError(f"{label}无效")
    return xyz


@dataclass(frozen=True)
class PositionSettleResult:
    """稳定坐标读取诊断结果。"""

    xyz: tuple[float, float, float]
    wait_s: float
    sample_count: int
    range_mm: tuple[float, float, float]
    timed_out: bool
    stable: bool
    in_tolerance: bool
    samples: tuple[tuple[float, tuple[float, float, float]], ...]

    @property
    def max_range_mm(self) -> float:
        return max(self.range_mm)

    def to_record(self) -> dict[str, Any]:
        """返回用于事件/trace/会话记录的标准诊断字段。"""
        return {
            "wait_s": round(self.wait_s, 4),
            "sample_count": self.sample_count,
            "range_mm": [round(v, 6) for v in self.range_mm],
            "max_range_mm": round(self.max_range_mm, 6),
            "timed_out": self.timed_out,
            "stable": self.stable,
            "in_tolerance": self.in_tolerance,
        }


class PositionSettler:
    """非阻塞滑动窗口实时坐标稳定判定器，供同步函数与异步行为树共用。"""

    def __init__(
        self,
        *,
        interval_s: float = DEFAULT_SETTLE_CONFIG["sample_interval_s"],
        samples: int = int(DEFAULT_SETTLE_CONFIG["settle_samples"]),
        jitter_mm: float = DEFAULT_SETTLE_CONFIG["jitter_tol_mm"],
        timeout_s: float = DEFAULT_SETTLE_CONFIG["settle_timeout_s"],
        target: Sequence[float] | None = None,
        tol_mm: float | None = None,
        axes: tuple[int, ...] = (0, 1, 2),
        max_history: int = 40,
        timeout_statistic: str = "mean",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if int(samples) < 2:
            raise ValueError("samples 须至少为 2")
        if interval_s < 0 or jitter_mm < 0 or timeout_s < 0:
            raise ValueError("稳定读取时间与容差参数不能为负")
        if target is not None and tol_mm is None:
            raise ValueError("提供 target 时必须指定 tol_mm")
        if tol_mm is not None and tol_mm < 0:
            raise ValueError("tol_mm 不能为负")
        if timeout_statistic not in ("mean", "median"):
            raise ValueError("timeout_statistic 须为 mean 或 median")
        self.interval_s = float(interval_s)
        self.window_size = int(samples)
        self.jitter_mm = float(jitter_mm)
        self.timeout_s = float(timeout_s)
        self.target = _validate_xyz(target, "目标坐标") if target is not None else None
        self.tol_mm = float(tol_mm) if tol_mm is not None else None
        self.axes = tuple(axes)
        self.max_history = max(int(max_history), self.window_size)
        self.timeout_statistic = timeout_statistic
        self.clock = clock

        self.started: float = 0.0
        self.last_read: float | None = None
        self.next_read: float = 0.0
        self.samples: list[tuple[float, tuple[float, float, float]]] = []
        self.total_samples: int = 0
        self.result: PositionSettleResult | None = None
        self.start()

    @property
    def deadline(self) -> float:
        return self.started + self.timeout_s

    def start(self, now: float | None = None) -> None:
        t = self.clock() if now is None else float(now)
        self.started = t
        self.last_read = None
        self.next_read = t
        self.samples = []
        self.total_samples = 0
        self.result = None

    def ready_to_sample(self, now: float | None = None) -> bool:
        if self.result is not None:
            return False
        t = self.clock() if now is None else float(now)
        return t >= self.next_read

    def _evaluate(self, now: float) -> tuple[tuple[float, float, float], tuple[float, float, float], bool, bool]:
        window = self.samples[-self.window_size:]
        range_mm = tuple(
            max(p[i] for _, p in window) - min(p[i] for _, p in window)
            for i in range(3)
        )
        mean = tuple(
            sum(p[i] for _, p in window) / len(window)
            for i in range(3)
        )
        stable = len(window) >= self.window_size and all(
            range_mm[i] <= self.jitter_mm + 1e-12 for i in self.axes
        )
        in_tol = (
            self.target is None
            or self.tol_mm is None
            or all(abs(mean[i] - self.target[i]) <= self.tol_mm + 1e-9 for i in self.axes)
        )
        return mean, range_mm, stable, in_tol

    def _finalize(self, now: float) -> PositionSettleResult:
        mean, range_mm, stable, in_tol = self._evaluate(now)
        timed_out = not (stable and in_tol)
        xyz = mean
        if timed_out and self.timeout_statistic == "median":
            window = self.samples[-self.window_size:]
            xyz = tuple(
                float(statistics.median(p[i] for _, p in window))
                for i in range(3)
            )
        res = PositionSettleResult(
            xyz=xyz,
            wait_s=max(0.0, now - self.started),
            sample_count=self.total_samples,
            range_mm=range_mm,
            timed_out=timed_out,
            stable=stable,
            in_tolerance=in_tol,
            samples=tuple(self.samples),
        )
        self.result = res
        return res

    def check_timeout(self, now: float | None = None) -> PositionSettleResult | None:
        if self.result is not None:
            return self.result
        t = self.clock() if now is None else float(now)
        if self.samples and t >= self.deadline:
            return self._finalize(t)
        return None

    def add_sample(self, value: Any, now: float | None = None) -> PositionSettleResult | None:
        if self.result is not None:
            return self.result
        xyz = _validate_xyz(value)
        t = self.clock() if now is None else float(now)
        self.samples.append((max(0.0, t - self.started), xyz))
        if len(self.samples) > self.max_history:
            self.samples = self.samples[-self.max_history:]
        self.total_samples += 1
        self.last_read = t
        self.next_read = t + self.interval_s
        _, _, stable, in_tol = self._evaluate(t)
        if (stable and in_tol) or t >= self.deadline:
            return self._finalize(t)
        return None


def _make_reader(io: Any, contract: Mapping[str, Any] | None) -> Callable[[], Any]:
    if callable(io):
        return io
    if hasattr(io, "read_real32_block"):
        resolved = contract if contract is not None else getattr(io, "contract", None)
        if resolved is None:
            raise ValueError("读取实时坐标需要提供包含 actual_x 的 contract")
        address = resolved["actual_x"].address
        return lambda: io.read_real32_block(address, 3)
    if hasattr(io, "execute"):
        return lambda: io.execute({"operation": "actual"})
    raise TypeError(f"不支持的 PLC 读取对象：{type(io).__name__}")


def check_final_position(
    actual: Sequence[float],
    expected: Sequence[float],
    tol_mm: float = DEFAULT_FINAL_CHECK_TOL_MM,
) -> tuple[bool, tuple[float, float, float]]:
    """逐轴比较 130 实测实时坐标与记录最终位置，返回 (是否通过, 各轴绝对差)。"""
    act = _validate_xyz(actual, "130 实测坐标")
    exp = _validate_xyz(expected, "记录最终位置")
    diffs = tuple(abs(a - b) for a, b in zip(act, exp))
    ok = all(d <= float(tol_mm) + 1e-9 for d in diffs)
    return ok, diffs


def format_settle_diagnostic(res: PositionSettleResult | Mapping[str, Any] | None) -> str:
    """将稳定读取诊断格式化为可读文本（等待时长、极差、是否超时）。"""
    if res is None:
        return "无稳定读取诊断"
    rec = res.to_record() if isinstance(res, PositionSettleResult) else res
    wait_s = float(rec.get("wait_s", 0.0))
    rng = rec.get("range_mm")
    if isinstance(rng, (list, tuple)) and len(rng) == 3:
        rng_text = f"({float(rng[0]):.4f}, {float(rng[1]):.4f}, {float(rng[2]):.4f}) mm"
    else:
        rng_text = f"{float(rec.get('max_range_mm', 0.0)):.4f} mm"
    timed_out = "是" if rec.get("timed_out") else "否"
    return f"等待 {wait_s:.3f}s，极差 {rng_text}，超时={timed_out}"


def read_stable_position(
    io: Any,
    contract: Mapping[str, Any] | None = None,
    *,
    interval_s: float | None = None,
    samples: int | None = None,
    jitter_mm: float | None = None,
    timeout_s: float | None = None,
    target: Sequence[float] | None = None,
    tol_mm: float | None = None,
    axes: tuple[int, ...] = (0, 1, 2),
    timeout_statistic: str = "mean",
    config: Any = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
    stop_event: Any = None,
    started: float | None = None,
) -> tuple[tuple[float, float, float], PositionSettleResult]:
    """同步读取 PLC 实时坐标，等读数在滑动窗口内稳定（及满足目标偏差）后返回 (xyz, 诊断)。"""
    params = settle_params_from_config(
        config,
        interval_s=interval_s,
        samples=samples,
        jitter_mm=jitter_mm,
        timeout_s=timeout_s,
    )
    reader = _make_reader(io, contract)
    settler = PositionSettler(
        interval_s=params["interval_s"],
        samples=params["samples"],
        jitter_mm=params["jitter_mm"],
        timeout_s=params["timeout_s"],
        target=target,
        tol_mm=tol_mm,
        axes=axes,
        timeout_statistic=timeout_statistic,
        clock=clock,
    )
    if started is not None:
        settler.start(started)
    while True:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("会话已结束")
        raw = reader()
        res = settler.add_sample(raw, now=clock())
        if res is not None:
            return res.xyz, res
        now = clock()
        wait = min(max(0.0, settler.next_read - now), max(0.0, settler.deadline - now))
        if wait > 0:
            if stop_event is not None:
                stop_event.wait(wait)
                if stop_event.is_set():
                    raise RuntimeError("会话已结束")
            else:
                sleep(wait)
        res = settler.check_timeout(now=clock())
        if res is not None:
            return res.xyz, res
