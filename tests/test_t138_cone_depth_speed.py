"""T138：标定尖下针标定（cone depth，功能码 90）提速与结果一致性单元测试。"""
from __future__ import annotations

from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.flow.modes import Mode
from nest_clear.flow.tool_offset import finish
from nest_clear.tooloffset.cone_depth import ConeDepthConfig, measure_cone_focus_frames
from nest_clear.tooloffset.ref_tip_top_rings import (
    RefTipTopRingsConfig,
    RefTipTopRingsDetector,
    _extract_ring_points_vectorized,
)
from nest_clear.workers.tooloffset import ToolOffsetWorker, _BoundedAsyncImageIO


def _make_synthetic_cone_bgr(
    width: int = 800,
    height: int = 700,
    center: tuple[float, float] = (410.3, 355.7),
    seed: int = 0,
) -> np.ndarray:
    """生成带同心车削纹的合成 BGR 标定锥图像，用于快速单元测试。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = center
    r = np.hypot(xx - cx, yy - cy)
    # 暗背景 + 亮锥面 + 同心正弦车削纹
    cone = r <= 105.0
    img = np.full((height, width), 18.0, dtype=np.float32)
    rings = 120.0 + 38.0 * np.sin(2.0 * np.pi * r / 11.5)
    img[cone] = rings[cone]
    # 小平台亮斑
    img += 30.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 3.0**2))
    img += rng.normal(0.0, 1.0, size=img.shape).astype(np.float32)
    g = np.clip(img, 0, 240).astype(np.uint8)
    return cv2.merge([g, g, g])


def _make_worker_ctx(tmp_path: Path):
    run_dir = tmp_path / "run_t138"
    run_dir.mkdir(parents=True, exist_ok=True)
    emitted = []
    events = SimpleNamespace(
        directory=tmp_path,
        run_directory=run_dir,
        emit=lambda name, **kw: emitted.append((name, kw)),
        clock=lambda: SimpleNamespace(isoformat=lambda: "2026-12-01T22:00:00-08:00"),
        emitted=emitted,
    )
    tool_offset_cfg = {
        "ref_tip_top": {
            "backend": "rings",
            "rings_min_count": 4,
            "dark_window": True,
            "dark_surround_ratio": 0.65,
            "flat_top_clamp_px": None,
        },
        "triangulation": {
            "frames_per_shot": 5,
            "frame_outlier_px": 10.0,
            "center_margin_frac": 0.1,
            "search_half_px": 300,
        },
        "cone_depth": {
            "roi_radius_px": 60,
            "track_search_px": 80,
            "saturation_level": 250,
            "frames_per_step": 3,
        },
    }
    config = SimpleNamespace(tool_offset=tool_offset_cfg, record_directory=tmp_path)
    calibration = SimpleNamespace(K=np.eye(3, dtype=float))
    return SimpleNamespace(events=events, config=config, calibration=calibration)


def test_extract_ring_points_vectorized_bit_exact():
    """向量化峰值提取与原标量循环结果逐位一致。"""
    rng = np.random.default_rng(42)
    n_r, n_a = 160, 180
    polar = rng.normal(0.0, 0.5, size=(n_r, n_a)).astype(np.float32)
    polar_sm = rng.uniform(0.0, 120.0, size=(n_r, n_a)).astype(np.float32)
    rs = np.arange(8.0, 8.0 + 0.5 * n_r, 0.5, dtype=np.float32)
    ths = np.linspace(0.0, 2.0 * np.pi, n_a, endpoint=False, dtype=np.float32)
    ct, st = np.cos(ths), np.sin(ths)
    tx, ty, bx, by, e1, e2, r_base = 189.4, 192.1, 194.2, 187.8, 0.03, -0.02, 92.5

    for sign in (1.0, -1.0):
        for pk in (12, 45, 110):
            half_b = 4
            lo = max(0, pk - half_b)
            hi = min(len(rs), pk + half_b + 1)
            ref_px, ref_py = [], []
            for a_i in range(len(ths)):
                if polar_sm[pk, a_i] < 20.0:
                    continue
                seg = sign * polar[lo:hi, a_i]
                j = int(np.argmax(seg))
                if 0 < j < len(seg) - 1 and seg[j] > 0.06:
                    denom = 2.0 * (seg[j - 1] - 2.0 * seg[j] + seg[j + 1])
                    dr = float(np.clip((seg[j - 1] - seg[j + 1]) / denom, -0.5, 0.5)) if abs(denom) > 1e-6 else 0.0
                    r_sub = float(rs[lo + j]) + dr * 0.5
                    s_sub = r_sub / r_base
                    px_pt = (1.0 - s_sub) * tx + s_sub * bx + r_sub * ((1.0 - e1) * float(ct[a_i]) - e2 * float(st[a_i]))
                    py_pt = (1.0 - s_sub) * ty + s_sub * by + r_sub * (-e2 * float(ct[a_i]) + (1.0 + e1) * float(st[a_i]))
                    ref_px.append(px_pt)
                    ref_py.append(py_pt)

            vec_px, vec_py = _extract_ring_points_vectorized(
                polar, polar_sm, rs, ct, st, pk, half_b, sign, tx, ty, bx, by, e1, e2, r_base,
            )
            assert np.array_equal(vec_px, np.asarray(ref_px, dtype=np.float64))
            assert np.array_equal(vec_py, np.asarray(ref_py, dtype=np.float64))


def test_bounded_async_io_drop_failure_and_flush(tmp_path: Path):
    """验证有界异步写盘：队列满明确记录丢弃数、写盘失败不抛异常、flush 等待全部落盘。"""
    gate = threading.Event()
    io = _BoundedAsyncImageIO(max_workers=1, max_pending=2)
    try:
        assert io.submit_fn(lambda: gate.wait(timeout=5.0), label="block-1")
        assert io.submit_fn(lambda: gate.wait(timeout=5.0), label="block-2")
        # 队列已满，第 3 个应被丢弃而非阻塞
        assert not io.submit_fn(lambda: None, label="overflow-3")
        gate.set()
        stats = io.flush(timeout=5.0)
        assert stats["dropped"] == 1
        assert stats["written"] == 2
        assert stats["failed"] == 0
        assert stats["pending"] == 0

        # 写盘失败不影响调用方，只记 failed
        def _boom():
            raise OSError("simulated disk full")

        assert io.submit_fn(_boom, label="fail-task")
        out_png = tmp_path / "ok.png"
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        assert io.submit_imwrite(out_png, img)
        stats = io.flush(timeout=5.0)
        assert stats["failed"] == 1
        assert stats["written"] == 3
        assert out_png.is_file()
        loaded = cv2.imread(str(out_png), cv2.IMREAD_UNCHANGED)
        assert loaded is not None and np.array_equal(loaded, img)
    finally:
        io.close()


def test_triangulate_and_focus_shot_consistency_and_async_files(tmp_path: Path):
    """验证 triangulate_shot 多帧并行顺序一致、cone_focus_shot 指标逐位一致且异步文件全部落盘。"""
    ctx = _make_worker_ctx(tmp_path)
    worker = ToolOffsetWorker()
    try:
        tri_frames = [_make_synthetic_cone_bgr(center=(410.3 + 0.1 * i, 355.7 - 0.05 * i), seed=i) for i in range(5)]
        tri_out = worker.execute({
            "operation": "triangulate_shot",
            "subdir": "conedepth",
            "frames": [(im, {}) for im in tri_frames],
            "shot_index": 1,
            "attempt": 1,
            "context": ctx,
            "session": {"directory": "sess_t138"},
            "task_id": 1001,
        })
        assert tri_out["ok"]
        assert tri_out["frame_count"] == 5
        assert [f["frame"] for f in tri_out["frames"]] == [1, 2, 3, 4, 5]

        # 与串行检测逐帧比对（顺序与数值完全一致）
        det = ToolOffsetWorker._make_ref_tip_top_detector(ctx.config.tool_offset["ref_tip_top"])
        h0, w0 = tri_frames[0].shape[:2]
        for idx, im in enumerate(tri_frames):
            ref = det.detect(im, roi=(0, 0, w0, h0))
            assert tri_out["frames"][idx]["uv"] == ref.point_uv
            assert tri_out["frames"][idx]["ring_count"] == ref.ring_count
            assert tri_out["frames"][idx]["extrap_rms_px"] == ref.extrap_rms_px

        # cone_focus_shot 与直接 measure_cone_focus_frames 逐位一致
        focus_frames = [_make_synthetic_cone_bgr(center=(410.3, 355.7), seed=10 + i) for i in range(3)]
        init_uv = tri_out["frames"][0]["uv"]
        focus_out = worker.execute({
            "operation": "cone_focus_shot",
            "frames": [(im, {}) for im in focus_frames],
            "center_uv": init_uv,
            "z_actual": -41.0,
            "step_index": 1,
            "pass_name": "search",
            "context": ctx,
            "session": {"directory": "sess_t138"},
            "task_id": 1001,
        })

        # 独立串行复算跟踪与清晰度指标
        cd_cfg = ConeDepthConfig.from_mapping(ctx.config.tool_offset["cone_depth"])
        cur = init_uv
        ref_centers = []
        for im in focus_frames:
            tr = ToolOffsetWorker._track_cone_tip(det, im, cur, cd_cfg.track_search_px, rings=True)
            if tr is not None:
                cur = tr
            ref_centers.append(cur)
        ref_metrics = measure_cone_focus_frames(
            focus_frames, ref_centers, radius_px=cd_cfg.roi_radius_px, saturation_level=cd_cfg.saturation_level,
        )
        assert focus_out["roi_center_uv"] == cur
        assert focus_out["metrics"] == ref_metrics

        stats = worker.flush_io(timeout=15.0)
        assert stats["dropped"] == 0
        assert stats["failed"] == 0

        out_dir = ctx.events.run_directory / "conedepth" / "sess_t138"
        for i in range(1, 6):
            assert (out_dir / f"tri_s01_f{i}_raw.png").is_file()
        assert (out_dir / "tri_s01_ovl.png").is_file()
        for i in range(1, 4):
            assert (out_dir / f"focus_search_s001_f{i}_raw.png").is_file()
        assert (out_dir / "focus_search_s001_ovl.png").is_file()
    finally:
        worker.close()


def test_finish_flushes_async_io_and_records_warnings(tmp_path: Path):
    """验证会话结束/失败/中断出口 finish() 会等待后台写盘并在有丢弃时记录告警事件。"""
    ctx = _make_worker_ctx(tmp_path)
    flushed = {"called": False}

    def _fake_flush():
        flushed["called"] = True
        return {"submitted": 5, "written": 4, "dropped": 1, "failed": 0, "pending": 0}

    ctx.events.flush_tooloffset_io = _fake_flush

    store = {
        "mode": Mode.TOOL_OFFSET,
        "tooloffset_session": {
            "directory": "sess_abort",
            "cone_depth_mode": True,
            "start_time": "2026-12-01T22:00:00-08:00",
            "shots": 1,
        },
    }

    class _BB:
        def read(self, key, default=None):
            return store.get(key, default)

        def write(self, key, value, _owner=""):
            store[key] = value

    finish(ctx, _BB(), "aborted", "test abort")
    assert flushed["called"] is True
    io_warnings = [kw for name, kw in ctx.events.emitted if name == "tooloffset_io_warning"]
    assert len(io_warnings) == 1
    assert io_warnings[0]["dropped"] == 1
    assert io_warnings[0]["outcome"] == "aborted"
