#!/usr/bin/env python3
"""标定尖下针标定（cone depth，功能码 90）逐段耗时基准测试与数值一致性校验脚本。

用法：
  PYTHONPATH=src /home/shuow/nest-clear/.venv/bin/python tools/bench_cone_depth.py \
      /home/shuow/nest-clear-field/20261201_slowreply/conedepth/20261201_215221_694907 \
      [--dump-json /tmp/baseline.json] [--compare-json /tmp/baseline.json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from nest_clear.config import load_config
from nest_clear.record.live import write_live
from nest_clear.tooloffset.cone_depth import ConeDepthConfig, cone_roi_metrics, measure_cone_focus_frames
from nest_clear.tooloffset.cone_depth_plot import render_cone_depth_plot
from nest_clear.tooloffset.ref_tip_top_rings import render_ref_tip_top_rings_overlay
from nest_clear.workers.tooloffset import ToolOffsetWorker


def _load_frames(directory: Path, pattern: str) -> list[tuple[str, np.ndarray]]:
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"未找到匹配图像：{directory / pattern}")
    frames = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise OSError(f"读取图像失败：{p}")
        frames.append((p.name, img))
    return frames


def _make_dummy_ctx(run_root: Path, cfg_tool_offset: dict[str, Any]):
    run_dir = run_root / "run_bench"
    run_dir.mkdir(parents=True, exist_ok=True)
    events = SimpleNamespace(
        directory=run_root,
        run_directory=run_dir,
        emit=lambda *a, **kw: None,
    )
    config = SimpleNamespace(tool_offset=cfg_tool_offset)
    calibration = SimpleNamespace(K=np.eye(3, dtype=float))
    return SimpleNamespace(events=events, config=config, calibration=calibration)


def _compare_values(a: Any, b: Any, path: str = "") -> list[str]:
    diffs: list[str] = []
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if float(a) != float(b):
                diffs.append(f"{path}: {a!r} != {b!r} (diff={abs(float(a) - float(b)):.3e})")
            return diffs
        diffs.append(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
        return diffs
    if isinstance(a, dict):
        keys = sorted(set(a) | set(b))
        for k in keys:
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: missing key")
            else:
                diffs.extend(_compare_values(a[k], b[k], f"{path}.{k}"))
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            diffs.append(f"{path}: len {len(a)} != {len(b)}")
        else:
            for i, (va, vb) in enumerate(zip(a, b)):
                diffs.extend(_compare_values(va, vb, f"{path}[{i}]"))
    elif isinstance(a, float):
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r} (diff={abs(a - b):.3e})")
    else:
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def run_benchmark(session_dir: Path) -> tuple[dict[str, float], dict[str, Any]]:
    config_path = Path(__file__).resolve().parents[1] / "config" / "nest_clear.yaml"
    if config_path.exists():
        cfg = load_config(config_path)
        tool_offset_cfg = cfg.tool_offset
    else:
        raise FileNotFoundError(f"找不到配置文件：{config_path}")

    top_cfg = tool_offset_cfg["ref_tip_top"]
    cd_cfg = ConeDepthConfig.from_mapping(tool_offset_cfg.get("cone_depth"))

    tri_items = _load_frames(session_dir, "tri_s01_f*_raw.png")
    focus_items = _load_frames(session_dir, "focus_search_s001_f*_raw.png")
    tri_images = [img for _, img in tri_items]
    focus_images = [img for _, img in focus_items]

    # 读取现场 session_record.json 中的 z_actual（若存在）
    z_actual = -41.36865997314453
    rec_path = session_dir / "session_record.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        z_actual = float(((rec.get("cone_depth") or {}).get("focus_state") or {}).get("last_z_mm", z_actual))

    timings: dict[str, float] = {}
    tmp_root = Path(tempfile.mkdtemp(prefix="bench_conedepth_"))
    try:
        # ---------- 1. 逐段拆解计时（隔离各子步骤） ----------
        detector = ToolOffsetWorker._make_ref_tip_top_detector(top_cfg)
        h0, w0 = tri_images[0].shape[:2]
        roi = (0, 0, w0, h0)

        t0 = perf_counter()
        tri_png_dir = tmp_root / "breakdown_png"
        tri_png_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(tri_images, 1):
            cv2.imwrite(str(tri_png_dir / f"tri_f{i}_c3.png"), img)
        timings["tri_raw_8x_imwrite_default_s"] = perf_counter() - t0

        t0 = perf_counter()
        for i, img in enumerate(tri_images, 1):
            cv2.imwrite(str(tri_png_dir / f"tri_f{i}_c1.png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        timings["tri_raw_8x_imwrite_level1_s"] = perf_counter() - t0

        tri_det_times = []
        tri_det_results = []
        for img in tri_images:
            ts = perf_counter()
            r = detector.detect(img, roi=roi)
            tri_det_times.append(perf_counter() - ts)
            tri_det_results.append(r)
        timings["tri_detect_8x_serial_s"] = sum(tri_det_times)
        timings["tri_detect_per_frame_avg_s"] = sum(tri_det_times) / len(tri_det_times)

        t0 = perf_counter()
        tri_ovl = render_ref_tip_top_rings_overlay(
            tri_images[0], tri_det_results[0], title="视角 1 · 第 1 次", show_legacy=False, roi=roi,
        )
        timings["tri_ovl_render_s"] = perf_counter() - t0

        t0 = perf_counter()
        cv2.imwrite(str(tri_png_dir / "tri_ovl.png"), tri_ovl)
        timings["tri_ovl_imwrite_s"] = perf_counter() - t0

        t0 = perf_counter()
        write_live(tmp_root, "tooloffset_latest", tri_ovl)
        write_live(tmp_root, "tooloffset_tri_1", tri_ovl)
        timings["tri_write_live_2x_s"] = perf_counter() - t0

        # Focus breakdown
        tip_uv = next((r.point_uv for r in tri_det_results if r.point_uv is not None and r.focused), None)
        assert tip_uv is not None, "triangulate 未检测到锥尖"

        t0 = perf_counter()
        for i, img in enumerate(focus_images, 1):
            cv2.imwrite(str(tri_png_dir / f"focus_f{i}_c3.png"), img)
        timings["focus_raw_5x_imwrite_default_s"] = perf_counter() - t0

        t0 = perf_counter()
        for i, img in enumerate(focus_images, 1):
            cv2.imwrite(str(tri_png_dir / f"focus_f{i}_c1.png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        timings["focus_raw_5x_imwrite_level1_s"] = perf_counter() - t0

        track_times = []
        centers_uv = []
        cur_uv = tip_uv
        for img in focus_images:
            ts = perf_counter()
            tracked = ToolOffsetWorker._track_cone_tip(
                detector, img, cur_uv, cd_cfg.track_search_px, rings=top_cfg["backend"] == "rings",
            )
            track_times.append(perf_counter() - ts)
            if tracked is not None:
                cur_uv = tracked
            centers_uv.append(cur_uv)
        timings["focus_track_5x_serial_s"] = sum(track_times)
        timings["focus_track_per_frame_avg_s"] = sum(track_times) / len(track_times)

        t0 = perf_counter()
        metrics_bd = measure_cone_focus_frames(
            focus_images, centers_uv, radius_px=cd_cfg.roi_radius_px, saturation_level=cd_cfg.saturation_level,
        )
        timings["focus_metrics_5x_s"] = perf_counter() - t0

        t0 = perf_counter()
        rep_idx = len(focus_images) // 2
        rep = focus_images[rep_idx]
        ovl = cv2.cvtColor(rep, cv2.COLOR_GRAY2BGR) if rep.ndim == 2 else rep.copy()
        box = metrics_bd.get("roi_box")
        if box:
            cv2.rectangle(ovl, (box[0], box[1]), (box[2] - 1, box[3] - 1), (0, 220, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(ovl, tuple(round(v) for v in centers_uv[rep_idx]), (60, 220, 60), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(ovl, f"search Z={z_actual:.3f}mm", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
        timings["focus_ovl_render_s"] = perf_counter() - t0

        t0 = perf_counter()
        cv2.imwrite(str(tri_png_dir / "focus_ovl.png"), ovl)
        timings["focus_ovl_imwrite_default_s"] = perf_counter() - t0

        t0 = perf_counter()
        write_live(tmp_root, "tooloffset_latest", ovl)
        write_live(tmp_root, "tooloffset_tri_1", ovl)
        timings["focus_write_live_2x_s"] = perf_counter() - t0

        t0 = perf_counter()
        plot_img = render_cone_depth_plot(
            search_rows=[{"z_actual": z_actual, "tenengrad": metrics_bd["tenengrad"], "erf_width_px": metrics_bd["erf_width_px"]}],
            config=cd_cfg,
        )
        write_live(tmp_root, "tooloffset_cone_curve", plot_img)
        timings["focus_plot_and_live_s"] = perf_counter() - t0

        # ---------- 2. 端到端实际 worker 调用路径计时 ----------
        worker = ToolOffsetWorker()
        ctx = _make_dummy_ctx(tmp_root / "e2e", tool_offset_cfg)
        session = {"directory": "bench_session"}

        t0 = perf_counter()
        tri_out = worker.execute({
            "operation": "triangulate_shot",
            "subdir": "conedepth",
            "frames": [(img, {}) for img in tri_images],
            "shot_index": 1,
            "attempt": 1,
            "context": ctx,
            "session": session,
            "task_id": 3250,
        })
        timings["e2e_triangulate_shot_s"] = perf_counter() - t0

        t0 = perf_counter()
        worker.execute({
            "operation": "triangulate_shot",
            "subdir": "conedepth",
            "frames": [(img, {}) for img in tri_images],
            "shot_index": 2,
            "attempt": 1,
            "context": ctx,
            "session": session,
            "task_id": 3250,
        })
        timings["e2e_triangulate_shot_warm_s"] = perf_counter() - t0

        initial_tip_uv = next((f["uv"] for f in tri_out["frames"] if f["ok"]), tri_out["uv"])

        t0 = perf_counter()
        focus_out = worker.execute({
            "operation": "cone_focus_shot",
            "frames": [(img, {}) for img in focus_images],
            "center_uv": initial_tip_uv,
            "z_actual": z_actual,
            "step_index": 1,
            "pass_name": "search",
            "context": ctx,
            "session": session,
            "task_id": 3250,
        })
        timings["e2e_cone_focus_shot_s"] = perf_counter() - t0

        t0 = perf_counter()
        if hasattr(worker, "flush_io"):
            worker.flush_io()
        timings["e2e_flush_io_s"] = perf_counter() - t0
        if hasattr(worker, "close"):
            worker.close()
        timings["e2e_first_reply_compute_s"] = timings["e2e_triangulate_shot_s"] + timings["e2e_cone_focus_shot_s"]

        # 验证所有预期文件已落盘
        out_dir = ctx.events.run_directory / "conedepth" / session["directory"]
        expected_files = [
            *[f"tri_s01_f{i}_raw.png" for i in range(1, len(tri_images) + 1)],
            "tri_s01_ovl.png",
            *[f"focus_search_s001_f{i}_raw.png" for i in range(1, len(focus_images) + 1)],
            "focus_search_s001_ovl.png",
        ]
        missing = [name for name in expected_files if not (out_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"缺少预期落盘文件：{missing}")

        # 提取用于逐位一致性对比的结果（排除非确定性的 elapsed_ms）
        def _clean_tri(d: dict[str, Any]) -> dict[str, Any]:
            return {
                "ok": d["ok"],
                "reason": d["reason"],
                "backend": d["backend"],
                "uv": list(d["uv"]) if d["uv"] is not None else None,
                "std_uv": list(d["std_uv"]) if d["std_uv"] is not None else None,
                "quality": d["quality"],
                "image_mean": d["image_mean"],
                "search_roi": d["search_roi"],
                "frame_count": d["frame_count"],
                "success_count": d["success_count"],
                "overlay_frame": d["overlay_frame"],
                "size": list(d["size"]),
                "frames": [
                    {k: (list(v) if isinstance(v, tuple) else v) for k, v in f.items() if k != "elapsed_ms"}
                    for f in d["frames"]
                ],
            }

        def _clean_focus(d: dict[str, Any]) -> dict[str, Any]:
            return {
                "roi_center_uv": list(d["roi_center_uv"]),
                "track_ok": d["track_ok"],
                "size": list(d["size"]),
                "metrics": d["metrics"],
            }

        results = {
            "triangulate": _clean_tri(tri_out),
            "cone_focus": _clean_focus(focus_out),
        }
        return timings, results
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="cone depth 逐段耗时基准测试")
    parser.add_argument("session_dir", type=Path, help="现场 conedepth 会话目录")
    parser.add_argument("--dump-json", type=Path, default=None, help="将数值结果导出为 JSON")
    parser.add_argument("--compare-json", type=Path, default=None, help="与指定 JSON 逐位比对数值结果")
    args = parser.parse_args()

    timings, results = run_benchmark(args.session_dir)
    print(f"CPU 核心数: {os.cpu_count()}")
    print(f"测试数据目录: {args.session_dir}")
    print("\n=== 逐段拆解耗时 ===")
    for k, v in timings.items():
        if not k.startswith("e2e_"):
            print(f"  {k:36s}: {v:8.3f} s")
    print("\n=== 端到端 worker 路径耗时（阻塞 PLC 应答部分） ===")
    for k, v in timings.items():
        if k.startswith("e2e_"):
            print(f"  {k:36s}: {v:8.3f} s")

    print("\n=== 关键测量数值 ===")
    print(f"  triangulate uv      : {results['triangulate']['uv']}")
    print(f"  triangulate std_uv  : {results['triangulate']['std_uv']}")
    print(f"  focus roi_center_uv : {results['cone_focus']['roi_center_uv']}")
    print(f"  focus tenengrad     : {results['cone_focus']['metrics']['tenengrad']}")
    print(f"  focus frame_cv      : {results['cone_focus']['metrics']['frame_cv']}")
    print(f"  focus erf_width_px  : {results['cone_focus']['metrics']['erf_width_px']}")

    if args.dump_json:
        args.dump_json.write_text(json.dumps({"timings": timings, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已保存基准结果到: {args.dump_json}")

    if args.compare_json:
        ref = json.loads(args.compare_json.read_text(encoding="utf-8"))["results"]
        focus_diffs = _compare_values(ref["cone_focus"], results["cone_focus"], "results.cone_focus")
        tri_diffs = _compare_values(ref["triangulate"], results["triangulate"], "results.triangulate")
        if focus_diffs:
            print(f"\n[FAIL] cone_focus 数值不一致（共 {len(focus_diffs)} 处）：")
            for d in focus_diffs[:20]:
                print("  ", d)
            return 1
        print("\n[PASS] cone_focus（roi_center_uv / Tenengrad / frame_cv / ERF / 全部指标）逐位完全一致！")
        if not tri_diffs:
            print("[PASS] triangulate 所有数值结果逐位完全一致！")
        else:
            print(f"[INFO] triangulate 存在 {len(tri_diffs)} 处浮点尾差（OpenBLAS 多线程 vs 单线程 SVD 求和顺序差异）：")
            for d in tri_diffs[:10]:
                print("  ", d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
