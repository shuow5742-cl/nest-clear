#!/usr/bin/env python3
"""测量裸露筛选在一代原图及可选的二代缩放尺度上的帧耗时。"""
import argparse
from concurrent.futures import wait
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from nest_clear.config import load_config
from nest_clear.vision.exposure_gate import ExposureGateConfig, judge
from nest_clear.vision.exposure_shadow import ShadowJudge
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair import HairDetectConfig, detect_candidates, scaled
from nest_clear.vision.hair_integration import measure
from nest_clear.workers.vision import VisionWorker

GEN2_DOWNSCALE = 3.5
GEN2_UM_PER_PX = 24.36
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FRAME = Path("/home/shuow/exposure-label/frames/20260815_104228_000159_frame.jpg")


def fixed_count(candidates, count):
    """真图候选不足时重复轮廓，保持固定负载。"""
    return (candidates * ((count + len(candidates) - 1) // len(candidates)))[:count]


def benchmark(image, candidates, um_per_px, count, label):
    distinct = min(len(candidates), count)
    batch = fixed_count(candidates, count)
    gate_config = ExposureGateConfig()
    timings = []
    for _ in range(12):
        start = perf_counter()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for candidate in batch:
            judge(gray, candidate, um_per_px, gate_config)
        timings.append((perf_counter() - start) * 1000)
    height, width = image.shape[:2]
    print(f"{label} {width}×{height}，{um_per_px:g} µm/px，{count} 次判别（{distinct} 个不同轮廓），"
          f"OpenCV 线程 {cv2.getNumThreads()}，"
          f"预热两帧后 10 帧中位数 {median(timings[2:]):.2f} ms/帧（含转灰度）")


def wait_for_frame(shadow):
    """在计时区外等待，确保每轮测到实际提交。"""
    if shadow._pending is None:
        return
    future, _ = shadow._pending
    _, pending = wait([future], timeout=30)
    if pending:
        raise RuntimeError("影子子进程未完成")
    future.result()


def benchmark_shadow(image):
    """对比完整粗拍耗时，并单独测量候选复制和提交耗时。"""
    count = 60
    um_per_px = GEN2_UM_PER_PX
    height, width = image.shape[:2]
    focal = 1000 / um_per_px
    cal = Calibration(np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]),
                      np.zeros(5), np.eye(3), np.zeros(3), 1.)
    pose = (0., 0., 0.)
    cfg = load_config(ROOT / "config/nest_clear.yaml", require_tools=False).vision
    cfg = replace(cfg, ignore_regions_px=(), responsibility_zone=False)
    detector_cfg = scaled(replace(cfg.hair_detector, um_per_px=um_per_px))
    found = detect_candidates(image, detector_cfg)
    indices = [i for i, candidate in enumerate(found) if measure(candidate, pose, cal, cfg.hair_detector).status == "eligible"]
    if not indices:
        raise RuntimeError("二代图未检出通过物理门的候选")
    batch_indices = fixed_count(indices, count)
    observations = [measure(found[i], pose, cal, cfg.hair_detector) for i in batch_indices]

    def detect(frame):
        """每帧运行识别，使用固定的物理门合格候选填充负载。"""
        candidates = detect_candidates(frame, detector_cfg)
        return [candidates[i] for i in batch_indices]

    off = replace(cfg, exposure_gate=replace(cfg.exposure_gate, shadow_record=False))
    on = replace(cfg, exposure_gate=replace(cfg.exposure_gate, shadow_record=True))
    detector = SimpleNamespace(detect=detect)
    baseline = VisionWorker(detector, cal, 1, count, off)
    worker = VisionWorker(detector, cal, 1, count, on)
    payload = dict(image=image, pose=pose, cycle=SimpleNamespace(exposure_gate=False), work_action="coarse")
    submit_ms, off_ms, on_ms = [], [], []
    shadow = ShadowJudge()
    try:
        for i in range(12):
            start = perf_counter()
            submitted = shadow.submit(observations, image, um_per_px, on.exposure_gate, frame={"capture_id": i})
            submit_ms.append((perf_counter() - start) * 1000)
            if not submitted:
                raise RuntimeError("影子基准未实际提交")
            wait_for_frame(shadow)
            shadow.poll()
        for i in range(12):
            for vision, timings in ((baseline, off_ms), (worker, on_ms)):
                start = perf_counter()
                result = vision.execute(dict(payload, capture_id=i))
                timings.append((perf_counter() - start) * 1000)
                if sum(o.status == "eligible" for o in result["observations"]) != count:
                    raise RuntimeError("二代帧合格候选数量与基准不符")
                if any(event == "exposure_gate_shadow_warning"
                       for event, _ in result.get("exposure_gate_shadow_events", ())):
                    raise RuntimeError("影子子进程异常")
            wait_for_frame(worker._shadow)
    finally:
        shadow.shutdown()
        worker.on_stop()
    submit_median = median(submit_ms[2:])
    off_median, on_median = median(off_ms[2:]), median(on_ms[2:])
    print(f"二代影子 {width}×{height}，{count} 个合格候选（{min(len(indices), count)} 个不同轮廓）")
    print(f"主线程 submit 中位数 {submit_median:.2f} ms（含裁剪拷贝），首次 {submit_ms[0]:.2f} ms")
    print(f"门关、影子关 {off_median:.2f} ms/帧；门关、影子开 {on_median:.2f} ms/帧"
          f"（含检测，差值 {on_median - off_median:+.2f} ms/帧）")
    if submit_median > 3:
        raise SystemExit("影子提交中位数超过 3 ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", nargs="?", default=str(DEFAULT_FRAME), help="2048×1536 一代相机原图路径")
    parser.add_argument("--um-per-px", type=float, default=6.959)
    parser.add_argument("--threads", type=int, default=1, help="OpenCV 线程数")
    parser.add_argument("--gen2", action="store_true", help="另测同一帧及轮廓缩至 1/3.5 后的 30 和 60 候选")
    parser.add_argument("--shadow", action="store_true", help="测试二代 60 候选影子提交与视觉主线程开销")
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    image = cv2.imread(args.frame)
    if image is None or image.shape[:2] != (1536, 2048):
        parser.error("需要可读的 2048×1536 原图")

    detector_config = scaled(HairDetectConfig(um_per_px=args.um_per_px))
    candidates = detect_candidates(image, detector_config)
    if not candidates:
        parser.error("未检出候选")
    benchmark(image, candidates, args.um_per_px, 30, "一代")
    if args.gen2 or args.shadow:
        factor = 1 / GEN2_DOWNSCALE
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        scaled_candidates = [
            replace(candidate, polygon=tuple(map(tuple, np.rint(np.asarray(candidate.polygon) * factor).astype(np.int32))))
            for candidate in candidates
        ]
        if args.gen2:
            for count in (30, 60):
                benchmark(small, scaled_candidates, GEN2_UM_PER_PX, count, "二代缩放")
        if args.shadow:
            benchmark_shadow(small)


if __name__ == "__main__":
    main()
