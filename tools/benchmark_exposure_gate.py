#!/usr/bin/env python3
"""测量裸露筛选在一代原图及可选的二代缩放尺度上的帧耗时。"""
import argparse
from dataclasses import replace
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from nest_clear.vision.exposure_gate import ExposureGateConfig, judge
from nest_clear.vision.hair import HairDetectConfig, detect_candidates, scaled

GEN2_DOWNSCALE = 3.5
GEN2_UM_PER_PX = 24.36


def benchmark(image, candidates, um_per_px, count, label):
    distinct = min(len(candidates), count)
    # 同一帧不足指定轮廓数时，重复测量部分轮廓到固定负载。
    batch = (candidates * ((count + len(candidates) - 1) // len(candidates)))[:count]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", help="2048×1536 一代相机原图路径")
    parser.add_argument("--um-per-px", type=float, default=6.959)
    parser.add_argument("--threads", type=int, default=1, help="OpenCV 线程数")
    parser.add_argument("--gen2", action="store_true", help="另测同一帧及轮廓缩至 1/3.5 后的 30 和 60 候选")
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
    if args.gen2:
        factor = 1 / GEN2_DOWNSCALE
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        scaled_candidates = [
            replace(candidate, polygon=tuple(map(tuple, np.rint(np.asarray(candidate.polygon) * factor).astype(np.int32))))
            for candidate in candidates
        ]
        for count in (30, 60):
            benchmark(small, scaled_candidates, GEN2_UM_PER_PX, count, "二代缩放")


if __name__ == "__main__":
    main()
