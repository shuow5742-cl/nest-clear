#!/usr/bin/env python3
"""用仓库外的一代标注数据核对裸露筛选的暗区面积。"""
import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import cv2

from nest_clear.vision.exposure_gate import ExposureGateConfig, judge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/shuow/exposure-label/easy"))
    args = parser.parse_args()
    samples = json.loads((args.data / "samples_easy.json").read_text(encoding="utf-8"))
    if len(samples) != 150:
        parser.error(f"预期 150 例，实际 {len(samples)} 例")
    cv2.setNumThreads(1)
    cfg = ExposureGateConfig()
    errors = []
    unmeasurable = []
    for sample in samples:
        relative = sample["frame_file"]
        path = next((root / relative for root in (args.data.parent, args.data.parent / "round2", args.data)
                     if (root / relative).is_file()), None)
        if path is None:
            raise FileNotFoundError(relative)
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(sample["frame_file"])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, features = judge(gray, SimpleNamespace(polygon=sample["polygon"]), 6.959, cfg)
        area = features["dark_area_mm2"]
        expected = sample["dark_area_mm2"]
        if area is None:
            unmeasurable.append(sample["id"])
            errors.append(float("inf"))
        else:
            errors.append(abs(area - expected) / expected if expected else float(area != 0))
    midpoint = median(errors)
    within = sum(error <= .10 for error in errors)
    ratio = within / len(errors)
    print(f"{len(errors)} 例，中位相对误差 {midpoint:.3%}，相对误差 ≤ 10%：{within}/{len(errors)}（{ratio:.2%}）")
    if unmeasurable:
        print(f"无法测量：{', '.join(unmeasurable)}")
    return int(midpoint > .03 or ratio < .90)


if __name__ == "__main__":
    raise SystemExit(main())
