"""JIT parity at numeric gates and when numba cannot be imported."""

from dataclasses import replace
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from nest_clear.vision.hair import HairDetectConfig, _kernels, core


@pytest.mark.parametrize("threads", [1, 2, 6, 8])
def test_linefit_borderline_counts_and_first_pair(threads):
    if _kernels.njit is None:
        pytest.skip("numba unavailable")
    cfg = replace(HairDetectConfig(), worker_threads=threads, line_seed_max=20.0, line_band=3.0)
    points = np.array([(x, y) for y in (0.0, 3.0, 3.0 + 1e-13, 6.0)
                      for x in (-1.0, 0.0, 1.0, 19.0, 20.0, 21.0)])
    radius = cfg.line_seed_max + 1.0 + cfg.line_band + 1e-6
    assert core._best_line(points, cfg, radius) == core._best_line_numpy(
        points, cfg, radius, range(len(points)))


def test_missing_numba_preserves_ordered_detection():
    script = """
import dataclasses
import json
import sys
import cv2
import numpy as np
if sys.argv[1] == 'fallback':
    sys.modules['numba'] = None
from nest_clear.vision.hair import HairDetectConfig, _kernels, detect_candidates
assert (_kernels.njit is None) == (sys.argv[1] == 'fallback')
_kernels.warmup()
image = np.full((192, 324, 3), 170, np.uint8)
cv2.line(image, (25, 44), (140, 63), (35, 28, 14), 7)
cv2.ellipse(image, (176, 93), (50, 23), 0, 15, 180, (26, 30, 20), 4)
for x in range(43, 221, 14):
    cv2.circle(image, (x, 146), 2, (31, 26, 19), -1)
with np.errstate(over='ignore'):
    out = detect_candidates(image, HairDetectConfig())
assert len(out) > 1
print(json.dumps([dataclasses.asdict(candidate) for candidate in out], allow_nan=False))
"""
    if _kernels.njit is None:
        pytest.skip("requires an accelerated reference for comparison")
    environment = dict(os.environ, NEST_CLEAR_IMAGE_PUSH_LOOPBACK_ONLY="1")
    environment.pop("DISPLAY", None)
    accelerated, fallback = [
        subprocess.check_output([sys.executable, "-c", script, name], env=environment, text=True)
        for name in ("accelerated", "fallback")
    ]
    assert accelerated == fallback


def test_foreign_hull_retains_minimum_area_rectangle():
    if _kernels.njit is None:
        pytest.skip("numba unavailable")
    rng = np.random.default_rng(229)
    for height, width in ((1, 20), (20, 1), (7, 5), (32, 67)):
        for density in (0.04, 0.4, 1.0):
            pixels = rng.random((height, width)) < density
            pixels[0, 0] = True
            yy, xx = np.nonzero(pixels)
            reference = np.column_stack((xx, yy)).astype(np.float32)
            support = _kernels.component_hull_points(pixels)
            assert max(cv2.minAreaRect(support)[1]) == max(cv2.minAreaRect(reference)[1])
