"""Replay the same field frames through the four station measurement paths."""

from itertools import combinations
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from nest_clear.baseline.auto_capture import FocusCapture
from nest_clear.baseline.ref_cone_guard import measure_ref_cone
from nest_clear.baseline.runout import FRAME_COUNT, measure_station_tip_frames
from nest_clear.baseline.session import measure_baseline_frames, settings, station_scales_um_per_px
from nest_clear.config import load_config
from nest_clear.tooloffset.ref_tip_side import measure_dual_tips, measure_ref_tip_frames, station_ref_config
from nest_clear.workers.calib_camera import CaptureImages


ROOT = Path('/home/shuow/nest-clear-field')
CONFIG = Path(__file__).resolve().parents[1] / 'config'
VIEWS = ('front', 'side')
AUTOBASE7 = '20261130_autobase7'
AUTOBASE3 = '20261130_autobase3/033311_431445/baseline/033405_643356_tool1_task4'
AUTOBASE2 = ('20261130_autobase2/nest-clear/runs/2026-11-30/030123_429731/baseline/'
             '030211_203148_tool1_task3')
FORMAL = '20261130_cone_capture/formal2'


@pytest.fixture(scope='module')
def app():
    return load_config(CONFIG / 'nest_clear.yaml', require_tools=False)


def load_frames(directory, prefix=None):
    directory = ROOT / directory
    if not directory.is_dir():
        pytest.skip(f'现场帧目录不存在：{directory}')
    images = CaptureImages()
    for view in VIEWS:
        if prefix is None:
            paths = [directory / f'prepare_{view}_{i:02}.png' for i in range(1, FRAME_COUNT + 1)]
        else:
            paths = sorted(directory.glob(f'{prefix}_*_{view}.png'))
            assert len(paths) == 1, (directory, prefix, view, paths)
        frames = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
        assert all(frame is not None for frame in frames), paths
        images.frames[view] = frames if prefix is None else frames * FRAME_COUNT
    return images


def medians(measurement):
    assert not measurement['rejected'], measurement['reason']
    return {view: measurement['views'][view]['median_uv'] for view in VIEWS}


def measure_auto(images, app, cone_config):
    tc = app.tool_calibration
    sample = FocusCapture(tc.detection, tc.auto_baseline).measure(images, (0., 0., 0.))
    scales = station_scales_um_per_px(settings(CONFIG / 'tooltip_baseline.yaml'))
    clearance = measure_ref_cone(images.frames, sample.views,
                                 {view: scale / 1000 for view, scale in scales.items()},
                                 cone_config=cone_config)
    return sample, clearance


@pytest.mark.parametrize(('directory', 'prefix'), [
    pytest.param(AUTOBASE7, None, id='autobase7-detached-top'),
    pytest.param(AUTOBASE3, None, id='autobase3-glued-sleeve'),
    pytest.param(AUTOBASE2, None, id='autobase2'),
    *(pytest.param(FORMAL, prefix, id=f'formal2-{prefix}')
      for prefix in ('000024', '000069', '000121', '000138')),
])
def test_field_tip_and_cone_pixels_agree(directory, prefix, app):
    images = load_frames(directory, prefix)
    tc = app.tool_calibration
    cone_config = station_ref_config(app)
    offset = measure_dual_tips(images.frames, tc.detection, cone_config,
                               std_max=app.tool_offset['align']['frame_std_max_px'])
    assert offset['ok'], offset['reason']
    _, change_tips = measure_station_tip_frames(images.frames, tc.detection, tc.frame_std_max_px)
    _, change_cones = measure_ref_tip_frames(images.frames, cone_config, std_max=tc.frame_std_max_px)

    sample, clearance = measure_auto(images, app, cone_config)
    assert all(sample.views[view]['measured_frames'] >= FRAME_COUNT // 2 + 1 for view in VIEWS), sample.views
    assert all(getattr(clearance, view).mm is not None for view in VIEWS), clearance.status()

    manual_detections, manual = measure_baseline_frames(images, app)
    manual_tips = medians(manual)
    assert all(math.dist(manual_detections[view].point_uv, manual_tips[view]) <= 0.5 for view in VIEWS)
    results = {
        'tooloffset': (offset['tool_points'], offset['ref_points']),
        'tool-change': (medians(change_tips), medians(change_cones)),
        'auto-baseline': ({view: sample.views[view]['uv'] for view in VIEWS},
                          {view: getattr(clearance, view).cone.point_uv for view in VIEWS}),
        'manual-baseline': (manual_tips, medians(manual['ref_cone'])),
    }
    for (a, first), (b, second) in combinations(results.items(), 2):
        for kind, lhs, rhs in zip(('tip', 'cone'), first, second):
            for view in VIEWS:
                assert math.dist(lhs[view], rhs[view]) <= 0.5, (a, b, view, kind, lhs[view], rhs[view])


@pytest.mark.parametrize('missing', [2, 3])
def test_station_requires_a_strict_frame_majority(app, missing):
    images = load_frames(FORMAL, '000024')
    for frames in images.frames.values():
        frames[:missing] = [np.full_like(frames[0], 255)] * missing
    tc = app.tool_calibration
    cone_config = station_ref_config(app)
    accepted = FRAME_COUNT - missing >= FRAME_COUNT // 2 + 1
    offset = measure_dual_tips(images.frames, tc.detection, cone_config)
    assert offset['ok'] is accepted
    _, change_tips = measure_station_tip_frames(images.frames, tc.detection, tc.frame_std_max_px)
    _, change_cones = measure_ref_tip_frames(images.frames, cone_config, std_max=tc.frame_std_max_px)
    _, manual = measure_baseline_frames(images, app)
    assert all(report['rejected'] is not accepted
               for report in (change_tips, change_cones, manual, manual['ref_cone']))
    sample, clearance = measure_auto(images, app, cone_config)
    for view in VIEWS:
        assert (sample.views[view]['uv'] is not None) is accepted
        assert (getattr(clearance, view).mm is not None) is accepted
