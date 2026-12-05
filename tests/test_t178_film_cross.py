"""菲林粗拍、精拍与 150 共用十字中心及质量判据。"""
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.tooloffset import detection
from nest_clear.vision.geometry import pixel_to_module
from nest_clear.workers.vision import VisionWorker
from test_t175_cross_center import _mock_calibration, _synth_target_image


@pytest.fixture
def film_worker():
    cfg = load_config('config/nest_clear.yaml')
    cal = _mock_calibration()
    vision = replace(cfg.vision, ignore_regions_px=())
    worker = VisionWorker(None, cal, 1, 44, vision, pick_accuracy=cfg.pick_accuracy)
    cycle = SimpleNamespace(film_mode=True, film_calibration=cal, film_non_pickable=set(),
                            is_attempted=lambda _: False)
    return worker, cycle


def test_cross_center_projects_and_reaches_fine_pick(film_worker):
    worker, cycle = film_worker
    gray, _, _ = _synth_target_image(marker_id=32)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    target, = detection.detect(image, sheet='v6')
    uv, quality = detection.refine_cross_center(image, target)
    assert quality['ok']
    assert np.linalg.norm(np.subtract(uv, target.ring_uv)) > 5
    cycle.film_calibration.K[:2, 2] = uv
    worker.config = replace(worker.config, fine_box_half_mm=.1)
    payload = {'image': image, 'pose': (120., 80., -3.), 'cycle': cycle}
    result = worker.execute({**payload, 'work_action': 'coarse'})
    obs, = result['observations']
    assert obs.status == 'eligible'
    assert (obs.target.pixel.u, obs.target.pixel.v) == uv
    assert obs.target.xyz == pixel_to_module(*uv, payload['pose'], cycle.film_calibration)
    cycle.current_target = lambda: obs
    fine = worker.execute({**payload, 'work_action': 'fine'})['fine_result']
    assert fine.status == 'ok'
    assert fine.pick_uv == uv

    u, v = uv
    worker.config = replace(worker.config, ignore_regions_px=((u-1, v-1, u+1, v+1),))
    assert worker.execute({**payload, 'work_action': 'coarse'})['observations'] == []


def test_v6_all_ids_and_refinement_time(film_worker, monkeypatch):
    worker, cycle = film_worker
    frame = np.full((3036, 4024), 230, np.uint8)
    for marker_id in range(44):
        row, col = divmod(marker_id, 11)
        y, x = row * 360, col * 360
        tile, _, _ = _synth_target_image(size=(360, 360), ppmm=22,
                                         cross_uv=(128.37, 220.62), marker_id=marker_id)
        frame[y:y+360, x:x+360] = tile

    refine = detection.refine_cross_center
    elapsed = 0.

    def timed_refinement(image, target):
        nonlocal elapsed
        start = perf_counter()
        result = refine(image, target)
        elapsed += perf_counter() - start
        return result

    monkeypatch.setattr(detection, 'refine_cross_center', timed_refinement)
    result = worker.execute({'image': frame, 'pose': (120., 80., -3.), 'cycle': cycle, 'work_action': 'coarse'})
    assert {o.film_label: o.status for o in result['observations']} == {f'T{i:02d}': 'eligible' for i in range(44)}
    print(f'V6 4024×3036 灰度帧，44 靶精化耗时 {elapsed * 1000:.1f} ms')


def test_ring_center_and_v2_ids_match_legacy(film_worker, monkeypatch):
    worker, cycle = film_worker
    worker.pick_accuracy.update(sheet='v2', target_center='ring')
    frame = np.hstack([_synth_target_image(marker_id=i)[0] for i in (3, 32)])
    legacy, = detection.detect(frame)
    cycle.film_non_pickable = {'T03'}
    monkeypatch.setattr(detection, 'refine_cross_center', lambda *_: pytest.fail('ring 模式不应精化'))
    result = worker.execute({'image': frame, 'pose': (120., 80., -3.), 'cycle': cycle, 'work_action': 'coarse'})
    obs, = result['observations']
    assert obs.film_label == legacy.label
    assert (obs.target.pixel.u, obs.target.pixel.v) == obs.candidate.pick_uv == legacy.ring_uv
    assert (obs.status, obs.reason) == ('rejected', '不可去')


@pytest.mark.parametrize('uv,quality', [
    (None, {'ok': False}),
    ((450., 450.), {'ok': True, 'ring_cross_mm': .51, 'rms_mm': .01, 'gap_mm': .01}),
    ((450., 450.), {'ok': True, 'ring_cross_mm': .25, 'rms_mm': .06, 'gap_mm': .01}),
    ((450., 450.), {'ok': True, 'ring_cross_mm': .25, 'rms_mm': .01, 'gap_mm': .06}),
])
def test_bad_cross_refinement_is_rejected(film_worker, monkeypatch, uv, quality):
    worker, cycle = film_worker
    image, _, _ = _synth_target_image(marker_id=43)
    cycle.current_target = lambda: SimpleNamespace(film_label='T43')
    monkeypatch.setattr(detection, 'refine_cross_center', lambda *_: (uv, quality))
    result = worker.execute({'image': image, 'pose': (120., 80., -3.), 'cycle': cycle, 'work_action': 'fine'})
    obs, = result['observations']
    assert obs.film_label == 'T43'
    assert obs.status == 'rejected'
    assert '十字中心精化失败' in obs.reason
    assert result['fine_result'].status == 'fine_empty'
