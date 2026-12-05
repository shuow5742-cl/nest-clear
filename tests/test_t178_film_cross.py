"""菲林粗拍选靶与精拍十字中心回归。"""
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.flow.work_cycle import WorkCycle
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
    assert (obs.target.pixel.u, obs.target.pixel.v) == target.ring_uv
    ring_xyz = pixel_to_module(*target.ring_uv, payload['pose'], cycle.film_calibration)
    assert obs.target.xyz == ring_xyz
    cycle.current_target = lambda: obs
    result = worker.execute({**payload, 'work_action': 'fine'})
    fine = result['fine_result']
    selected, = result['observations']
    assert fine.status == 'ok'
    assert fine.pick_uv == uv
    assert fine.target_xyz == pixel_to_module(*uv, payload['pose'], cycle.film_calibration)
    assert fine.candidate is selected.candidate
    assert selected.candidate.pick_uv == uv
    assert fine.identity == selected.identity == ring_xyz

    # 同一屏蔽框分别按粗拍圆环、精拍十字中心判断。
    u, v = uv
    worker.config = replace(worker.config, ignore_regions_px=((u-1, v-1, u+1, v+1),))
    assert len(worker.execute({**payload, 'work_action': 'coarse'})['observations']) == 1
    blocked = worker.execute({**payload, 'work_action': 'fine'})['fine_result']
    assert blocked.status == 'fine_rejected'
    assert '屏蔽区' in blocked.reason
    u, v = target.ring_uv
    worker.config = replace(worker.config, ignore_regions_px=((u-1, v-1, u+1, v+1),))
    assert worker.execute({**payload, 'work_action': 'coarse'})['observations'] == []
    assert worker.execute({**payload, 'work_action': 'fine'})['fine_result'].status == 'ok'
    cycle.film_calibration.K[:2, 2] = target.ring_uv
    outside = worker.execute({**payload, 'work_action': 'fine'})['fine_result']
    assert outside.status == 'fine_point_outside'
    assert outside.target_xyz is None


def test_v6_coarse_skips_refinement_and_fine_refines_only_selected(film_worker, monkeypatch):
    worker, cycle = film_worker
    frame = np.full((3036, 4024), 230, np.uint8)
    for marker_id in range(44):
        row, col = divmod(marker_id, 11)
        y, x = row * 360, col * 360
        tile, _, _ = _synth_target_image(size=(360, 360), ppmm=22,
                                         cross_uv=(128.37, 220.62), marker_id=marker_id)
        frame[y:y+360, x:x+360] = tile

    refine = detection.refine_cross_center
    refined_labels = []
    elapsed = 0.

    def timed_refinement(image, target):
        nonlocal elapsed
        assert image is frame
        refined_labels.append(target.label)
        start = perf_counter()
        result = refine(image, target)
        elapsed += perf_counter() - start
        return result

    monkeypatch.setattr(detection, 'refine_cross_center', timed_refinement)
    payload = {'image': frame, 'pose': (120., 80., -3.), 'cycle': cycle}
    result = worker.execute({**payload, 'work_action': 'coarse'})
    observations = {o.film_label: o for o in result['observations']}
    assert {key: o.status for key, o in observations.items()} == {f'T{i:02d}': 'eligible' for i in range(44)}
    assert refined_labels == []
    selected = observations['T32']
    cycle.current_target = lambda: selected
    cycle.film_calibration.K[:2, 2] = selected.candidate.pick_uv
    result = worker.execute({**payload, 'work_action': 'fine'})
    assert result['fine_result'].status == 'ok'
    assert refined_labels == ['T32']
    print(f'V6 4024×3036 灰度帧含 44 靶，精拍单靶精化 {elapsed * 1000:.1f} ms，'
          f'精拍视觉处理总耗时 {result["elapsed_ms"]:.1f} ms')


def test_ring_center_and_v2_ids_match_legacy(film_worker, monkeypatch):
    worker, cycle = film_worker
    worker.pick_accuracy.update(sheet='v2', target_center='ring')
    frame = np.hstack([_synth_target_image(marker_id=i)[0] for i in (2, 3, 32)])
    legacy = {t.label: t.ring_uv for t in detection.detect(frame)}
    cycle.film_non_pickable = {'T03'}
    monkeypatch.setattr(detection, 'refine_cross_center', lambda *_: pytest.fail('ring 模式不应精化'))
    payload = {'image': frame, 'pose': (120., 80., -3.), 'cycle': cycle}
    result = worker.execute({**payload, 'work_action': 'coarse'})
    observations = {o.film_label: o for o in result['observations']}
    assert set(observations) == set(legacy) == {'T02', 'T03'}
    for label, obs in observations.items():
        assert (obs.target.pixel.u, obs.target.pixel.v) == obs.candidate.pick_uv == legacy[label]
    assert (observations['T03'].status, observations['T03'].reason) == ('rejected', '不可去')
    cycle.current_target = lambda: observations['T02']
    cycle.film_calibration.K[:2, 2] = legacy['T02']
    fine = worker.execute({**payload, 'work_action': 'fine'})['fine_result']
    assert fine.status == 'ok'
    assert fine.pick_uv == legacy['T02']
    assert fine.target_xyz == pixel_to_module(*legacy['T02'], payload['pose'], cycle.film_calibration)


@pytest.mark.parametrize('uv,quality', [
    (None, {'ok': False}),
    ((450., 450.), {'ok': True, 'ring_cross_mm': .51, 'rms_mm': .01, 'gap_mm': .01}),
    ((450., 450.), {'ok': True, 'ring_cross_mm': .25, 'rms_mm': .06, 'gap_mm': .01}),
    ((450., 450.), {'ok': True, 'ring_cross_mm': .25, 'rms_mm': .01, 'gap_mm': .06}),
])
def test_bad_cross_refinement_is_rejected(film_worker, monkeypatch, uv, quality):
    worker, film = film_worker
    image, _, _ = _synth_target_image(marker_id=43)
    events = {}
    cycle = WorkCycle([(120., 80., -3.)], lambda _, pose: pose,
                      lambda _: pytest.fail('精化失败时不应计算下发坐标'),
                      replace(worker.config, pick_region_mm=None), film_mode=True,
                      record=lambda name, **fields: events.update({name: fields}))
    cycle.film_calibration = film.film_calibration
    cycle.film_non_pickable = film.film_non_pickable
    payload = {'image': image, 'pose': (120., 80., -3.), 'cycle': cycle}
    monkeypatch.setattr(detection, 'refine_cross_center', lambda *_: (uv, quality))
    cycle.start()
    coarse = worker.execute({**payload, 'work_action': 'coarse'})
    cycle.on_coarse(payload['pose'], coarse['observations'])
    result = worker.execute({**payload, 'work_action': 'fine'})
    obs, = result['observations']
    fine = result['fine_result']
    assert obs.film_label == 'T43'
    assert obs.status == 'rejected'
    assert fine.reason == obs.reason and fine.reason.startswith('十字中心精化失败')
    assert fine.status == 'fine_rejected'
    assert fine.pick_uv is None and fine.target_xyz is None
    reply = cycle.on_fine(payload['pose'], fine)
    assert reply.func_code == 1
    assert events['pick_result']['outcome'] == 'not_sent'
    assert events['pick_result']['reason'] == fine.reason
