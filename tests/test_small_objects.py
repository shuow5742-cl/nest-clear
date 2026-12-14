"""小异物的掩膜归并、接脊、显示和精拍。"""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from nest_clear.config import SmallObjectsConfig, VisionConfig, _small_objects_config
from nest_clear.flow.work_cycle import Attempt, WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision import small_objects
from nest_clear.vision.film_window import WindowLocation, crop_window
from nest_clear.vision.foreign import ForeignObject
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair import HairCandidate, HairDetectConfig
from nest_clear.vision.hair_integration import gate_reason_text, observation_rank, select_coarse_boxes
from nest_clear.vision.modes.frame import HairFrame
from nest_clear.vision.modes.small import SmallHairMode

SCALE = 0.0262
POSE = (0., 0., 0.)
CFG = SmallObjectsConfig()
HAIR = HairDetectConfig()
CAL = Calibration(np.array([[1000., 0., 150.], [0., 1000., 90.], [0., 0., 1.]]),
                  np.zeros(5), np.eye(3), np.zeros(3), 26.2)


def blank():
    return np.full((180, 300, 3), 220, np.uint8)


def rect(image, start, stop, value=(35, 35, 35)):
    cv2.rectangle(image, start, stop, value, -1)
    x, y = start
    right, bottom = stop
    return small_objects.outline_mask([start, (right, y), stop, (x, bottom)], image.shape)


def observe(image, masks, *, near=None):
    return small_objects.observe(image, masks, None, SCALE, CFG, HAIR, POSE, CAL, near=near)


def test_merge_is_transitive_and_measured_on_undilated_union():
    image = blank()
    a, b, c = [rect(image, (x, 72), (x + 21, 73)) for x in (50, 75, 100)]
    far = rect(image, (126, 72), (130, 73))
    (merged, isolated) = small_objects._merge([a, c, far, b], 2, image.shape)
    assert isolated.box == far.box
    assert merged.box == (50, 72, 122, 74)
    assert cv2.countNonZero(merged.pixels) == 3 * 22 * 2
    assert not merged.pixels[:, 22:25].any()


def test_real_ridge_extension_keeps_pick_in_seed_and_updates_span_and_box():
    image = blank()
    cv2.line(image, (43, 70), (183, 70), (120, 120, 120), 3)
    seed = rect(image, (100, 68), (139, 72))
    (obs,) = observe(image, [(seed, False)])
    u, v = map(round, obs.candidate.pick_uv)
    assert obs.status == 'eligible'
    assert obs.rank_value > 3
    assert obs.candidate.bbox[0] < 50 and obs.candidate.bbox[2] > 175
    assert seed.pixels[v - seed.box[1], u - seed.box[0]]
    assert obs.candidate.core_mask.contains(obs.candidate.pick_uv)
    assert obs.length > 3


def test_shared_ridge_is_split_and_stays_in_windows():
    image = blank()
    cv2.line(image, (12, 85), (287, 85), (100, 100, 100), 3)
    left = rect(image, (38, 83), (83, 87))
    right = rect(image, (205, 83), (250, 87))
    cfg = replace(CFG, ridge_window_mm=2.0)
    a, b = small_objects.extend(image, [left, right], None, SCALE, cfg)
    assert a.box[2] > 130 and b.box[0] < 157
    assert a.box[2] <= b.box[0]
    assert not small_objects._overlap(a, b)
    assert left.box[0] - a.box[0] <= round(cfg.ridge_window_mm / SCALE)


def test_shared_ridge_ties_use_claimant_order():
    ridge = small_objects.Mask((4, 4, 5, 5), np.array([[255]], np.uint8))
    seeds = [
        small_objects.Mask((1, 0, 2, 1), np.array([[255]], np.uint8)),
        small_objects.Mask((0, 1, 1, 2), np.array([[255]], np.uint8)),
    ]
    windows = [(0, 0, 5, 5), (0, 0, 8, 8)]
    for order in ([0, 1], [1, 0]):
        (owner, mask), = small_objects._split_ridge(ridge, order, seeds, windows)
        assert owner == order[0] and mask.box == ridge.box


def test_tiny_seed_does_not_claim_fold():
    image = blank()
    cv2.line(image, (30, 85), (185, 85), (115, 115, 115), 3)
    seed = rect(image, (98, 81), (102, 87))
    (obs,) = observe(image, [(seed, False)])
    assert obs.candidate.bbox == seed.box
    assert obs.reason == 'tiny'
    assert gate_reason_text(obs.reason, obs.candidate.source) == '太小不挑'


def test_span_gate_is_separate_from_area_and_depth():
    image = blank()
    fine_only = rect(image, (40, 32), (85, 35))
    long = rect(image, (40, 64), (101, 66), (80, 130, 160))
    block = rect(image, (42, 95), (75, 127))
    pale = rect(image, (145, 50), (212, 57), (200, 200, 200))
    items = [(fine_only, False), (long, True), (block, False), (pale, True)]
    a, b, c, d = observe(image, items)
    assert [item.reason for item in (a, b, c, d)] == ['tiny', None, 'tiny', 'pale']
    assert c.area > b.area and c.rank_value < b.rank_value
    assert observe(image, items, near=((-2.4, -1.5, 26.2), 2.))[0].status == 'eligible'
    assert not observe(image, [(pale, False)])
    assert sorted([replace(b, rank_value=None), replace(c, rank_value=None)],
                  key=observation_rank, reverse=True)[0].area == c.area


def vision():
    return VisionConfig('mock', '', (), 1., 10, responsibility_zone=False)


def test_work_cycle_orders_small_objects_by_span():
    image = blank()
    long = rect(image, (40, 64), (121, 67))
    wide = rect(image, (170, 95), (225, 132))
    a, b = observe(image, [(long, False), (wide, False)])
    assert b.area > a.area and a.rank_value > b.rank_value
    cycle = WorkCycle([POSE], lambda xyz, pose: pose, lambda xyz: (xyz, xyz), vision())
    cycle.start()
    assert cycle.on_coarse(POSE, [b, a]).removable_count == 2
    assert cycle.targets == (a, b)


def pixel_candidate(box, source='cv-line'):
    x, y, right, bottom = box
    p = (x + right) / 2, (y + bottom) / 2
    outline = ((x, y), (right - 1, y), (right - 1, bottom - 1), (x, bottom - 1))
    return HairCandidate(p, None, outline, box, p, 0, 0, None, None, None, source)


def frame(image, candidates, cycle, location=None):
    crop = crop_window(image, location) if location is not None else None
    return HairFrame(image, POSE, CAL, crop, location, Mock(return_value=candidates), HAIR,
                     lambda: 26.2, lambda _: False, lambda _: None, lambda *_: None, cycle)


def test_fine_confirm_shorter_fragment_and_skip_nearby_attempt():
    image = blank()
    first = rect(image, (125, 82), (159, 85), (168, 168, 168))
    second = rect(image, (114, 117), (182, 122))
    candidates = [pixel_candidate(first.box), pixel_candidate(second.box)]
    mode = SmallHairMode(vision())
    cycle = WorkCycle([POSE], lambda xyz, pose: pose, lambda xyz: (xyz, xyz), vision())
    cycle.current_target = lambda: SimpleNamespace(target=SimpleNamespace(xyz=(.0, -.15, 26.2)))
    fine_frame = frame(image, candidates, cycle)
    result = mode.fine(fine_frame)['fine_result']
    assert result.status == 'ok'
    assert result.pick_uv[1] < 90  # 最近的浅短种子优先于更深的邻居。
    assert CFG.fine_min_depth <= result.candidate.depth < CFG.min_depth
    assert result.candidate.core_mask.contains(result.pick_uv)
    cycle._attempted.append(Attempt(result.identity, None, 'ok', 'previous'))
    again = mode.fine(fine_frame)['fine_result']
    assert again.status == 'ok' and again.pick_uv[1] > 110
    rejected = mode.fine(frame(image, candidates[:1], cycle))['fine_result']
    assert rejected.status == 'fine_rejected' and '已尝试' in rejected.reason


def test_retry_remerges_relaxed_foreign_with_legacy(monkeypatch):
    image = blank()
    points = np.float32([(10, 10), (289, 10), (289, 169), (10, 169)])
    location = WindowLocation(points, points, 'markers', 8, 0.)
    target = SimpleNamespace(target=SimpleNamespace(xyz=(.0, -.15, 26.2)))
    cycle = SimpleNamespace(current_target=lambda: target, is_attempted=lambda _: False)
    # 首轮的暗段不足 0.8 mm。补检发现同一段连续的色芯后才通过。
    seed = rect(image, (135, 83), (163, 87))
    rect(image, (120, 83), (168, 87), (45, 80, 125))
    legacy = pixel_candidate((seed.box[0] - 11, seed.box[1] - 11, seed.box[2] - 11, seed.box[3] - 11))
    color = pixel_candidate((120, 83, 169, 88))
    obj = ForeignObject('brown', color.bbox, .8, .1, .4, .3, contour=color.polygon)
    detect = Mock(side_effect=lambda *a, relaxed=False, **k: (obj,) if relaxed else ())
    monkeypatch.setattr('nest_clear.vision.modes.small.detect_foreign', detect)
    cfg = vision()
    settings = replace(cfg.small_hair_settings, objects=replace(CFG, ridge_min_response=1.))
    cfg = replace(cfg, small_hair=settings, foreign_detector=replace(cfg.foreign_detector, enabled=True,
                                                pick=replace(cfg.foreign_detector.pick, enabled=True)))
    result = SmallHairMode(cfg).fine(frame(image, [legacy], cycle, location))
    assert result['fine_roi']['relaxed'] and detect.call_count == 2
    assert len(result['observations']) == 1 and result['fine_result'].status == 'ok'
    assert result['foreign'] == () and len(result['foreign_detections']) == 1


def test_fine_gate_radius_uses_outline_and_leaves_coarse_gate_outside():
    image = blank()
    near = rect(image, (185, 86), (235, 89), (165, 165, 165))
    far = rect(image, (140, 23), (185, 26))
    a, b = observe(image, [(near, False), (far, False)], near=((0., 0., 26.2), 1.))
    assert a.candidate.identity_uv[0] > 190 and a.reason is None
    assert b.reason == 'tiny'


def test_fine_equal_mask_distance_prefers_deeper_object():
    image = blank()
    top = rect(image, (120, 80), (180, 84), (160, 160, 160))
    bottom = rect(image, (120, 96), (180, 100))
    cycle = SimpleNamespace(is_attempted=lambda _: False)
    candidates = observe(image, [(top, False), (bottom, False)], near=((0., 0., 26.2), 2.))
    result = SmallHairMode(vision())._choose_fine(frame(image, [], cycle), candidates, ((0., 0., 26.2), 2.))
    assert result.status == 'ok' and result.pick_uv[1] > 90


def test_green_yellow_not_duplicated_and_other_view_visible():
    image = blank()
    green = rect(image, (30, 50), (100, 54))
    small = rect(image, (160, 82), (170, 89))
    a, b = observe(image, [(green, True), (green, False), (small, True), (small, False)])
    assert a.reason is None and b.reason == 'tiny'
    assert select_coarse_boxes([a, b], (), lambda _: True) == [(a.candidate.bbox, 'pick'), (b.candidate.bbox, 'foreign')]
    a.status = 'other_view'
    assert select_coarse_boxes([a, b], (), lambda _: True)[0] == (a.candidate.bbox, 'pick')


@pytest.mark.parametrize('bad', [None, {'invalid': 1}, {'min_depth': False}, {'pick_min_span_mm': 0},
                                 {'fine_min_span_mm': 1.6}, {'fine_min_depth': .2}, {'depth_percentile': 140},
                                 {'depth_ring_inner_mm': .5}, {'show_min_depth': .16},
                                 {'ridge_sigmas_mm': []}, {'ridge_sigmas_mm': [.1, .04]},
                                 {'ridge_window_mm': float('inf')}, {'ridge_max_growth': 1}])
def test_config_rejects_invalid_geometry_and_depth(bad):
    with pytest.raises(GuardError, match=r'vision\.small_hair\.objects'):
        _small_objects_config(bad)
