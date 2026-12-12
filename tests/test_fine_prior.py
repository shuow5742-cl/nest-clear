"""验证小毛精拍先验的投影对齐、身份确认、局部放宽、引导提取及关闭等价性。"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.config import FinePriorConfig, VisionConfig, load_config
from nest_clear.flow.work_cycle import WorkCycle
from nest_clear.guard import GuardError
from nest_clear.vision import fine_prior
from nest_clear.vision.film_window import WindowLocation, crop_window
from nest_clear.vision.geometry import Calibration, pixel_to_module
from nest_clear.vision.hair import HairCandidate, HairDetectConfig
from nest_clear.vision.modes.frame import HairFrame
from nest_clear.vision.modes.small import SmallHairMode
from nest_clear.vision.small_objects import Mask, _depth, observe

ROOT = Path(__file__).resolve().parents[1]
SCALE = 0.0262
POSE = (0., 0., 0.)
CAL = Calibration(np.array([[1000., 0., 300.], [0., 1000., 300.], [0., 0., 1.]]),
                  np.zeros(5), np.eye(3), np.zeros(3), 26.2)


def _textured_background(shape=(600, 600, 3), seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(210, 18, shape[:2]).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3.0)
    base = np.clip(210 + (smooth - 210) * 1.8, 175, 240).astype(np.uint8)
    return np.repeat(base[:, :, None], 3, axis=2)


def _vision_cfg(prior_cfg: FinePriorConfig):
    base = load_config(ROOT / 'config/nest_clear.yaml').vision
    small = replace(base.small_hair, fine_prior=prior_cfg,
                    objects=replace(base.small_hair.objects, classifier_enabled=False))
    return replace(base, small_hair=small, ignore_regions_px=(),
                   foreign_detector=replace(base.foreign_detector, enabled=False),
                   exposure_gate=replace(base.exposure_gate, shadow_record=False))


def _frame(image, candidates, cycle, cfg):
    inset = np.float32([(10, 10), (image.shape[1] - 11, 10),
                        (image.shape[1] - 11, image.shape[0] - 11), (10, image.shape[0] - 11)])
    location = WindowLocation(inset, inset, "markers", 8, 0.)
    return HairFrame(image, POSE, CAL, None, location, lambda _patch: candidates,
                     cfg.small_hair_settings.hair_detector, lambda: SCALE * 1000,
                     lambda _p: False, lambda _o: None, lambda _o, _r: None, cycle)


def _poly_candidate(x0, y0, x1, y1, source='cv-line'):
    p = ((x0 + x1) / 2, (y0 + y1) / 2)
    poly = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return HairCandidate(p, None, poly, (x0, y0, x1, y1), p, 0, 0, None, None, None, source)


def test_capture_and_align_recovers_synthetic_translation():
    cfg = FinePriorConfig(enabled=True, min_ncc=0.30, min_peak_gap=0.02)
    coarse = _textured_background()
    cv2.line(coarse, (260, 300), (340, 300), (70, 70, 70), 5)
    core_pixels = np.full((5, 81), 255, np.uint8)
    from nest_clear.vision.hair.steps import CoreMask
    core = CoreMask((260, 298, 341, 303), core_pixels.tobytes())
    xyz = pixel_to_module(300., 300., POSE, CAL)
    prior = fine_prior.capture(fine_prior.grayscale(coarse), core, (300., 300.),
                               xyz, POSE, CAL, SCALE, cfg)
    assert prior is not None

    dx, dy = 14, -10
    fine = np.roll(coarse, shift=(dy, dx), axis=(0, 1))
    reg = fine_prior.align(prior, fine, POSE, CAL, SCALE, cfg)
    assert reg.confident is True
    assert reg.ncc is not None and reg.ncc > 0.85
    assert reg.peak_gap is not None and reg.peak_gap > 0.1
    assert reg.offset_mm == pytest.approx((dx * SCALE, dy * SCALE), abs=0.03)
    assert reg.mask is not None
    # 对齐后先验掩膜中心应跟随平移到 (314, 290)。
    cx = (reg.mask.box[0] + reg.mask.box[2]) / 2
    cy = (reg.mask.box[1] + reg.mask.box[3]) / 2
    assert (cx, cy) == pytest.approx((300 + dx, 300 + dy), abs=1.5)


def test_flat_texture_falls_back_to_unconfident_projection():
    cfg = FinePriorConfig(enabled=True, min_ncc=0.30, min_peak_gap=0.02)
    flat = np.full((600, 600, 3), 210, np.uint8)
    from nest_clear.vision.hair.steps import CoreMask
    core = CoreMask((260, 298, 341, 303), np.full((5, 81), 255, np.uint8).tobytes())
    xyz = pixel_to_module(300., 300., POSE, CAL)
    prior = fine_prior.capture(fine_prior.grayscale(flat), core, (300., 300.),
                               xyz, POSE, CAL, SCALE, cfg)
    reg = fine_prior.align(prior, flat, POSE, CAL, SCALE, cfg)
    assert reg.confident is False
    assert reg.mask is not None and reg.band is not None


def test_identity_rejects_wrong_neighbor_and_recovers_or_rejects_cleanly():
    cfg = FinePriorConfig(enabled=True, min_ncc=0.30, min_peak_gap=0.02)
    vcfg = _vision_cfg(cfg)
    mode = SmallHairMode(vcfg)
    coarse_img = _textured_background()
    # 模板周边（> band_mm，在 ±1.37 mm 模板内）放稳定背景纹理，保证目标消失时仍可置信对齐。
    for pt in ((262, 265), (300, 265), (338, 265), (262, 332), (300, 332), (338, 332)):
        cv2.circle(coarse_img, pt, 8, (80, 80, 80), -1)
    fine_img = coarse_img.copy()
    cv2.line(coarse_img, (250, 300), (350, 300), (110, 110, 110), 4)
    c_obs, = [o for o in mode.coarse(_frame(coarse_img, [_poly_candidate(250, 298, 351, 302)],
                                           WorkCycle([POSE], lambda x, p: p, lambda x: (x, x), vcfg), vcfg))['observations']
              if o.status == 'eligible']
    assert c_obs.fine_prior is not None

    # 精拍图里目标完全被擦除，只剩 1.3 mm 外另一根清晰暗毛；不得误扎旁毛。
    cv2.line(fine_img, (260, 360), (350, 360), (60, 60, 60), 5)
    cycle = SimpleNamespace(current_target=lambda: c_obs, is_attempted=lambda *_: False)
    res = mode.fine(_frame(fine_img, [_poly_candidate(260, 358, 351, 363)], cycle, vcfg))['fine_result']
    assert res.status == 'fine_rejected'
    assert '先验带内未找到同一根毛' in res.reason
    assert res.prior_diagnostics is not None
    assert res.prior_diagnostics.branch == 'prior_rejected'
    assert res.prior_diagnostics.registration.confident is True


def test_guided_extraction_recovers_unextracted_target_instead_of_neighbor():
    cfg = FinePriorConfig(enabled=True, min_ncc=0.30, min_peak_gap=0.02)
    vcfg = _vision_cfg(cfg)
    mode = SmallHairMode(vcfg)
    coarse_img = _textured_background()
    cv2.line(coarse_img, (250, 300), (350, 300), (110, 110, 110), 4)
    c_obs, = [o for o in mode.coarse(_frame(coarse_img, [_poly_candidate(250, 298, 351, 302)],
                                           WorkCycle([POSE], lambda x, p: p, lambda x: (x, x), vcfg), vcfg))['observations']
              if o.status == 'eligible']

    # 精拍图里目标仍在 (250..350, 300)，但检测器漏检，只报了 1.3 mm 外的旁毛候选。
    fine_img = coarse_img.copy()
    cv2.line(fine_img, (260, 350), (350, 350), (60, 60, 60), 5)
    cycle = SimpleNamespace(current_target=lambda: c_obs, is_attempted=lambda *_: False)
    res = mode.fine(_frame(fine_img, [_poly_candidate(260, 348, 351, 353)], cycle, vcfg))['fine_result']
    assert res.status == 'ok'
    assert abs(res.pick_uv[1] - 300) <= 3
    assert res.prior_diagnostics.branch == 'prior_guided'
    assert 'guided_extraction' in res.prior_diagnostics.relaxed


def test_relaxation_applies_only_to_confirmed_target_and_clips_pick():
    cfg = FinePriorConfig(enabled=True, min_ncc=0.30, min_peak_gap=0.02)
    vcfg = _vision_cfg(cfg)
    mode = SmallHairMode(vcfg)
    img = np.full((600, 600, 3), 215, np.uint8)
    # 构造带斑点纹理区以便二维对齐置信（避免纯水平直线平移对称）。
    rng = np.random.default_rng(7)
    patch_noise = rng.normal(0, 20, (600, 600)).astype(np.float32)
    img[:] = np.clip(215 + cv2.GaussianBlur(patch_noise, (0, 0), 3.0), 165, 245).astype(np.uint8)[:, :, None]
    for pt in ((245, 272), (285, 272), (245, 326), (285, 326)):
        cv2.circle(img, pt, 6, (150, 150, 150), -1)

    # 粗拍目标是 y=300 上 220..310（~2.36 mm）的毛；精拍向右延伸到 390（原扎点在先验带外），测试扎点裁剪。
    cv2.line(img, (220, 300), (310, 300), (140, 140, 140), 4)
    c_obs, = [o for o in mode.coarse(_frame(img, [_poly_candidate(220, 298, 311, 302)],
                                           WorkCycle([POSE], lambda x, p: p, lambda x: (x, x), vcfg), vcfg))['observations']
              if o.status == 'eligible']

    # 精拍图中，目标向右延伸到 390（原扎点 ~305 之后移出先验带），且在 y=340 有两段分离的浅短片段（未确认）。
    fine_img = img.copy()
    cv2.line(fine_img, (220, 300), (390, 300), (140, 140, 140), 4)
    cv2.line(fine_img, (230, 340), (250, 340), (173, 173, 173), 4)
    cv2.line(fine_img, (258, 340), (278, 340), (173, 173, 173), 4)
    # 同时构造纯碎片归并测试（observe 直接测）：确认碎片合并，未确认碎片不合并。
    reg = fine_prior.align(c_obs.fine_prior, fine_img, POSE, CAL, SCALE, cfg)
    assert reg.confident
    frag1 = Mask((230, 298, 250, 302), np.full((4, 20), 255, np.uint8))  # ~0.52mm
    frag2 = Mask((258, 298, 278, 302), np.full((4, 20), 255, np.uint8))  # gap 8px = 0.21mm < 0.30mm
    unconf1 = Mask((230, 338, 250, 342), np.full((4, 20), 255, np.uint8))
    unconf2 = Mask((258, 338, 278, 342), np.full((4, 20), 255, np.uint8))
    notes = {}
    obs_list = observe(fine_img, [(frag1, False), (frag2, False), (unconf1, False), (unconf2, False)],
                       None, SCALE, vcfg.small_hair.objects, vcfg.small_hair.hair_detector,
                       POSE, CAL, near=(c_obs.target.xyz, 2.0), prior=(reg, cfg), relaxed_out=notes)
    eligible = [o for o in obs_list if o.reason is None]
    assert len(eligible) == 1
    assert eligible[0].rank_value > 1.0
    assert 'fragment_merge' in notes[id(eligible[0].candidate)]
    # 未确认的 y=340 两段未被合并，且因未确认不被放宽。
    assert all(o.reason is not None for o in obs_list if o.candidate is not eligible[0].candidate)

    # 验证候选∩膨胀先验约束：延伸到 390 时，扎点落在先验带内。
    cycle = SimpleNamespace(current_target=lambda: c_obs, is_attempted=lambda *_: False)
    res = mode.fine(_frame(fine_img, [_poly_candidate(220, 298, 391, 302)], cycle, vcfg))['fine_result']
    assert res.status == 'ok'
    assert fine_prior.pick_constraint(reg.band, np.ones((1, 1), np.uint8),
                                      round(res.pick_uv[0]), round(res.pick_uv[1])).any()

    # 验证吸光放宽 (0.08 <= depth < 0.10) 只对已确认目标生效，对未确认旁毛不生效；且对齐不置信时不放宽。
    shallow_img = img.copy()
    cv2.line(shallow_img, (220, 300), (310, 300), (173, 173, 173), 4)
    cv2.line(shallow_img, (220, 355), (310, 355), (173, 173, 173), 4)
    c_shallow = Mask((220, 298, 311, 302), np.full((4, 91), 255, np.uint8))
    u_shallow = Mask((220, 353, 311, 357), np.full((4, 91), 255, np.uint8))
    d_c = _depth(shallow_img, c_shallow, 3, 10, 80)
    d_u = _depth(shallow_img, u_shallow, 3, 10, 80)
    assert 0.08 <= d_c < 0.10 and 0.08 <= d_u < 0.10
    shallow_obs = observe(shallow_img, [(c_shallow, False), (u_shallow, False)],
                          None, SCALE, vcfg.small_hair.objects, vcfg.small_hair.hair_detector,
                          POSE, CAL, near=(c_obs.target.xyz, 2.0), prior=(reg, cfg))
    assert [o.reason for o in shallow_obs] == [None, 'pale']
    unconf_reg = replace(reg, confident=False)
    unconf_obs = observe(shallow_img, [(c_shallow, False), (u_shallow, False)],
                         None, SCALE, vcfg.small_hair.objects, vcfg.small_hair.hair_detector,
                         POSE, CAL, near=(c_obs.target.xyz, 2.0), prior=(unconf_reg, cfg))
    assert all(o.reason == 'pale' for o in unconf_obs)


def test_disabled_matches_no_prior_behavior_and_work_cycle_events():
    cfg_on = _vision_cfg(FinePriorConfig(enabled=True, min_ncc=0.30, min_peak_gap=0.02))
    cfg_off = _vision_cfg(FinePriorConfig(enabled=False))
    img = _textured_background()
    cv2.line(img, (250, 300), (350, 300), (60, 60, 60), 5)
    cands = [_poly_candidate(250, 298, 351, 303)]

    mode_off = SmallHairMode(cfg_off)
    c_off = mode_off.coarse(_frame(img, cands, WorkCycle([POSE], lambda x, p: p, lambda x: (x, x), cfg_off), cfg_off))
    assert all(o.fine_prior is None for o in c_off['observations'])

    # 即使 target 携带了 fine_prior，enabled=False 时也不产出 prior_diagnostics。
    mode_on = SmallHairMode(cfg_on)
    c_on = mode_on.coarse(_frame(img, cands, WorkCycle([POSE], lambda x, p: p, lambda x: (x, x), cfg_on), cfg_on))
    target_with_prior = [o for o in c_on['observations'] if o.status == 'eligible'][0]
    cycle = SimpleNamespace(current_target=lambda: target_with_prior, is_attempted=lambda *_: False)
    f_off = mode_off.fine(_frame(img, cands, cycle, cfg_off))['fine_result']
    assert f_off.prior_diagnostics is None

    # 开启时，WorkCycle.on_fine 会在事件中记录 fine_prior 诊断。
    f_on = mode_on.fine(_frame(img, cands, cycle, cfg_on))['fine_result']
    assert f_on.prior_diagnostics is not None
    wc = WorkCycle([POSE], lambda x, p: p, lambda x: (x, x), cfg_on)
    wc.start()
    wc.on_coarse(POSE, [target_with_prior])
    reply = wc.on_fine(POSE, f_on)
    assert 'fine_prior' in reply.event
    assert reply.event['fine_prior']['branch'] == f_on.prior_diagnostics.branch


@pytest.mark.parametrize('mutate', [
    lambda fp: fp.__setitem__('min_ncc', 1.2),
    lambda fp: fp.__setitem__('min_depth', 0.2),
    lambda fp: fp.__setitem__('peak_exclusion_mm', 1.5),
    lambda fp: fp.__setitem__('enabled', 'yes'),
])
def test_fine_prior_config_validation(tmp_path, mutate):
    data = yaml.safe_load((ROOT / 'config/nest_clear.yaml').read_text())
    mutate(data['vision']['small_hair']['fine_prior'])
    path = tmp_path / 'bad_prior.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match='fine_prior'):
        load_config(path)
