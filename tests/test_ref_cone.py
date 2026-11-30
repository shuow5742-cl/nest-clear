from pathlib import Path

import cv2
import numpy as np
import pytest

from nest_clear.tooltip.ref_cone import RefConeConfig, RefConeDetector, RefConeResult
from nest_clear.tooltip.ref_cone_gap import RefConeGapPair, measure_gap, vertical_scale_from_dv_dz
from nest_clear.tooltip.trident import TridentResult


def make_scene(gap, sigma, *, tilt=0, needle_width=7, needle_offset=0, width=21):
    """Rasterize in the cone frame with supersampling for known subpixel truth."""
    h, w = 360, 500
    tip = np.array([252.25, 228.4])
    down = np.array([np.sin(tilt), np.cos(tilt)])
    across = np.array([down[1], -down[0]])
    scale = 4
    y, x = (np.indices((h * scale, w * scale), dtype=np.float32) + .5) / scale - .5
    u, v = x - tip[0], y - tip[1]
    cross = u * across[0] + v * across[1]
    depth = u * down[0] + v * down[1]
    bright_spots = np.exp(-(((x % 65) - 32)**2 + ((y % 63) - 31)**2) / 350)
    background = 216 + 38 * bright_spots
    cone = (depth >= 0) & (abs(cross) <= width / 2 + .58 * depth)
    needle = (depth <= -gap) & (abs(cross - needle_offset) <= needle_width / 2) & (depth >= -280)
    bars = (abs(x - 36) < 13) | (abs(x - 451) < 21)
    scene = np.where(cone, 60 + 13 * np.sin(depth * .29) + 8 * np.sin(cross),
                     np.where(needle | bars, 35, background)).astype(np.float32)
    scene = cv2.resize(scene, (w, h), interpolation=cv2.INTER_AREA)
    if sigma:
        scene = cv2.GaussianBlur(scene, (0, 0), sigma)
    scene += np.random.default_rng(223).normal(0, 1.8, scene.shape)
    return np.clip(scene, 0, 255).astype(np.uint8), tip, down


@pytest.mark.parametrize('gap,sigma,tilt,tolerance', [
    (90, 0, 0, .5), (25, .6, .08, .5), (12, 2.2, -.06, 1), (2, .3, 0, .5),
])
def test_cone_subpixel(gap, sigma, tilt, tolerance):
    image, tip, down = make_scene(gap, sigma, tilt=tilt)
    result = RefConeDetector(RefConeConfig(roi=(75, 180, 420, 360))).detect(image)
    assert result.ok and result.gap_resolvable, result
    assert np.linalg.norm(result.point_uv - tip) <= tolerance
    assert result.axis_direction == pytest.approx(-down, abs=.005)
    assert result.half_angle_deg == pytest.approx(np.degrees(np.arctan(.58)), abs=.5)
    assert result.platform_width_px == pytest.approx(21, abs=1.5)
    assert max(result.side_rms_px) < .6
    assert result.edge_width_px > 0 and result.contrast > 100 and result.elapsed_ms > 0


@pytest.mark.parametrize('gap,sigma', [(2, 1.7), (-2, .6)])
def test_unresolved_gap_uses_shoulders(gap, sigma):
    image, tip, _ = make_scene(gap, sigma)
    cone = RefConeDetector().detect(image)
    assert cone.ok and np.linalg.norm(cone.point_uv - tip) <= 1, cone
    assert not cone.gap_resolvable and '相连' in cone.diagnostic
    result = measure_gap(TridentResult(point_uv=(252, 225), status='精定位'), cone, .0135)
    assert not result.ok and result.gap_z_mm is None


def test_off_axis_contact_is_rejected_for_gap():
    image, tip, _ = make_scene(-2, .6, needle_width=4, needle_offset=8)
    cone = RefConeDetector().detect(image)
    assert cone.ok and np.linalg.norm(cone.point_uv - tip) <= 1, cone
    assert not cone.gap_resolvable and '相连' in cone.diagnostic


def test_fully_hidden_platform_is_rejected():
    image, _, _ = make_scene(-2, .6, needle_width=32)
    cone = RefConeDetector().detect(image)
    assert not cone.ok and '不可分辨' in cone.diagnostic


def test_gap_projection_scales_and_consistency():
    cone = RefConeResult(ok=True, gap_resolvable=True, point_uv=(10, 20), axis_direction=(.6, -.8))
    tip = TridentResult(point_uv=(13, 14), status='精定位')
    front = measure_gap(tip, cone, vertical_scale_from_dv_dz(-75))
    side = measure_gap(tip, cone, .014)
    assert front.axis_gap_px == pytest.approx(6.6)
    assert front.axis_gap_mm == pytest.approx(.088)
    assert front.gap_z_mm == pytest.approx(.08)
    assert front.mode == '比例尺模式'
    assert measure_gap(TridentResult(point_uv=(10, 25), status='精定位'), cone, .01).axis_gap_px == -4
    pair = RefConeGapPair(front, side)
    assert pair.difference_mm == pytest.approx(-.004)
    assert pair.agrees(.005) and not pair.agrees(.003)
    rejected = measure_gap(TridentResult(point_uv=(13, 14), status='粗定位'), cone, .014)
    assert not rejected.ok and RefConeGapPair(front, rejected).difference_mm is None


@pytest.mark.parametrize('view', ['front', 'side'])
def test_real_cone_smoke(view):
    frame = (Path('/home/shuow/nest-clear-field/20261130_cone_capture/formal2')
             / f'000121_224607.925_{view}.png')
    if not frame.is_file():
        pytest.skip('实拍数据未随仓库分发')
    cone = RefConeDetector().detect(cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE))
    assert cone.ok and cone.gap_resolvable, cone
    expected = {'front': (962, 814), 'side': (807, 830)}[view]
    assert cone.point_uv == pytest.approx(expected, abs=3)


@pytest.mark.parametrize('view,column', [('front', 0), ('side', 1)])
def test_jacobian_observable_subblock_removes_lateral_motion(view, column):
    j = np.array([[68., 4., 9.], [7., 0., -72.]])
    j[:, column] = (76., 12.)
    cone = RefConeResult(ok=True, gap_resolvable=True, point_uv=(300, 410), axis_direction=(0, -1))
    for lateral in (-1.5, 1.5):
        uv = np.asarray(cone.point_uv) + j[:, (column, 2)] @ (lateral, .7)
        tip = TridentResult(point_uv=tuple(uv), status='精定位')
        gap = measure_gap(tip, cone, 1/72, view=view, jacobian=j)
        assert gap.mode == '雅可比模式'
        assert gap.gap_z_mm == pytest.approx(.7)
        assert abs(gap.axis_gap_mm - gap.gap_z_mm) > .2
    j[:, column] = j[:, 2]
    assert not measure_gap(tip, cone, 1/72, view=view, jacobian=j).ok


def test_guard_aggregates_tip_and_cone_across_frames():
    from nest_clear.baseline.ref_cone_guard import measure_ref_cone

    open_image, _, _ = make_scene(20, .6)
    touching_image, _, _ = make_scene(-2, .6)

    # 5 帧中仅有 1 帧异常（第 3 帧或第 5 帧），不误拦，仍按多帧汇总结果通过
    cameras_single_glitch = {'front': [open_image, open_image, touching_image, open_image, open_image], 'side': [open_image] * 5}
    tips_single_glitch = {
        'front': {'uv': [252.0, 208.4], 'identified_frames': 4, 'frame_uvs': [[252., 208.4]] * 4 + [None]},
        'side': {'uv': [252.0, 208.4], 'identified_frames': 5, 'frame_uvs': [[252., 208.4]] * 5},
    }
    ok_result = measure_ref_cone(cameras_single_glitch, tips_single_glitch, {'front': .0135, 'side': .0135})
    assert ok_result.front.cone.ok and ok_result.front.mm == pytest.approx(.27, abs=.005)
    assert ok_result.side.mm == pytest.approx(.27, abs=.005)

    # 3/5 帧相连则拦截并报告原因
    cameras_touching = {'front': [open_image, touching_image, touching_image, touching_image, open_image], 'side': [open_image] * 5}
    bad_result = measure_ref_cone(cameras_touching, tips_single_glitch, {'front': .0135, 'side': .0135})
    assert bad_result.front.cone.ok and bad_result.front.mm is None
    with pytest.raises(ValueError, match='相连'):
        bad_result.minimum(.05)

    # 仅 2/5 帧针尖成功时，守卫返回包含成功帧数的原因
    tips_2_of_5 = {
        'front': {'uv': None, 'identified_frames': 2, 'frame_uvs': [[252., 208.4], [252., 208.4], None, None, None]},
        'side': {'uv': [252.0, 208.4], 'identified_frames': 5, 'frame_uvs': [[252., 208.4]] * 5},
    }
    insufficient = measure_ref_cone({'front': [open_image] * 5, 'side': [open_image] * 5}, tips_2_of_5, {'front': .0135, 'side': .0135})
    assert insufficient.front.mm is None
    assert '未识别到可靠针尖' in insufficient.front.reason and '2/5' in insufficient.front.reason


def test_platform_highest_preserves_wide_bump_and_rejects_single_column():
    image, nominal, _ = make_scene(90, 0)
    detector = RefConeDetector()
    flat = detector.detect(image)

    dusty = image.copy()
    dusty[227:230, 244:248] = 65  # four columns inside the left edge of the platform
    raised = detector.detect(dusty)
    assert raised.ok and raised.gap_resolvable
    assert raised.median_point_uv[1] == pytest.approx(nominal[1], abs=.35)
    assert raised.point_uv[1] == pytest.approx(226.5, abs=.35)
    assert raised.point_uv[0] == pytest.approx(flat.point_uv[0], abs=.03)

    isolated = image.copy()
    isolated[225:230, 246] = 65
    single = detector.detect(isolated)
    assert single.ok and single.gap_resolvable
    assert single.point_uv == pytest.approx(flat.point_uv, abs=.2)
