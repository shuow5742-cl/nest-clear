import cv2
import numpy as np
import pytest
from nest_clear.tooltip.trident import TridentConfig, TridentTipDetector


def scene():
    y, x = np.indices((600, 600))
    image = np.clip(225 + 30*np.sin(x/18)*np.sin(y/17), 0, 255).astype(np.uint8)
    image[:, :70] = 0
    image[:, 530:] = 0
    cv2.rectangle(image, (250, 0), (350, 100), 20, -1)
    cv2.rectangle(image, (285, 100), (315, 400), 20, -1)
    for u, end in ((290, 440), (300, 450), (310, 445)):
        cv2.line(image, (u, 400), (u, end), 30, 3)
    return image


def test_geometry_and_definition():
    result = TridentTipDetector().detect(scene())
    assert result.point_uv is not None
    assert result.status in ('精定位', '粗定位')
    assert abs(result.point_uv[0] - 300) < 1
    assert abs(result.point_uv[1] - 452) < 2
    axis = result.axis
    d = np.array(axis['direction']); p = np.array(result.point_uv); o = np.array(axis['point'])
    far = np.array(result.farthest_prong_uv)
    assert abs(d[0]*(p-o)[1] - d[1]*(p-o)[0]) < 1e-8
    assert abs(np.dot(d, p-far)) < 1e-8


def test_gradient_falls_with_blur():
    image = scene(); detector = TridentTipDetector(); scores = []; esf_widths = []
    for sigma in (0, 1, 2, 3):
        blurred = cv2.GaussianBlur(image, (0, 0), sigma) if sigma else image
        r = detector.detect(blurred)
        assert r.point_uv is not None
        scores.append(r.sharpness['normalized_gradient'])
        esf_widths.append(r.sharpness['esf_width_px'])
    assert all(a > b for a, b in zip(scores, scores[1:]))
    assert all(a < b for a, b in zip(esf_widths, esf_widths[1:]))


def test_missing_and_invalid():
    result = TridentTipDetector().detect(np.full((600, 600), 255, np.uint8))
    assert result.status == '未识别' and result.point_uv is None
    with pytest.raises(ValueError):
        TridentTipDetector().detect(np.zeros((20, 20, 3), np.uint8))


def test_rolling_shutter_distortion_is_reported():
    image = scene()
    distorted = np.stack([np.roll(row, 8 if (y // 9) % 2 else -8)
                          for y, row in enumerate(image)])
    result = TridentTipDetector().detect(distorted)
    assert result.axis_rms_px > 2.0
    assert result.status != '精定位'
    assert '工具在动或画面畸变' in result.diagnostic


def test_sequence_quality_gates_motion_without_hiding_positions():
    detector = TridentTipDetector()
    image = scene()
    stable = detector.detect_sequence([image] * 5)
    assert all(r.status == '精定位' and '五帧一致性检查通过' in r.diagnostic for r in stable)
    moved = detector.detect_sequence([np.roll(image, i, axis=1) for i in range(5)])
    assert all(r.status == '粗定位' and '标准差超限' in r.diagnostic for r in moved)
    assert all(r.point_uv is not None for r in moved)
    with pytest.raises(ValueError):
        detector.detect_sequence([image])


def test_axis_rms_ignores_isolated_edge_artifacts():
    image = scene()
    detector = TridentTipDetector()
    reference = detector.detect(image)
    for y in (240, 270, 300):
        noisy = image.copy()
        cv2.rectangle(noisy, (315, y), (322, y + 2), 20, -1)
        result = detector.detect(noisy)
        assert abs(result.axis_rms_px - reference.axis_rms_px) < .02
        assert np.linalg.norm(np.asarray(result.point_uv) - reference.point_uv) < .1


def test_axis_uses_outer_edge_of_reflective_facet():
    frame = scene()
    frame[100:400, :][frame[100:400, :] > 100] = 250
    frame[100:400, 301:316] = 195
    result = TridentTipDetector().detect(frame)
    assert result.focused
    assert abs(result.point_uv[0] - 300) < .3
    assert result.edge_fit['right']['background_gray'] == pytest.approx(250)
    assert result.edge_fit['right']['tool_gray'] == pytest.approx(195)
    assert abs(result.edge_fit['right']['slope_du_dv']) < .001


@pytest.mark.parametrize('mirror', (False, True))
def test_narrow_bright_halo_does_not_pull_the_axis(mirror):
    frame = scene()
    shaft = frame[100:400]
    shaft[shaft > 100] = 250
    frame[170:400, 283:285] = 225
    if mirror:
        frame = frame[:, ::-1].copy()
    result = TridentTipDetector().detect(frame)
    assert result.focused
    expected = frame.shape[1] - 1 - 300 if mirror else 300
    assert abs(result.point_uv[0] - expected) < .25


def test_band_gradient_ignores_background_texture_near_shaft():
    detector = TridentTipDetector()
    clean = cv2.GaussianBlur(scene(), (0, 0), 2)
    textured = clean.copy()
    # Add strong dark/bright texture inside the 160px ROI and bright LED spots 4px outside the shaft (285..315).
    textured[120:410, 225:255] = 35
    textured[120:410, 345:375] = 35
    textured[120:410, 276:281] = 255
    textured[120:410, 320:325] = 255

    res_clean = detector.detect(clean, focus_roi_px=160)
    res_textured = detector.detect(textured, focus_roi_px=160)
    assert res_clean.focused and res_textured.focused
    assert res_textured.sharpness['band_gradient_p995'] == pytest.approx(
        res_clean.sharpness['band_gradient_p995'], rel=0.02
    )


def _blank_backlight():
    y, x = np.indices((600, 600))
    image = np.clip(225 + 30*np.sin(x/18)*np.sin(y/17), 0, 255).astype(np.uint8)
    image[:, :70] = 0
    image[:, 530:] = 0
    return image


def _draw_needle(image, cx, top_y, shaft_end=400, prong_end=450):
    cv2.rectangle(image, (cx - 15, top_y), (cx + 15, shaft_end), 20, -1)
    for du, end in ((-10, prong_end - 10), (0, prong_end), (10, prong_end - 5)):
        cv2.line(image, (cx + du, shaft_end), (cx + du, end), 30, 3)


def _draw_cone(image, cx=300, apex_y=470, half_base=70):
    pts = np.array([[cx, apex_y], [cx - half_base, 599], [cx + half_base, 599]], dtype=np.int32)
    cv2.fillPoly(image, [pts], 25)


def test_detached_shaft_not_touching_top():
    image = _blank_backlight()
    _draw_needle(image, 300, top_y=110)
    result = TridentTipDetector().detect(image)
    assert result.point_uv is not None
    assert result.focused
    assert abs(result.point_uv[0] - 300) < 1
    assert abs(result.point_uv[1] - 452) < 2

    # Configurable max_top_fraction rejects a shaft starting below the allowed upper band.
    strict = TridentTipDetector(TridentConfig(max_top_fraction=0.10)).detect(image)
    assert strict.point_uv is None and strict.status == '未识别'


def test_top_sleeve_separated_from_shaft_by_bright_glue():
    image = _blank_backlight()
    # Wide short sleeve at top edge, bright glue gap in between, detached shaft below, cone at bottom.
    cv2.rectangle(image, (250, 0), (350, 48), 20, -1)
    image[48:110, 275:325] = 245
    _draw_needle(image, 300, top_y=110)
    _draw_cone(image, cx=300, apex_y=500, half_base=65)
    result = TridentTipDetector().detect(image)
    assert result.point_uv is not None
    assert result.focused
    assert abs(result.point_uv[0] - 300) < 1
    assert abs(result.point_uv[1] - 452) < 2


@pytest.mark.parametrize('top_y', (0, 100))
def test_two_equal_length_needles_still_ambiguous(top_y):
    image = _blank_backlight()
    _draw_needle(image, 200, top_y=top_y)
    _draw_needle(image, 400, top_y=top_y)
    result = TridentTipDetector().detect(image)
    assert result.point_uv is None
    assert result.status == '未识别'
    assert '不唯一' in result.diagnostic


@pytest.mark.parametrize('apex_y', (470, 200))
def test_cone_only_without_needle_is_not_detected(apex_y):
    image = _blank_backlight()
    _draw_cone(image, cx=300, apex_y=apex_y, half_base=70)
    result = TridentTipDetector().detect(image)
    assert result.point_uv is None
    assert result.status == '未识别'
