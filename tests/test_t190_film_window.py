"""正常挑毛的菲林内框合成测试和离线实拍回归。"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.config import _film_window_config, load_config
from nest_clear.flow.picking import record_detection
from nest_clear.guard import GuardError
from nest_clear.vision import film_window
from nest_clear.vision.film_window import WindowError, WindowLocation, WindowShift, crop_window, rectangle, restore_candidate
from nest_clear.vision.fine import FineResult, select_fine_target
from nest_clear.vision.geometry import Calibration, load_calibration, scale_um_per_px
from nest_clear.vision.hair import HairCandidate
from nest_clear.workers.vision import HairDetector, VisionWorker


FIELD = Path("/home/shuow/nest-clear-field/film_window")
COARSE = (160.0148, 0.0029, -3.00006)
FINE = (136.4787, -1.2656, -3.00006)
ORIGIN = (0., 0., 0.)


@pytest.fixture(scope="module")
def vision_config():
    config = load_config("config/nest_clear.yaml").vision
    return replace(config, exposure_gate=replace(config.exposure_gate, shadow_record=False))


def make_worker(vision, cal, camera_z=0., live_scale=False):
    detector = HairDetector(vision.hair_detector, cal if live_scale else None, camera_z)
    return VisionWorker(detector, cal, 0., 30, vision)


def new_tray(**kwargs):
    return SimpleNamespace(tray="0001", film_mode=False, exposure_gate=False,
                           is_attempted=lambda _: False, **kwargs)


def execute(worker, cycle, image, pose=ORIGIN, action="coarse"):
    return worker.execute(dict(work_action=action, image=image, pose=pose, cycle=cycle))


def project(uv, rvec, tvec, cal):
    points = np.column_stack((uv, np.zeros(len(uv))))
    return cv2.projectPoints(points, rvec, tvec, cal.K, cal.distortion)[0].reshape(-1, 2)


def draw_marker(image, bitmap, target):
    left, top, width, height = cv2.boundingRect(target.astype(np.float32))
    if left < 0 or top < 0 or left + width > image.shape[1] or top + height > image.shape[0]:
        return
    roi = image[top:top+height, left:left+width]
    size = bitmap.shape[0] - .5
    source = np.float32([[-.5, -.5], [size, -.5], [size, size], [-.5, size]])
    matrix = cv2.getPerspectiveTransform(source, (target - [left, top]).astype(np.float32))
    cv2.warpPerspective(bitmap, matrix, (width, height), dst=roi, flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_TRANSPARENT)


@pytest.fixture(scope="module")
def synthetic(vision_config):
    cal = Calibration(np.array([[1500., 0., 1690.], [0., 1500., 1040.], [0., 0., 1.]]),
                      np.array([-.012, .001, .0001, -.0001, 0.]),
                      np.diag([1., -1., -1.]), np.array([0., 0., 97.]), 0.)
    rvec = np.array([np.pi - .015, .01, .005])
    rotation = cv2.Rodrigues(rvec)[0]
    tvec = np.array([0., 0., 100.]) - rotation @ [128.5, 63.5, 0.]
    layout = vision_config.film_window.layout_data
    image = np.full((2080, 3380), 220, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    for marker, uv in layout.marker_corners.items():
        target = project(uv, rvec, tvec, cal)
        bitmap = cv2.aruco.generateImageMarker(dictionary, marker, 96)
        draw_marker(image, bitmap, target)
    return SimpleNamespace(image=image, cal=cal, rvec=rvec, tvec=tvec, cutout=rectangle(layout.cutout))


def assert_corners(outline, corners, tolerance_px):
    for corner in corners:
        assert np.min(np.linalg.norm(outline - corner, axis=1)) <= tolerance_px


def test_distorted_corners_and_tray_pose(vision_config, synthetic, monkeypatch):
    frame = synthetic
    expected_scale = scale_um_per_px(frame.cal, frame.cal.plane_z, 0.)
    vision = replace(vision_config,
                     hair_detector=replace(vision_config.hair_detector, expected_um_per_px=expected_scale))
    worker = make_worker(vision, frame.cal, live_scale=True)
    monkeypatch.setattr(worker.detector, "detect", Mock(return_value=[]))
    tray = new_tray()
    first = execute(worker, tray, frame.image)
    reference = worker._film_window.fit_frame(frame.image, ORIGIN, frame.cal).film_pose
    tray.film_plan = SimpleNamespace(pose=reference, calibration_token=worker._film_calibration_token)
    assert first["film_window"]["source"] == "markers"
    assert first["film_window"]["markers"] >= 140
    assert first["film_window"]["shift_mm"] is None
    assert_corners(first["film_window_outline"].inner, project(frame.cutout, frame.rvec, frame.tvec, frame.cal), 1)

    # 本帧标记较少时仍直接定位，开盘参考位姿保持固定。
    partial = frame.image.copy()
    partial[:, :650] = 220
    second = execute(worker, tray, partial)
    assert second["film_window"]["source"] == "markers"
    assert second["film_window"]["markers"] < first["film_window"]["markers"]
    assert tray.film_plan.pose is reference

    pose = (5., -2., 0.2)
    blank = np.full_like(frame.image, 220)
    inferred = execute(worker, tray, blank, pose, "fine")
    assert inferred["film_window"]["source"] == "tray_pose"
    assert inferred["film_window"]["markers"] == 0
    assert inferred["film_window"]["shift_mm"] is None
    expected = project(frame.cutout, frame.rvec, frame.tvec - frame.cal.rotation.T @ pose, frame.cal)
    assert_corners(inferred["film_window_outline"].inner, expected, 1)

    worker.detector.detect.reset_mock()
    far = execute(worker, tray, blank, (400., 0., 0.), "fine")
    assert far["observations"] == []
    assert far["fine_result"].status == "fine_empty"
    assert far["film_window"]["area_ratio"] == 0
    worker.detector.detect.assert_not_called()

    with pytest.raises(GuardError, match="检出标记 0 个，残差 不可用") as error:
        execute(worker, new_tray(), blank)
    assert error.value.code == "FILM-WINDOW"
    execute(worker, tray, frame.image)
    worker.update_calibration(frame.cal)
    with pytest.raises(GuardError, match="FILM-WINDOW"):
        execute(worker, tray, blank)


def test_large_shift_uses_frame_window_without_limit(vision_config, synthetic, monkeypatch):
    frame = synthetic
    worker = make_worker(vision_config, frame.cal)
    window = worker._film_window
    monkeypatch.setattr(worker.detector, "detect", Mock(return_value=[]))
    fitted = window.fit_frame(frame.image, ORIGIN, frame.cal)
    reference = replace(fitted.film_pose, translation=fitted.film_pose.translation + [5., 0., 0.])
    tray = new_tray(film_plan=SimpleNamespace(pose=reference, calibration_token=worker._film_calibration_token))

    result = execute(worker, tray, frame.image)
    location = result["film_window_outline"]
    assert location.source == "markers"
    np.testing.assert_array_equal(location.inner, fitted.location.inner)
    np.testing.assert_array_equal(location.inset, fitted.location.inset)
    assert location.shift_mm > 1.5
    assert result["film_window"]["shift_mm"] == location.shift_mm

    with pytest.raises(WindowShift, match=rf"^内框可见边最大偏差 {location.shift_mm:.2f} mm，超过 1\.50 mm$"):
        window.locate(frame.image, ORIGIN, frame.cal, reference, tray_shift_mm=1.5)


@pytest.mark.parametrize("failed_step", ["prediction", "shift"])
def test_failed_shift_diagnostic_keeps_frame_window(vision_config, synthetic, monkeypatch, failed_step):
    frame = synthetic
    window = make_worker(vision_config, frame.cal)._film_window
    fitted = window.fit_frame(frame.image, ORIGIN, frame.cal)
    monkeypatch.setattr(window, "fit_frame", Mock(return_value=fitted))
    failure = Mock(side_effect=ValueError("测试用复核失败"))
    if failed_step == "prediction":
        monkeypatch.setattr(window, "_predict", failure)
    else:
        monkeypatch.setattr(film_window, "visible_edge_shift", failure)

    assert window.locate(frame.image, ORIGIN, frame.cal, fitted.film_pose) is fitted.location
    failure.assert_called_once()
    with pytest.raises(WindowError, match="同盘位姿推算失败：测试用复核失败"):
        window.locate(frame.image, ORIGIN, frame.cal, fitted.film_pose, tray_shift_mm=1.5)


def test_bad_residual_and_scale_fail_closed(vision_config, synthetic, monkeypatch):
    frame = synthetic
    strict = replace(vision_config.film_window, max_residual_px=0.00001)
    worker = make_worker(replace(vision_config, film_window=strict), frame.cal)
    detector = Mock()
    monkeypatch.setattr(worker.detector, "detect", detector)
    with pytest.raises(GuardError, match="残差超限") as error:
        execute(worker, new_tray(), frame.image)
    assert error.value.code == "FILM-WINDOW"
    detector.assert_not_called()

    wrong_scale = replace(frame.cal, translation=np.array([0., 0., 75.]))
    worker = make_worker(vision_config, wrong_scale)
    monkeypatch.setattr(worker.detector, "detect", detector)
    with pytest.raises(GuardError, match="尺度比超限"):
        execute(worker, new_tray(), frame.image)
    detector.assert_not_called()

    worker = make_worker(vision_config, frame.cal)
    monkeypatch.setattr(worker.detector, "detect", Mock(return_value=[]))
    tray = new_tray()
    execute(worker, tray, frame.image)
    reference = worker._film_window.fit_frame(frame.image, ORIGIN, frame.cal).film_pose
    tray.film_plan = SimpleNamespace(pose=reference, calibration_token=worker._film_calibration_token)
    worker._film_window.max_residual_px = strict.max_residual_px
    fallback = execute(worker, tray, frame.image)
    assert fallback["film_window"]["source"] == "tray_pose"
    assert fallback["film_window"]["residual_px"] > strict.max_residual_px


def test_crop_offsets_and_fine_guard(vision_config, synthetic, monkeypatch):
    frame = synthetic
    vision = replace(vision_config, big_fine_roi_mm=None,
                     big_review=replace(vision_config.big_review, enabled=False))
    worker = make_worker(vision, frame.cal)
    tray = new_tray(hair_mode="big")
    location = worker._film_window.locate(frame.image, ORIGIN, frame.cal)
    crop = crop_window(frame.image, location)
    assert crop.offset[0] > 0 and crop.offset[1] > 0
    assert np.all(crop.image == 220)
    x, y = 1690 - crop.offset[0], 1040 - crop.offset[1]
    local = HairCandidate((x, y), 0., ((x-20, y-5), (x+20, y-5), (x+20, y+5), (x-20, y+5)),
                          (x-20, y-5, x+21, y+6), (x+1, y+2), 40., 400, .3, .8, None, "test")
    monkeypatch.setattr(HairDetector, "detect", Mock(return_value=[local]))
    result = execute(worker, tray, frame.image)
    candidate = result["observations"][0].candidate
    assert candidate == restore_candidate(local, crop.offset)
    assert candidate.pick_uv == (1690, 1040)
    assert candidate.identity_uv == (1691, 1042)
    assert candidate.bbox == (1670, 1035, 1711, 1046)
    assert candidate.polygon == ((1670, 1035), (1710, 1035), (1710, 1045), (1670, 1045))

    select = Mock(return_value=FineResult("ok", candidate, (0., 0.), ORIGIN, box_candidate_count=1))
    monkeypatch.setattr("nest_clear.vision.modes.big.select_fine_target", select)
    rejected = execute(worker, tray, frame.image, action="fine")["fine_result"]
    assert select.call_args.args[0] is frame.image
    assert select.call_args.kwargs["film_mask"][0, 0] == 0
    assert rejected.status == "fine_rejected"
    assert rejected.target_xyz is None


def test_real_detector_ignores_same_hair_outside_window(vision_config, synthetic):
    frame = synthetic
    worker = make_worker(vision_config, frame.cal)
    tray = new_tray()
    center = tuple(np.rint(project(np.array([[128.5, 63.5]]), frame.rvec, frame.tvec, frame.cal)[0]).astype(int))
    outside = frame.image.copy()
    cv2.line(outside, (center[0] - 65, 90), (center[0] + 65, 98), 25, 5)
    assert execute(worker, tray, outside)["observations"] == []
    inside = outside.copy()
    cv2.line(inside, (center[0] - 65, center[1]), (center[0] + 65, center[1] + 8), 25, 5)
    result = execute(worker, tray, inside)
    assert any(np.linalg.norm(np.asarray(obs.candidate.pick_uv) - center) < 65
               for obs in result["observations"])


def test_color_fill_and_tiny_window():
    outline = np.float32([[3, 10], [10, 3], [17, 10], [10, 17]])
    window = WindowLocation(outline, outline, "markers", 8, 0.)
    image = np.full((20, 20, 3), 255, np.uint8)
    cv2.fillPoly(image, [outline.astype(np.int32)], (20, 80, 200))
    crop = crop_window(image, window)
    assert 0 < crop.area_ratio < 1
    assert np.all(crop.image == [20, 80, 200])
    assert np.all(crop.masked_image(image) == [20, 80, 200])
    tiny = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert crop_window(image, replace(window, inset=tiny)).image is None


def test_fine_repick_stays_in_mask(vision_config):
    pose = ORIGIN
    cal = Calibration(np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]),
                      np.zeros(5), np.diag([1., -1., -1.]), np.array([0., 0., 100.]), 0.)
    image = np.full((100, 100), 220, np.uint8)
    mask = np.zeros_like(image)
    mask[:, :49] = 255
    hair = HairCandidate((50, 50), 0., ((40, 47), (60, 47), (60, 53), (40, 53)),
                         (40, 47, 61, 54), (50, 50), 20, 120, .3, .8, None, "test")
    result = select_fine_target(image, [hair], pose, cal, box_half_mm=12,
                                is_attempted=lambda _: False, passes_gate=lambda _: True,
                                cfg=vision_config.hair_detector, film_mask=mask)
    assert result.status == "ok"
    assert 40 <= result.pick_uv[0] <= 48


def test_disabled_and_film_mode_dispatch(vision_config, synthetic, monkeypatch):
    frame = synthetic
    disabled = replace(vision_config, film_window=replace(vision_config.film_window, enabled=False))
    worker = make_worker(disabled, frame.cal)
    detect = Mock(return_value=[])
    monkeypatch.setattr(worker.detector, "detect", detect)
    tray = new_tray()
    result = execute(worker, tray, frame.image)
    assert detect.call_args.args[0] is frame.image
    assert set(result) == {"observations", "elapsed_ms", "um_per_px"}

    worker = make_worker(vision_config, frame.cal)
    monkeypatch.setattr(worker.detector, "detect", detect)
    result = execute(worker, tray, frame.image, action="repeat_align")
    assert "film_window" not in result
    assert detect.call_args.args[0] is frame.image
    detect.reset_mock()
    film_result = {"observations": [], "elapsed_ms": 1.}
    film = Mock(return_value=film_result)
    monkeypatch.setattr(worker, "_film_detect", film)
    tray.film_mode = True
    for stage in ("coarse", "fine", "repeat_align"):
        assert execute(worker, tray, frame.image, action=stage) is film_result
    assert film.call_count == 3
    detect.assert_not_called()


@pytest.mark.parametrize("settings", [
    None, {"enabled": 1}, {"layout": []}, {"margin_mm": -0.1}, {"min_markers": True},
    {"min_markers": 0}, {"max_residual_px": float("inf")}, {"max_residual_px": 0.},
    {"enabled": True, "layout": "missing.yaml"}, {"enabled": True, "layout": "invalid.yaml"}, {"unknown": False},
])
def test_invalid_configuration(tmp_path, settings):
    (tmp_path / "invalid.yaml").write_text("groups: []\n")
    with pytest.raises(GuardError, match="vision.film_window"):
        _film_window_config(settings, tmp_path / "nest_clear.yaml")


@pytest.mark.parametrize("settings, expected", [({}, None), ({"tray_shift_mm": None}, None),
                                                 ({"tray_shift_mm": 1.5}, 1.5)])
def test_tray_shift_configuration(tmp_path, settings, expected):
    assert _film_window_config(settings, tmp_path / "nest_clear.yaml").tray_shift_mm == expected


@pytest.mark.parametrize("value", [0, -1, True, "1.5", float("inf"), float("nan")])
def test_invalid_tray_shift_configuration(tmp_path, value):
    with pytest.raises(GuardError, match=r"vision\.film_window\.tray_shift_mm"):
        _film_window_config({"tray_shift_mm": value}, tmp_path / "nest_clear.yaml")


@pytest.mark.parametrize("include_null", [False, True])
def test_relocated_config_uses_packaged_layout(tmp_path, include_null):
    """复制生产配置后，省略布局字段或填 null 都可以从包内加载图纸。"""
    data = yaml.safe_load(Path("config/nest_clear.yaml").read_text(encoding="utf-8"))
    if not include_null:
        data["vision"]["film_window"].pop("layout")
    path = tmp_path / "relocated.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    settings = load_config(path, require_tools=False).vision.film_window
    assert settings.enabled and settings.layout is None
    assert settings.tray_shift_mm is None
    assert settings.layout_data.cutout == (25., 25., 232., 112.)
    assert len(settings.layout_data.marker_corners) == 412


def test_custom_layout_is_relative_to_config(tmp_path):
    """显式布局仍从配置目录读取，且实际应用自定义图纸。"""
    bundled = Path("src/nest_clear/vision/film_frame_layout.yaml")
    data = yaml.safe_load(bundled.read_text(encoding="utf-8"))
    data["cutout_uv_mm"][0] += 0.5
    layout = tmp_path / "custom.yaml"
    layout.write_text(yaml.safe_dump(data), encoding="utf-8")
    settings = _film_window_config({"enabled": True, "layout": layout.name}, tmp_path / "config.yaml")
    assert settings.layout == layout
    assert settings.layout_data.cutout == (25.5, 25., 232., 112.)


def test_detection_event_only_includes_active_window():
    data = {"task_id": 1, "request_func": 2, "capture_id": "000001", "actual": ORIGIN}
    bb = SimpleNamespace(read=data.__getitem__)
    events = Mock()
    cycle = SimpleNamespace(targets=[])
    ctx = SimpleNamespace(events=events)
    fields = {"source": "tray_pose", "markers": 0, "residual_px": None, "shift_mm": None,
              "area_ratio": .5, "elapsed_ms": 120.}
    record_detection(ctx, bb, cycle, {"film_window": fields}, "coarse", 0)
    assert events.emit.call_args.args == ("detection",)
    assert events.emit.call_args.kwargs["film_window"] == fields
    record_detection(ctx, bb, cycle, {}, "coarse", 0)
    assert "film_window" not in events.emit.call_args.kwargs


def test_field_regression(vision_config):
    paths = [next(FIELD.glob(f"{prefix}*.png"), None) for prefix in ("000001", "000002")]
    if any(path is None for path in paths) or not (FIELD / "camera.yaml").is_file():
        pytest.skip("缺少 T190 实拍图片或相机标定")
    cal = load_calibration(FIELD / "camera.yaml")
    worker = make_worker(vision_config, cal, COARSE[2], live_scale=True)
    tray = new_tray()
    coarse_reference = None
    for path, stage, pose in zip(paths, ("coarse", "fine"), (COARSE, FINE)):
        image = cv2.imread(str(path))
        assert image is not None
        result = execute(worker, tray, image, pose, stage)
        metrics = result["film_window"]
        observations = result["observations"]
        print(stage, metrics, "total_ms", result["elapsed_ms"], "candidates", len(observations))
        assert metrics["source"] == "markers"
        assert metrics["residual_px"] <= 1
        assert result["elapsed_ms"] < 3000
        assert observations
        window = result["film_window_outline"]
        for observation in observations:
            candidate = observation.candidate
            # 斜边附近的外接矩形角可以在内框外，检查真正参与识别和扎点的像素。
            core = candidate.core_mask
            if core is None:
                points = candidate.polygon
            else:
                y, x = np.nonzero(core.array())
                points = zip((x + core.bbox[0]).tolist(), (y + core.bbox[1]).tolist())
                assert core.contains(candidate.pick_uv)
            for point in points:
                assert cv2.pointPolygonTest(window.inset, point, False) >= 0
            assert window.contains(candidate.pick_uv)
        if stage == "coarse":
            coarse_reference = worker._film_window.fit_frame(image, pose, cal).film_pose
            continue

        empty = np.full(image.shape[:2], 220, np.uint8)
        inferred = worker._film_window.locate(empty, pose, cal, coarse_reference)
        assert inferred.source == "tray_pose"
        h, w = image.shape[:2]
        distances = []
        for source, other in ((window.inner, inferred.inner), (inferred.inner, window.inner)):
            visible = source[(source >= 0).all(axis=1) & (source < [w, h]).all(axis=1)]
            assert len(visible) > 0
            distances.extend(abs(cv2.pointPolygonTest(other, tuple(map(float, point)), True)) for point in visible)
        error_mm = max(distances) * scale_um_per_px(cal, cal.plane_z, pose[2]) / 1000
        print("maximum visible edge error (mm)", error_mm)
        assert error_mm <= .5
