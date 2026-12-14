"""T226 大毛提速改动的单测：批量投影、并行异物/连通域、LUT 一致性与后台渲染。"""
from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.config import BigForeignDetectorConfig, load_config
from nest_clear.guard import GuardError
from nest_clear.record.events import EventRecorder
from nest_clear.record.images import ImageArchive
from nest_clear.vision.film_window import WindowLocation, crop_window
from nest_clear.vision.geometry import Calibration, pixel_to_module, pixels_to_module
from nest_clear.vision.hair import HairCandidate, HairDetectConfig, core, scaled
from nest_clear.vision.hair_integration import measure, measure_batch
from nest_clear.vision.modes.big import BigHairMode
from nest_clear.vision.modes.big_foreign import _absorbance, _black, _colored, detect_foreign
from nest_clear.vision.modes.frame import HairFrame


def _sample_calibration() -> Calibration:
    k = np.array([[3200.0, 0.0, 640.0], [0.0, 3200.0, 480.0], [0.0, 0.0, 1.0]])
    dist = np.array([-0.04, 0.015, 0.0005, -0.0004, 0.002])
    theta = 0.012
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    return Calibration(k, dist, rot, np.array([1.2, -0.7, 0.4]), 26.2)


def test_pixels_to_module_matches_scalar_and_validates():
    cal = _sample_calibration()
    pose = (110.5, 75.2, -3.0)
    rng = np.random.default_rng(7)
    uv = rng.uniform(50.0, 1200.0, (40, 2))
    batched = pixels_to_module(uv, pose, cal)
    scalar = np.array([pixel_to_module(float(u), float(v), pose, cal) for u, v in uv])
    np.testing.assert_allclose(batched, scalar, rtol=0.0, atol=1e-12)
    assert pixels_to_module(np.empty((0, 2)), pose, cal).shape == (0, 3)

    with pytest.raises(GuardError, match="GEOMETRY-INTERSECTION"):
        pixels_to_module(np.array([[10.0, float("nan")]]), pose, cal)


def test_measure_batch_matches_measure_and_preserves_order():
    cal = _sample_calibration()
    pose = (100.0, 80.0, -3.0)
    cfg = HairDetectConfig()
    c1 = HairCandidate(
        (300.0, 240.0), 10.0,
        ((260, 230), (340, 230), (340, 250), (260, 250)),
        (260.0, 230.0, 340.0, 250.0), (300.0, 240.0),
        80.0, 1600, 0.45, 0.55, None, "cv-dark",
    )
    c2 = HairCandidate(
        (500.0, 360.0), None,
        ((495, 355), (505, 355), (505, 365), (495, 365)),
        (495.0, 355.0, 505.0, 365.0), (500.0, 360.0),
        10.0, 100, None, None, None, "foreign",
    )
    assert measure_batch([], pose, cal, cfg) == []
    batch = measure_batch([c1, c2], pose, cal, cfg)
    single = [measure(c1, pose, cal, cfg), measure(c2, pose, cal, cfg)]
    assert len(batch) == 2
    for b, s in zip(batch, single):
        assert (b.status, b.reason, b.candidate) == (s.status, s.reason, s.candidate)
        np.testing.assert_allclose(b.target.xyz, s.target.xyz, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(b.identity, s.identity, rtol=0.0, atol=1e-12)
        assert b.length == pytest.approx(s.length, abs=1e-12)
        assert b.area == pytest.approx(s.area, abs=1e-12)


def test_percentile_u8_and_parallel_map_chunks_preserve_exact_values_and_order():
    rng = np.random.default_rng(123)
    for size in (1, 2, 7, 64, 255, 256, 1500):
        arr = rng.integers(0, 256, size, dtype=np.uint8)
        for q in (50.0, 60.0, 90.0):
            assert core._percentile_u8(arr, q) == pytest.approx(float(np.percentile(arr, q)), abs=1e-12)

    img2d = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    for stride in (2, 4):
        view = img2d[::stride, ::stride]
        assert not view.flags.c_contiguous
        for q in (50.0, 60.0, 90.0):
            assert core._percentile_u8(view, q) == pytest.approx(float(np.percentile(view, q)), abs=1e-12)

    items = list(range(50))
    got = core._parallel_map_chunks(lambda x: x * x + 1, items, min_items=8)
    assert got == [x * x + 1 for x in items]


def test_crop_window_parallel_median_and_contiguous_mask():
    rng = np.random.default_rng(77)
    image = rng.integers(90, 200, (500, 700, 3), dtype=np.uint8)
    inset = np.float32([(40.3, 50.7), (640.2, 55.1), (635.9, 440.4), (42.1, 435.8)])
    loc = WindowLocation(inset, inset, "markers", 8, 0.0)
    crop = crop_window(image, loc)
    assert crop.image is not None and crop.fill is not None
    x, y = crop.offset
    h, w = crop.image.shape[:2]
    local_mask = crop.mask[y:y + h, x:x + w]
    expected_fill = np.median(image[y:y + h, x:x + w][local_mask != 0], axis=0).astype(np.uint8)
    np.testing.assert_array_equal(crop.fill, expected_fill)
    np.testing.assert_array_equal(crop.image[local_mask == 0], np.broadcast_to(expected_fill, crop.image[local_mask == 0].shape))
    np.testing.assert_array_equal(crop.image[local_mask != 0], image[y:y + h, x:x + w][local_mask != 0])


def test_merge_nearby_clumps_preserves_order_and_matches_full_dilation():
    cfg0 = load_config("config/nest_clear.yaml", require_tools=False).vision.big_hair_detector
    cfg = scaled(replace(cfg0, um_per_px=26.2))
    c1 = core.HairClump((20.0, 20.0), core._BBox(10, 16, 30, 24), [(10, 16), (30, 16), (30, 24), (10, 24)],
                        0.5, 160, object_type=core.HAIR_TYPE, pick_angle_deg=0.0, pick_method="cv-dark", thick_radius=2.0)
    c2 = core.HairClump((200.0, 200.0), core._BBox(190, 196, 210, 204), [(190, 196), (210, 196), (210, 204), (190, 204)],
                        0.5, 160, object_type=core.HAIR_TYPE, pick_angle_deg=0.0, pick_method="cv-dark", thick_radius=2.0)
    c3 = core.HairClump((38.0, 20.0), core._BBox(32, 16, 48, 24), [(32, 16), (48, 16), (48, 24), (32, 24)],
                        0.4, 128, object_type=core.HAIR_TYPE, pick_angle_deg=0.0, pick_method="cv-dark", thick_radius=2.0)
    merged = core._merge_nearby_clumps([c1, c2, c3], (260, 260), gap=10, cfg=cfg)
    # c1 与 c3 合并组仍保持首次出现顺序（在独立的 c2 之前）
    assert len(merged) == 2
    assert merged[1] == c2
    assert merged[0].bbox.x1 <= 10.0 and merged[0].bbox.x2 >= 48.0


def test_big_hair_mode_coarse_restores_cv2_threads():
    cfg = load_config("config/nest_clear.yaml", require_tools=False)
    cal = _sample_calibration()
    image = np.full((320, 480, 3), 200, np.uint8)
    inset = np.float32([(20, 20), (459, 20), (459, 299), (20, 299)])
    loc = WindowLocation(inset, inset, "markers", 8, 0.0)
    crop = crop_window(image, loc)
    frame = HairFrame(
        image=image, pose=(100.0, 80.0, -3.0), calibration=cal, crop=crop, location=loc,
        detect=lambda _: [], scaled_config=cfg.vision.big_hair_detector,
        scale=lambda: 26.2, ignored=lambda _: False,
        assign_responsibility=lambda _: None, apply_exposure=lambda obs, res: None,
        cycle=SimpleNamespace(is_attempted=lambda _: False, exposure_gate=False),
    )
    mode = BigHairMode(cfg.vision)
    prev = cv2.getNumThreads()
    try:
        cv2.setNumThreads(6)
        mode.coarse(frame)
        assert cv2.getNumThreads() == 6
    finally:
        cv2.setNumThreads(prev)
        mode.shutdown()


def test_detect_foreign_u8_matches_float32_reference():
    image = np.full((720, 960, 3), 210, np.uint8)
    # 棕色异物、蓝色异物、黑色孤立异物
    cv2.line(image, (180, 200), (260, 210), (45, 90, 145), 6)
    cv2.line(image, (420, 300), (500, 315), (155, 105, 55), 6)
    cv2.line(image, (680, 420), (725, 430), (12, 12, 12), 8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[40:680, 40:920] = 1
    cfg = BigForeignDetectorConfig()
    um_per_px = 26.2
    mm_per_px = um_per_px / 1000.0

    fast = detect_foreign(image, mask, um_per_px, cfg)
    blue, green, red = cv2.split(_absorbance(image, mask))
    chroma = blue - red
    darkness = (blue + green + red) / 3
    inside = mask > 0
    colored = (
        *_colored(chroma, blue, red, darkness, inside, mm_per_px, "brown", cfg),
        *_colored(-chroma, red, blue, darkness, inside, mm_per_px, "blue", cfg),
    )
    minimum = cv2.min(cv2.min(blue, green), red)
    ref = (*colored, *_black(minimum, darkness, inside, mm_per_px, colored, cfg))
    assert fast == ref
    assert {obj.kind for obj in fast} == {"brown", "blue", "black"}


def test_big_hair_mode_parallel_foreign_matches_sequential():
    cfg = load_config("config/nest_clear.yaml", require_tools=False)
    cal = _sample_calibration()
    image = np.full((720, 960, 3), 210, np.uint8)
    cv2.line(image, (240, 300), (420, 310), (20, 25, 45), 14)
    cv2.line(image, (520, 420), (610, 430), (45, 95, 145), 6)
    inset = np.float32([(40, 40), (919, 40), (919, 679), (40, 679)])
    loc = WindowLocation(inset, inset, "markers", 8, 0.0)
    crop = crop_window(image, loc)
    assert crop.image is not None

    cands = [
        HairCandidate((330.0, 305.0), 3.0, ((235, 295), (425, 295), (425, 318), (235, 318)),
                      (235.0, 295.0, 425.0, 318.0), (330.0, 305.0), 190.0, 4300, 0.25, 0.80, None, "cv-dark")
    ]
    frame = HairFrame(
        image=image, pose=(100.0, 80.0, -3.0), calibration=cal, crop=crop, location=loc,
        detect=lambda _: list(cands), scaled_config=cfg.vision.big_hair_detector,
        scale=lambda: 26.2, ignored=lambda _: False,
        assign_responsibility=lambda _: None, apply_exposure=lambda obs, res: None,
        cycle=SimpleNamespace(is_attempted=lambda _: False, exposure_gate=False),
    )

    mode_par = BigHairMode(cfg.vision)
    mode_seq = BigHairMode(cfg.vision)
    mode_seq._executor.shutdown()
    mode_seq._executor = None
    try:
        res_par = mode_par.coarse(frame)
        res_seq = mode_seq.coarse(frame)
        assert res_par["observations"] == res_seq["observations"]
        assert res_par["foreign"] == res_seq["foreign"]
    finally:
        mode_par.shutdown()


def test_image_archive_rendered_deferred_writes_overlay_and_runs_callbacks(tmp_path):
    events = EventRecorder(tmp_path, run=True)
    events.tray_id = "2026-01-01_0001"
    events.begin_request(1, 20)
    archive = ImageArchive(events, True, "jpg", 90, 30)
    raw = archive.capture_raw(
        np.full((60, 80, 3), 200, np.uint8),
        sequence=1, capture_id="c1", kind="coarse", tray=events.tray_id, view=1, shot="c01", task_id=1,
    )
    rendered_calls = []
    failed_calls = []

    def fail_render():
        raise RuntimeError("render failed")

    def fail_callback():
        failed_calls.append(True)
        raise RuntimeError("fallback notification failed")

    archive.rendered_deferred(
        fail_render,
        1, 1, raw, capture_id="c1",
        fallback_fn=lambda: np.full((60, 80, 3), 42, np.uint8),
        on_rendered=lambda img: rendered_calls.append(int(img[0, 0, 0])),
        on_failed=lambda: failed_calls.append("fallback"),
    )
    archive.rendered_deferred(
        fail_render,
        2, 2, None, capture_id="c2",
        on_failed=fail_callback,
    )
    archive.flush_render()
    events.emit("tray_end")
    archive.executor.submit(lambda: None).result()
    assert rendered_calls == []
    assert failed_calls == ["fallback", True]
    ovl_path = tmp_path / raw.replace("_raw.png", "_ovl.jpg")
    assert ovl_path.exists()
    loaded = cv2.imread(str(ovl_path))
    assert loaded is not None and 38 <= int(loaded[0, 0, 0]) <= 46
    events_path = events.run_directory / "events.jsonl"
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    overlay_rows = [row for row in rows if row.get("path") == str(ovl_path.relative_to(tmp_path))]
    assert [row["event"] for row in overlay_rows] == ["image_submitted", "image_written"]
    assert all(row["tray_id"] == events.tray_id and row["xid"] == 1 for row in overlay_rows)
    end = next(row for row in rows if row["event"] == "tray_end")
    assert overlay_rows[0]["seq_event"] < end["seq_event"]
    assert any(row["event"] == "error" and "fallback notification failed" in row["reason"] for row in rows)

    archive.rendered_deferred(
        lambda: np.full((60, 80, 3), 90, np.uint8),
        1, 1, raw, capture_id="c1",
        on_rendered=lambda img: rendered_calls.append(int(img[0, 0, 0])),
    )
    archive.close()
    assert rendered_calls == [90]
    assert int(cv2.imread(str(ovl_path))[0, 0, 0]) == 90
