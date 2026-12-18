import cv2
import numpy as np
import pytest

from nest_clear.config import _hair_config
from nest_clear.vision.hair import _kernels, core


def test_candidate_statistics_match_numpy_bit_for_bit():
    if _kernels.njit is None:
        pytest.skip("numba unavailable")
    rng = np.random.default_rng(22903)
    for size in [*range(1, 130), 255, 256, 257, 511, 2048, 4097]:
        uints = rng.integers(0, 256, 2 * size, dtype=np.uint8)[::2]
        floats = rng.uniform(-8, 8, 2 * size).astype(np.float32)[::2]
        tied = rng.integers(-8, 8, size).astype(np.float32) / 8
        for values in (floats, tied, np.zeros_like(floats)):
            expected = np.median(values)
            actual = np.float32(_kernels.median_f32(values))
            assert actual.tobytes() == expected.tobytes()
            for q in (0, 7, 25, 50, 60, 90, 95, 99, 100):
                expected = np.percentile(values, q)
                if expected.dtype == np.float32:
                    actual = np.float32(_kernels.percentile_f32(values, float(q)))
                    assert actual.tobytes() == expected.tobytes()
        for q in (0, 7, 25, 50, 60, 90, 95, 99, 100):
            assert np.float64(core._percentile_u8(uints, q)).tobytes() == np.percentile(uints, q).tobytes()
    for size in (1, 2, 3, 8, 9):
        negative_zero = np.full(size, -0.0, np.float32)
        assert np.float32(_kernels.median_f32(negative_zero)).tobytes() == np.median(negative_zero).tobytes()
    tile = rng.integers(0, 256, (97, 103), dtype=np.uint8)[::2, ::2]
    for q in (0, 13, 50, 60, 90, 95, 100):
        assert np.float64(core._percentile_u8(tile, q)).tobytes() == np.percentile(tile, q).tobytes()


def test_clipped_polygon_keeps_full_corridor_rasterization():
    rng = np.random.default_rng(229)
    for _ in range(400):
        polygon = rng.integers(-8, 25, (rng.integers(1, 12), 2), dtype=np.int32)
        full = np.zeros((17, 19), dtype=np.uint8)
        cv2.fillPoly(full, [polygon - [3, 4]], 255)
        for _ in range(12):
            y, x = (rng.integers(n) for n in full.shape)
            mask = np.zeros_like(full)
            mask[y, x] = 255
            assert core._polygon_overlaps_mask(polygon, mask, 3, 4) == bool(full[y, x])


def test_batched_external_contours_keep_the_filled_union():
    rng = np.random.default_rng(22904)
    for _ in range(30):
        mask = (rng.random((61, 66)) < 0.4).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        old, new = np.zeros_like(mask), np.zeros_like(mask)
        for contour in contours:
            cv2.fillPoly(old, [contour], 255)
        cv2.drawContours(new, contours, -1, 255, cv2.FILLED)
        np.testing.assert_array_equal(old, new)


def test_legacy_worker_threads_loads_the_same_detector_config():
    assert _hair_config({"worker_threads": 6}).worker_threads == 6


def test_pick_band_keeps_float32_comparison_and_first_thickness_tie():
    rng = np.random.default_rng(22905)
    for size in (1, 2, 19, 96):
        points = np.column_stack((np.arange(size), np.zeros(size))).astype(np.float32)
        projection = rng.integers(-8, 8, size).astype(np.float32) / 3
        dist = rng.integers(1, 8, (1, size)).astype(np.float32)
        for middle in (np.float32(np.median(projection)), np.float32(100)):
            for band in (np.float32(0), np.float32(1 / 3), np.float32(100)):
                valid = np.abs(projection - middle) <= band
                indices = np.flatnonzero(valid) if valid.any() else np.arange(size)
                best = indices[np.argmax(dist[0, indices])]
                assert _kernels.thickest_in_band(points, projection, middle, band, dist) == (
                    best, 0, dist[0, best])


def test_threshold_masks_match_numpy_at_fractional_and_image_limits():
    rng = np.random.default_rng(22906)
    gray, dark = rng.integers(0, 256, (2, 61, 66), dtype=np.uint8)[:, :, ::2]
    for level in (-0.1, 0.0, 0.1, 10.0, 254.9, 255.0, 255.1, 256.0):
        low = gray < level
        for minimum in (0, 10, 255, 256):
            high = dark >= minimum
            cutoff = min(256, max(0, int(np.ceil(level))))
            np.testing.assert_array_equal(_kernels.threshold_pair(gray, dark, cutoff, minimum, True), low | high)
            np.testing.assert_array_equal(_kernels.threshold_pair(gray, dark, cutoff, minimum, False), low & high)


def test_box_group_roots_keep_union_order():
    rng = np.random.default_rng(22907)
    for reach in (0, 4, 18):
        boxes = rng.integers(0, 100, (67, 4), dtype=np.int32)
        boxes[:, 2:] = boxes[:, :2] + boxes[:, 2:] // 8
        original = core._UnionFind(len(boxes))
        for i in range(len(boxes) - 1):
            tail = boxes[i + 1:]
            gaps = np.maximum(tail[:, :2] - boxes[i, 2:], boxes[i, :2] - tail[:, 2:])
            for j in np.flatnonzero(np.all(gaps <= reach, axis=1)):
                original.union(i, i + 1 + int(j))
        np.testing.assert_array_equal(_kernels.nearby_box_roots(boxes, reach),
                                      [original.find(i) for i in range(len(boxes))])


def test_step2_kernels_match_numpy_bit_for_bit():
    if _kernels.njit is None:
        pytest.skip("numba unavailable")
    rng = np.random.default_rng(22908)
    # 1. linefit_scores_sorted vs linefit_scores
    pts = rng.uniform(0, 400, (120, 2))
    c1, e1, u1 = np.zeros(120, np.int64), np.zeros(120, np.int64), np.zeros(120, np.int64)
    c2, e2, u2 = np.zeros(120, np.int64), np.zeros(120, np.int64), np.zeros(120, np.int64)
    order = np.argsort(pts[:, 0], kind="mergesort")
    _kernels.linefit_scores(pts, 0, 120, 85.0, 4.0, 90.0, c1, e1, u1)
    _kernels.linefit_scores_sorted(pts, order, np.ascontiguousarray(pts[order]), 0, 120, 85.0, 4.0, 90.0, c2, e2, u2)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(e1, e2)
    np.testing.assert_array_equal(u1, u2)
    # 2. densify_subdiv
    for _ in range(50):
        poly = rng.integers(0, 500, (rng.integers(2, 25), 2)).astype(np.float32)
        closed = np.vstack([poly, poly[:1]])
        seg = closed[1:] - closed[:-1]
        subdiv = np.floor_divide(np.hypot(seg[:, 0], seg[:, 1]), 1.3257).astype(np.int64)
        k_seg, k_sub, k_any = _kernels.densify_subdiv(poly, 1.3257)
        np.testing.assert_array_equal(seg, k_seg)
        np.testing.assert_array_equal(subdiv, k_sub)
        assert bool(np.any(subdiv > 1)) == k_any
    # 3. mask_points_f32 + center_points_f32 + pick_from_axis
    for size in (5, 17, 45):
        mask = (rng.random((size, size + 3)) < 0.35).astype(np.uint8) * 255
        if not np.any(mask):
            mask[0, 0] = 255
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        ys, xs = np.nonzero(mask)
        pts_np = np.column_stack([xs, ys]).astype(np.float32)
        pts_k = _kernels.mask_points_f32(mask)
        np.testing.assert_array_equal(pts_np, pts_k)
        if len(pts_np) <= 128:
            np.testing.assert_array_equal(pts_np - pts_np.mean(axis=0), _kernels.center_points_f32(pts_k))
        cen = pts_np - pts_np.mean(axis=0)
        _, _, vt = np.linalg.svd(cen, full_matrices=False)
        axis = vt[0]
        proj = cen @ axis
        span = float(proj.max() - proj.min()) or 1.0
        band = np.abs(proj - float(np.median(proj))) <= 0.25 * span
        if not band.any():
            band = np.ones(len(proj), dtype=bool)
        cand = pts_np[band].astype(int)
        j = int(np.argmax(dist[cand[:, 1], cand[:, 0]]))
        px, py, thick = int(cand[j, 0]), int(cand[j, 1]), float(dist[int(cand[j, 1]), int(cand[j, 0])])
        if thick < 1.5:
            py, px = (int(v) for v in np.unravel_index(int(np.argmax(dist)), dist.shape))
            thick = float(dist[py, px])
        assert _kernels.pick_from_axis(pts_np, cen, axis, 0.25, 1.5, dist) == (px, py, thick)


def test_step3_seed_grow_bfs_and_foreign_kernels_match_reference():
    if _kernels.njit is None:
        pytest.skip("numba unavailable")
    rng = np.random.default_rng(22909)
    # 1. seed_grow_bfs vs CCL + label_markers
    gray = rng.integers(30, 200, (64, 72), dtype=np.uint8)
    dark = rng.integers(0, 30, (64, 72), dtype=np.uint8)
    gray[10:20, 10:25] = 45
    dark[12:18, 20:35] = 20
    limit, local_min, dark_max = 80, 15, 50
    loose = ((gray < limit) | (dark >= local_min)).astype(np.uint8)
    n, lab_ref, stats_ref, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        loose, 8, cv2.CV_32S, cv2.CCL_SPAGHETTI)
    keep_ref = _kernels.label_markers(lab_ref, gray, dark_max, n)
    seeds = [np.array([[15, 15], [16, 16]], np.int32), np.array([[50, 50], [51, 51]], np.int32)]
    offs = np.array([0, 2, 4], np.int64)
    lab_bfs, boxes_bfs, slabels_bfs = _kernels.seed_grow_bfs(
        gray, dark, limit, local_min, dark_max, np.vstack(seeds), offs)
    for si, pts in enumerate(seeds):
        ref_lbl = 0
        for qx, qy in pts:
            L = int(lab_ref[qy, qx])
            if L > 0 and keep_ref[L]:
                ref_lbl = L
                break
        bfs_lbl = int(slabels_bfs[si])
        assert (ref_lbl == 0) == (bfs_lbl == 0)
        if bfs_lbl > 0:
            np.testing.assert_array_equal(lab_bfs == bfs_lbl, lab_ref == ref_lbl)
            np.testing.assert_array_equal(boxes_bfs[bfs_lbl], stats_ref[ref_lbl, :4])
    # 2. foreign_edge_ratio & foreign_clutter
    fg = rng.integers(20, 200, (48, 52, 3), dtype=np.uint8)
    bg = rng.integers(150, 220, (48, 52, 3), dtype=np.uint8)
    fg_u8 = np.arange(256, dtype=np.float32)[:, None] + 2
    bg_u8 = np.arange(256, dtype=np.float32)[None, :] + 2
    lut = -np.log(fg_u8 / bg_u8)
    pixels = rng.random((12, 14)) < 0.4
    gx, gy = 18, 16
    l_e, t_e, r_e, b_e = max(0, gx - 5), max(0, gy - 5), min(52, gx + 14 + 5), min(48, gy + 12 + 5)
    patch_e = np.zeros((b_e - t_e, r_e - l_e), np.uint8)
    patch_e[gy - t_e:gy + 12 - t_e, gx - l_e:gx + 14 - l_e] = pixels
    bl_e = lut[fg[t_e:b_e, l_e:r_e, 0], bg[t_e:b_e, l_e:r_e, 0]]
    rd_e = lut[fg[t_e:b_e, l_e:r_e, 2], bg[t_e:b_e, l_e:r_e, 2]]
    ch_e = bl_e - rd_e
    nearby = ch_e[cv2.dilate(patch_e, np.ones((9, 9), np.uint8)) > 0]
    ref_ratio = float(-nearby[nearby < -0.03].sum() / max(nearby[nearby > 0.03].sum(), 1e-6))
    got_ratio = _kernels.foreign_edge_ratio(fg, bg, lut, pixels, gx, gy, l_e, t_e, r_e, b_e, 4, True, 0.03, 1e-6)
    assert abs(got_ratio - ref_ratio) < 1e-6
    l_c, t_c, r_c, b_c = max(0, gx - 16), max(0, gy - 16), min(52, gx + 14 + 16), min(48, gy + 12 + 16)
    patch_c = np.zeros((b_c - t_c, r_c - l_c), np.uint8)
    patch_c[gy - t_c:gy + 12 - t_c, gx - l_c:gx + 14 - l_c] = pixels
    ring = (cv2.dilate(patch_c, np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(patch_c, np.ones((9, 9), np.uint8)) > 0)
    bl_c = lut[fg[t_c:b_c, l_c:r_c, 0], bg[t_c:b_c, l_c:r_c, 0]]
    gr_c = lut[fg[t_c:b_c, l_c:r_c, 1], bg[t_c:b_c, l_c:r_c, 1]]
    rd_c = lut[fg[t_c:b_c, l_c:r_c, 2], bg[t_c:b_c, l_c:r_c, 2]]
    dk_c = (bl_c + gr_c + rd_c) / 3
    ch_c = bl_c - rd_c
    ref_clutter = float(((dk_c > 0.15) & (ch_c < 0.07))[ring].mean())
    got_clutter = _kernels.foreign_clutter(fg, bg, lut, pixels, gx, gy, l_c, t_c, r_c, b_c, 15, 4, False, True, 0.15, 0.07)
    assert got_clutter == ref_clutter


def test_step5_big_review_kernels_match_reference():
    if _kernels.njit is None:
        pytest.skip("numba unavailable")
    rng = np.random.default_rng(22911)
    for n in (1, 2, 17, 64, 129):
        pix = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        pix[0] = [0, 0, 0]
        peak = pix.max(axis=1)
        sat_ref = np.divide(peak - pix.min(axis=1), peak, out=np.zeros(n), where=peak != 0)
        assert _kernels.saturation_median_u8(pix) == float(np.median(sat_ref))
        np.testing.assert_array_equal(_kernels.median_u8_bgr(pix), np.median(pix, axis=0))
    inset = np.array([[10, 10], [200, 12], [195, 150], [15, 145]], dtype=np.int32)
    inset_f = inset.astype(np.float64)
    for _ in range(100):
        pts = rng.uniform(0, 220, (25, 2))
        status = _kernels.polygon_inset_status(pts, inset_f, -1.0)
        ref = all(cv2.pointPolygonTest(inset, (float(x), float(y)), True) >= -1.0 for x, y in pts)
        if status != 2:
            assert (status == 1) == ref
