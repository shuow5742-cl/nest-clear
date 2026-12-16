import cv2
import numpy as np
import pytest

from nest_clear.vision.film_window import WindowCrop
from nest_clear.vision.hair import HairDetectConfig, core


@pytest.mark.parametrize(("points", "span"), [
    # 相邻行的两端并非邻居。第二条分量更长，但不经过首像素。
    ([(0, 4), (1, 4), (2, 4), (1, 0), (2, 1), (3, 2)], 2.0),
    # 第一遍有两个并列最远点 (4, 0) 和 (4, 4)，第二遍的跨度不同。
    ([(0, 2), (0, 4), (1, 0), (1, 2), (1, 3), (1, 4), (2, 2), (2, 4),
      (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (4, 0), (4, 2), (4, 3), (4, 4)],
     4 * (2.0 ** 0.5)),
])
def test_skeleton_span_preserves_connectivity_and_first_tie(monkeypatch, points, span):
    skeleton = np.zeros((5, 5), dtype=bool)
    y, x = np.asarray(points).T
    skeleton[y, x] = True
    monkeypatch.setattr(core, "skeletonize", lambda _: skeleton)
    assert core._skeleton_geodesic_px([(0, 0), (4, 0), (4, 4), (0, 4)], cfg=None) == span


def test_window_full_size_shadow_image_preserves_crop_and_fill():
    original = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
    image = original[2:6, 1:7]
    fill = np.array([32, 123, 234], dtype=np.uint8)
    window = WindowCrop(image, np.zeros(original.shape[:2], np.uint8), (1, 2), 0.0, fill)
    expected = np.empty_like(original)
    expected[...] = fill
    expected[2:6, 1:7] = image
    np.testing.assert_array_equal(window.masked_image(original), expected)
    assert not np.shares_memory(window.masked_image(original), original)


@pytest.mark.parametrize(("transpose", "pick"), [(False, (95., 35.)), (True, (35., 95.))])
def test_linefit_scores_along_either_axis(transpose, pick):
    gray = np.full((88, 270), 100, np.uint8)
    for x in range(51, 220, 40):
        cv2.circle(gray, (x, 40), 2, 0, -1)
    if transpose:
        gray = gray.T.copy()
    with np.errstate(over="ignore"):
        clumps = core._linefit_link_clumps([], gray, gray.shape, cfg=HairDetectConfig())
    assert len(clumps) == 1
    assert clumps[0].pick_point_xy == pick
    assert clumps[0].mask_area == 2690
