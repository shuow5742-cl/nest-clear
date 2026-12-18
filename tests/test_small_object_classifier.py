from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.morphology import skeletonize

from nest_clear.config import SmallObjectsConfig, load_config
from nest_clear.vision import small_objects
from nest_clear.vision.geometry import Calibration
from nest_clear.vision.hair_integration import gate_reason_text, select_coarse_boxes
from nest_clear.vision.small_object_classifier import SmallObjectClassifier


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name('fixtures')


def test_rf_probabilities_match_sklearn_on_0019():
    # T209 features.csv 的 0019 全部 185 行，参考概率来自 sklearn 重训的 round4-only RF_d5（v1）。
    model = SmallObjectClassifier.load(ROOT / 'config/models/small_hair_rf_v1.npz')
    with np.load(FIXTURES / 't211_0019_rf_reference.npz') as reference:
        x, expected = reference['features'], reference['probabilities']
    assert x.shape == (185, 66)
    actual = model.predict_proba(x)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(model.predict_proba(x[0]), actual[0])
    assert model.predict_proba(x[:0]).shape == (0, 2)


def test_rf_keeps_float64_split_thresholds():
    above = np.nextafter(np.float32(1), np.float32(2))
    threshold = (1.0 + 3 * float(above)) / 4
    model = SmallObjectClassifier({
        'feature_names': np.array(['span_mm']),
        'feature': np.array([[0, -2, -2]]),
        'threshold': np.array([[threshold, -2.0, -2.0]]),
        'children_left': np.array([[1, -1, -1]]),
        'children_right': np.array([[2, -1, -1]]),
        'prob_pos': np.array([[0.5, 0.0, 1.0]]),
    })
    np.testing.assert_array_equal(model.predict_proba([[1], [above]])[:, 1], [0, 1])


def test_yaml_loads_classifier_model():
    cfg = load_config(ROOT / 'config/nest_clear.yaml').vision.small_hair_settings.objects
    assert not SmallObjectsConfig().classifier_enabled
    assert cfg.classifier_enabled and cfg.classifier_threshold == 0.57
    path = ROOT / 'config/models/small_hair_rf_v3.npz'
    assert cfg.classifier_path() == path
    model = SmallObjectClassifier.load(path)
    assert len(model.feature_names) == 66
    assert SmallObjectClassifier.load(path.parent / '..' / 'models' / path.name) is model
    assert replace(cfg, classifier_model='config/models/' + path.name).classifier_path() == path


def test_classifier_preserves_bgr_bits_and_accepts_grayscale():
    cfg = load_config(ROOT / 'config/nest_clear.yaml').vision.small_hair_settings.objects
    model = SmallObjectClassifier.load(cfg.classifier_path())
    with np.load(FIXTURES / 't211_0014_yellow_fiber.npz') as sample:
        image = sample['image']
        mask = small_objects.Mask(tuple(sample['bbox']), sample['pixels'])
        span, scale = float(sample['span']), float(sample['scale'])

    vector = model.extract_features(image, mask, span, scale, cfg)
    probabilities = model.predict_proba(vector)
    # 基线 28121fb 上同一彩色样本的特征及概率字节。
    assert sha256(vector.astype('<f4', copy=False).tobytes()).hexdigest() == (
        'ac6bb34d12750f419cb704913e14b330536d2bf273ec101a8a2ec0d4055336e3')
    assert sha256(probabilities.astype('<f8', copy=False).tobytes()).hexdigest() == (
        'c19c60da55b4d73a90c85ac3b68a899e0cd63fe424e25e216c5b122b4867acfb')

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    expected = model.extract_features(gray_bgr, mask, span, scale, cfg)
    for single_channel in (gray, gray[..., None]):
        actual = model.extract_features(single_channel, mask, span, scale, cfg)
        assert actual.tobytes() == expected.tobytes()
        assert model.predict_proba(actual).tobytes() == model.predict_proba(expected).tobytes()


def test_round4_0014_view1_yellow_fiber_is_rescued_only_in_coarse(tmp_path):
    # #1 的无损局部图、标签掩膜和 T209 特征向量。
    with np.load(FIXTURES / 't211_0014_yellow_fiber.npz') as sample:
        image = sample['image']
        mask = small_objects.Mask(tuple(sample['bbox']), sample['pixels'])
        scale, span = float(sample['scale']), float(sample['span'])
        expected = sample['features']

    settings = load_config(ROOT / 'config/nest_clear.yaml').vision.small_hair_settings
    cfg = settings.objects
    model = SmallObjectClassifier.load(cfg.classifier_path())
    skeleton = skeletonize(mask.pixels != 0)
    vector = model.extract_features(image, mask, span, scale, cfg)
    edges = small_objects._edge_features(image, mask, scale, cfg, skeleton)
    reused = model.extract_features(image, mask, span, scale, cfg, skeleton=skeleton, edge_feat=edges)
    assert vector.dtype == np.float32
    np.testing.assert_allclose(vector, expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(reused, vector)
    assert model.predict_proba(vector)[1] >= cfg.classifier_threshold

    pose = (0., 0., 0.)
    cal = Calibration(np.diag([1000., 1000., 1.]), np.zeros(5), np.eye(3), np.zeros(3), 26.2)
    inner, outer = (round(ring / scale) for ring in (cfg.depth_ring_inner_mm, cfg.depth_ring_outer_mm))
    depth = small_objects._depth(image, mask, inner, outer, cfg.depth_percentile)
    assert depth < cfg.min_depth

    def measure(config, *, min_span=cfg.pick_min_span_mm, fine_local=False):
        return small_objects._measure(mask, mask, scale, min_span, False, settings.hair_detector,
                                      pose, cal, image=image, cfg=config, fine_local=fine_local, depth=depth)

    legacy = measure(replace(cfg, classifier_enabled=False))
    accepted = measure(cfg)
    assert legacy.reason == measure(replace(cfg, classifier_model=str(tmp_path / 'missing.npz'))).reason == 'pale'
    assert accepted.rank_value == pytest.approx(15.6, abs=0.1)
    assert accepted.status == 'eligible' and accepted.reason is None
    assert measure(cfg, fine_local=True).reason == 'pale'
    tiny_kept = measure(cfg, min_span=16)
    assert tiny_kept.reason == 'tiny'
    assert select_coarse_boxes([tiny_kept], (), lambda _: True) == [(tiny_kept.candidate.bbox, 'foreign')]
    tiny_not_foreign = measure(replace(cfg, classifier_threshold=1.0), min_span=16)
    assert tiny_not_foreign.reason == 'not_foreign'
    assert select_coarse_boxes([tiny_not_foreign], (), lambda _: True) == []
    rejected = measure(replace(cfg, classifier_threshold=1.0))
    assert rejected.reason == 'not_foreign'
    assert select_coarse_boxes([rejected], (), lambda _: True) == []
    assert gate_reason_text(rejected.reason, rejected.candidate.source) == '非异物'
