"""T175 单元测试：原图十字中心精化与挑取精度 target_center=cross/ring 切换。"""
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.session import Session as PickSession
from nest_clear.tooloffset.detection import detect, refine_cross_center
from nest_clear.vision.geometry import Calibration, pixel_to_module


def _synth_target_image(
    *,
    size=(900, 900),
    ppmm=36.0,
    cross_uv=(450.37, 449.62),
    ring_offset_mm=(0.20, -0.15),
    angle_deg=0.0,
    marker_id=10,
):
    """合成带 ArUco 标记、十字臂与偏心圆环的灰度图。"""
    w, h = size
    # 先在 2x 超采样画布上绘制，再降采样到原图以获得真实抗锯齿边缘。
    ss = 2
    img = np.full((h * ss, w * ss), 230, dtype=np.uint8)
    rad = math.radians(angle_deg)
    ux = np.array([math.cos(rad), math.sin(rad)])
    uy = np.array([-math.sin(rad), math.cos(rad)])
    cross = np.asarray(cross_uv, dtype=float)
    ring = cross + (ring_offset_mm[0] * ux + ring_offset_mm[1] * uy) * ppmm

    # 1. 画十字臂（长度 ±5.2mm，线宽约 0.16mm；注意 INTER_AREA 2x 降采样的像素中心对齐 (p+0.5)*ss-0.5）
    def _to_ss(pt):
        return (pt + 0.5) * ss - 0.5

    arm_half_mm = 5.2
    line_thick = max(2, int(round(0.16 * ppmm * ss)))
    shift = 4
    scale_s = 1 << shift
    p1 = np.rint(_to_ss(cross - arm_half_mm * ppmm * ux) * scale_s).astype(int)
    p2 = np.rint(_to_ss(cross + arm_half_mm * ppmm * ux) * scale_s).astype(int)
    cv2.line(img, tuple(p1), tuple(p2), 30, line_thick, cv2.LINE_AA, shift=shift)
    q1 = np.rint(_to_ss(cross - arm_half_mm * ppmm * uy) * scale_s).astype(int)
    q2 = np.rint(_to_ss(cross + arm_half_mm * ppmm * uy) * scale_s).astype(int)
    cv2.line(img, tuple(q1), tuple(q2), 30, line_thick, cv2.LINE_AA, shift=shift)

    # 2. 画偏心圆环（半径 1.85mm）
    ring_r = int(round(1.85 * ppmm * ss * scale_s))
    ring_thick = max(2, int(round(0.16 * ppmm * ss)))
    cv2.circle(img, tuple(np.rint(_to_ss(ring) * scale_s).astype(int)), ring_r, 30, ring_thick, cv2.LINE_AA, shift=shift)

    # 3. 画 ArUco 标记（中心位于 cross + 7*right - 7*down，边长 4mm）
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m_side = int(round(4.0 * ppmm * ss))
    marker_img = cv2.aruco.generateImageMarker(dictionary, marker_id, m_side)
    marker_center = cross + (7.0 * ux - 7.0 * uy) * ppmm
    dst_corners = _to_ss(np.array([
        marker_center + (-2.0 * ux - 2.0 * uy) * ppmm,
        marker_center + (+2.0 * ux - 2.0 * uy) * ppmm,
        marker_center + (+2.0 * ux + 2.0 * uy) * ppmm,
        marker_center + (-2.0 * ux + 2.0 * uy) * ppmm,
    ], dtype=np.float32))
    src_corners = np.array([[0, 0], [m_side - 1, 0], [m_side - 1, m_side - 1], [0, m_side - 1]], dtype=np.float32)
    hmat = cv2.getPerspectiveTransform(src_corners, dst_corners)
    warped = cv2.warpPerspective(marker_img, hmat, (w * ss, h * ss), borderValue=255)
    mask = cv2.warpPerspective(np.full_like(marker_img, 255), hmat, (w * ss, h * ss), borderValue=0) > 127
    img[mask] = np.where(warped[mask] < 128, 25, 230)

    out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return out, cross, ring


@pytest.mark.parametrize('angle_deg', [0.0, 23.5, 180.0])
def test_refine_cross_center_subpixel_accuracy(angle_deg):
    ppmm = 36.0
    img, true_cross, true_ring = _synth_target_image(
        ppmm=ppmm,
        cross_uv=(450.37, 449.62),
        ring_offset_mm=(0.20, -0.15),
        angle_deg=angle_deg,
        marker_id=10,
    )
    targets = detect(img, sheet='v6')
    assert len(targets) == 1
    t = targets[0]
    assert t.index == 10

    uv, quality = refine_cross_center(img, t)
    assert uv is not None
    assert quality['ok'] is True
    err_mm = math.hypot(uv[0] - true_cross[0], uv[1] - true_cross[1]) / ppmm
    assert err_mm < 0.01, f'精化十字中心误差 {err_mm:.5f} mm 超过 0.01 mm (angle={angle_deg})'
    assert quality['rms_mm'] < 0.01
    assert quality['gap_mm'] is not None and quality['gap_mm'] < 0.01
    assert quality['n_h'] > 100 and quality['n_v'] > 100
    assert abs(quality['ring_cross_mm'] - 0.25) < 0.02


def _mock_calibration():
    # 简化的针孔标定：f=4000, 工作距 100mm -> 1 px = 0.025 mm (40 px/mm)
    return Calibration(
        np.array([[4000.0, 0.0, 2000.0], [0.0, 4000.0, 1500.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        np.diag([1.0, -1.0, -1.0]),
        np.zeros(3),
        -103.0,
    )


def _make_session(target_center='cross'):
    cal = _mock_calibration()
    start = (120.0, 80.0, -3.0)
    travel = ((0.0, 250.0), (-50.0, 250.0), (-20.0, 0.0))
    cfg = {'sheet': 'v6', 'target_center': target_center, 'cross_gross_tol_mm': 0.5, 'cross_fit_tol_mm': 0.05}
    e = PickSession(cal, start, travel, cfg, tool=1, offsets=((0.0, 0.0, -5.0), (0.0, 0.0, -5.0)), fine_half=4.0)
    # 直接进入 center 阶段测试单点定位与质量门限
    e.phase = 'center'
    e.current = 10
    e.plan = ('round1', None)
    e.target_pose = start
    e.expected_uv = (2000.0, 1500.0)
    return e


def test_pickaccuracy_session_cross_vs_ring_and_gates():
    # 1) target_center=cross：圆环偏 0.25mm（> 2*ring_cross_tol_mm=0.16mm），应通过并使用精化十字中心
    e = _make_session('cross')
    t = SimpleNamespace(
        index=10,
        ring_uv=(2010.0, 1500.0),          # 偏 0.25mm
        cross_uv=(2001.0, 1500.0),
        cross_refined_uv=(2000.0, 1500.0), # 恰好在主点
        cross_error_mm=0.25,
        cross_quality={'ok': True, 'rms_mm': 0.01, 'gap_h_mm': 0.01, 'gap_v_mm': 0.01, 'gap_mm': 0.01, 'ring_cross_mm': 0.25},
    )
    assert e.image([t], e.target_pose, (4000, 3000)) == 'tool'
    assert e.target_uv == [2000.0, 1500.0]
    expected_xy = pixel_to_module(2000.0, 1500.0, e.target_pose, e.cal)[:2]
    assert np.allclose(e.measured[10], expected_xy, atol=1e-6)

    # 2) target_center=cross：环差 > cross_gross_tol_mm 判“目标识别质量差”
    e_gross = _make_session('cross')
    t_gross = SimpleNamespace(**{**t.__dict__, 'cross_quality': {**t.cross_quality, 'ring_cross_mm': 0.55}})
    assert e_gross.image([t_gross], e_gross.target_pose, (4000, 3000)) == 'failed'
    assert '目标识别质量差' in e_gross.failure

    # 3) target_center=cross：拟合 RMS 或两段错位 > cross_fit_tol_mm 判“十字识别质量差”
    e_rms = _make_session('cross')
    t_rms = SimpleNamespace(**{**t.__dict__, 'cross_quality': {**t.cross_quality, 'rms_mm': 0.06}})
    assert e_rms.image([t_rms], e_rms.target_pose, (4000, 3000)) == 'failed'
    assert '十字识别质量差' in e_rms.failure

    e_gap = _make_session('cross')
    t_gap = SimpleNamespace(**{**t.__dict__, 'cross_quality': {**t.cross_quality, 'gap_h_mm': 0.06, 'gap_mm': 0.06}})
    assert e_gap.image([t_gap], e_gap.target_pose, (4000, 3000)) == 'failed'
    assert '十字识别质量差' in e_gap.failure

    # 4) target_center=ring：保持旧门限（cross_error_mm=0.25 > 0.16 失败）且使用 ring_uv
    e_ring_fail = _make_session('ring')
    assert e_ring_fail.image([t], e_ring_fail.target_pose, (4000, 3000)) == 'failed'
    assert '目标识别质量差' in e_ring_fail.failure

    e_ring_ok = _make_session('ring')
    t_ring_ok = SimpleNamespace(**{**t.__dict__, 'cross_error_mm': 0.05})
    assert e_ring_ok.image([t_ring_ok], e_ring_ok.target_pose, (4000, 3000)) == 'tool'
    assert e_ring_ok.target_uv == [2010.0, 1500.0]


def test_config_loads_t175_pick_accuracy_settings(tmp_path):
    cfg = load_config('config/nest_clear.yaml')
    assert cfg.pick_accuracy['target_center'] == 'cross'
    assert cfg.pick_accuracy['cross_gross_tol_mm'] == pytest.approx(0.5)
    assert cfg.pick_accuracy['cross_fit_tol_mm'] == pytest.approx(0.05)

    bad = tmp_path / 'bad.yaml'
    raw = open('config/nest_clear.yaml', encoding='utf-8').read()
    bad.write_text(raw.replace('target_center: cross', 'target_center: bad_mode'), encoding='utf-8')
    with pytest.raises(GuardError):
        load_config(bad)
