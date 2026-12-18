"""对刀相机标定尖检测、±3°倾斜相机雅可比对准、防撞保护与完整 Modbus 寄存器协议端到端测试（T86-3）。"""
from dataclasses import replace
import json
import math
import threading
import time

import cv2
import numpy as np
import pytest
import yaml

from nest_clear.camcal import CalibResult, save_calibration
from nest_clear.config import Scan, load_config
from nest_clear.main import Application
from nest_clear.tooloffset import alignment
from nest_clear.tooloffset.alignment import (
    AlignConfig,
    ToolAlignmentSession,
    predict_collision_gap_mm,
    solve_view_delta,
)
from nest_clear.tooloffset.ref_tip_side import (
    RefTipSideConfig,
    RefTipSideDetector,
    measure_dual_tips,
    render_tooloffset_side_overlay,
)
from nest_clear.tooloffset.store import load_offset
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.ref_cone_gap import ClearanceEvaluation
from nest_clear.tooltip.store import initialize_tools, load_baseline, load_tools, save_baseline, save_tools
from nest_clear.tooltip.trident import TridentTipDetector
from nest_clear.vision.geometry import Calibration, scale_um_per_px
from sim.fake_plc import FakePLC


def test_joint_collision_gap_with_tilted_cameras():
    jacobians = {
        'front': np.array([[75., -2., 1.], [3., 12., -75.]]),
        'side': np.array([[1., 75., 2.], [10., -2., -75.]]),
    }
    ref = {view: np.array([320., 395.]) for view in jacobians}
    tip = {view: ref[view] + j @ [0., 0., 2.] for view, j in jacobians.items()}
    gap, per_view = predict_collision_gap_mm(tip, ref, jacobians, (0., 1.5, 0.))
    # T111: 保守间隙 = min(front, side, joint) - (0.05 + rms * avg_scale)
    assert gap == pytest.approx(min(per_view['front'], per_view['side'], 2.0) - 0.05, abs=1e-6)
    assert abs(per_view['front'] - 2.0) > .2
    moved = {view: tip[view] + j @ [1.5, 1.5, 0.] for view, j in jacobians.items()}
    gap_moved, per_moved = predict_collision_gap_mm(moved, ref, jacobians)
    assert gap_moved == pytest.approx(min(per_moved['front'], per_moved['side'], 2.0) - 0.05, abs=1e-6)
    gap_down, per_down = predict_collision_gap_mm(moved, ref, jacobians, (0., 0., -1.5))
    assert gap_down == pytest.approx(min(per_down['front'], per_down['side'], 0.5) - 0.05, abs=1e-6)

    # T111: 小残差（如 10px -> RMS ~3.5px）不拦截，大跳变（如 50px -> RMS > 15px）触发疑似识别错误
    small_bad_ref = {**ref, 'front': ref['front'] + [0., 10.]}
    assert predict_collision_gap_mm(moved, small_bad_ref, jacobians)[0] > 1.0
    gross_bad_ref = {**ref, 'front': ref['front'] + [0., 50.]}
    with pytest.raises(ValueError, match='疑似识别错误'):
        predict_collision_gap_mm(moved, gross_bad_ref, jacobians)


def test_scale_collision_gap_uses_each_camera_scale_and_predicts_z_motion():
    tip = {'front': (320., 200.), 'side': (320., 200.)}
    ref = {'front': (320., 300.), 'side': (320., 300.)}

    gap, per_view = predict_collision_gap_mm(tip, ref, {}, (0., 0., -.5))

    # T111: 比例尺模式保守间隙 = 0.77 - (0.15 + 0.03 * 0.77)
    assert gap == pytest.approx(.77 - (0.15 + 0.03 * 0.77))
    assert per_view == pytest.approx({'front': .77, 'side': .85})


def _render_backlit_scene(
    tool_tip_uv: tuple[float, float],
    ref_tip_uv: tuple[float, float] | None,
    *,
    size: tuple[int, int] = (640, 480),
    tilt_deg: float = 0.0,
    noise_sigma: float = 0.0,
    seed: int = 0,
    extra_cone: tuple[float, float] | None = None,
) -> np.ndarray:
    """绘制与真机三棱针背光一致的合成图（顶部入镜三棱针 + 底部向上标定锥）。"""
    w, h = size
    ss = 4
    shift = 0.5 * (ss - 1)
    hi = np.full((h * ss, w * ss), 235.0, dtype=np.float32)

    # 顶部三棱针：轴向略带 tilt_deg 倾斜，末端含三齿，主针长覆盖 y=0..tip_y-12
    rad = math.radians(tilt_deg)
    d = np.array([math.sin(rad), math.cos(rad)], dtype=float)
    n = np.array([d[1], -d[0]], dtype=float)
    tx, ty = tool_tip_uv
    tip = np.array([tx, ty], dtype=float)
    prong_len = 36.0
    fork = tip - prong_len * d
    shaft_len = max(140.0, fork[1] + 20.0)
    top_center = fork - shaft_len * d

    # 画主针杆（半宽 11 px，保证直线段长度与边缘清晰度满足 Trident 精定位）
    shaft_poly = np.array([
        top_center - 11.0 * n,
        top_center + 11.0 * n,
        fork + 11.0 * n,
        fork - 11.0 * n,
    ])
    cv2.fillPoly(hi, [np.round(shaft_poly * ss + shift).astype(np.int32)], 28.0, lineType=cv2.LINE_AA)

    # 画三根针齿，中齿最长到 tip
    for lateral, length in ((-7.0, 26.0), (0.0, prong_len), (7.0, 28.0)):
        p0 = fork + lateral * n - 4.0 * d
        p1 = fork + lateral * n + length * d
        pts_p = np.array([p0 - 1.6 * n, p0 + 1.6 * n, p1 + 1.6 * n, p1 - 1.6 * n])
        cv2.fillPoly(hi, [np.round(pts_p * ss + shift).astype(np.int32)], 30.0, lineType=cv2.LINE_AA)

    # 画底部向上伸入的平顶标定锥（平台半宽 6 px，半锥角 28°，与现场标定尖一致）
    for cone_uv in [ref_tip_uv, extra_cone]:
        if cone_uv is None:
            continue
        rx, ry = cone_uv
        flat_half_w = 6.0
        base_half_w = flat_half_w + max(6.0, (float(h + 2) - ry) * math.tan(math.radians(28.0)))
        cone_poly = np.array([
            [rx - flat_half_w, ry],
            [rx + flat_half_w, ry],
            [rx + base_half_w, float(h + 2)],
            [rx - base_half_w, float(h + 2)],
        ])
        cv2.fillPoly(hi, [np.round(cone_poly * ss + shift).astype(np.int32)], 25.0, lineType=cv2.LINE_AA)

    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        img += rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _tilted_jacobians(tilt_deg: float = 3.0, scale_px_per_mm: float = 65.0) -> tuple[np.ndarray, np.ndarray]:
    """构造非横平竖直、各绕不同轴倾斜 ±3° 的 front/side 相机雅可比矩阵（px/mm）。"""
    rf = cv2.Rodrigues(np.radians([2.1, -1.8, tilt_deg]))[0]
    rs = cv2.Rodrigues(np.radians([-2.0, 1.5, -tilt_deg]))[0]
    # front 名义映射 (X -> u, Z -> -v)，side 名义映射 (Y -> u, Z -> -v)
    proj_front = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]) * scale_px_per_mm
    proj_side = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]) * scale_px_per_mm
    j_front = proj_front @ rf
    j_side = proj_side @ rs
    return j_front, j_side


def test_ref_tip_side_detector_cone_pin_and_errors():
    det = RefTipSideDetector()
    t_det = TridentTipDetector()
    ref_true = (318.4, 385.6)
    img = _render_backlit_scene((325.0, 210.0), ref_true, tilt_deg=2.5, noise_sigma=1.0, seed=11)

    res_t = t_det.detect(img)
    res_r = det.detect(img)
    assert det.backend == "ref_cone"
    assert res_t.point_uv is not None and res_t.focused
    assert res_r.point_uv is not None and res_r.focused
    assert res_r.gap_resolvable is True
    assert res_r.quality > 0.4
    assert math.hypot(res_r.point_uv[0] - ref_true[0], res_r.point_uv[1] - ref_true[1]) < 0.7

    ovl = render_tooloffset_side_overlay(
        img,
        "front",
        tool_uv=res_t.point_uv,
        ref_uv=res_r.point_uv,
        ref_result=res_r,
        z_dir_uv=(2.0, -65.0),
        delta_mm=-0.1,
        gap_mm=2.69,
    )
    assert ovl.shape == (480, 640, 3)

    # 仅工具无标定锥 -> 识别失败
    img_no_ref = _render_backlit_scene((325.0, 210.0), None)
    assert det.detect(img_no_ref).point_uv is None
    assert not det.detect(img_no_ref).focused

    # 双标定锥 -> 不唯一报错
    img_two = _render_backlit_scene((325.0, 210.0), (220.0, 390.0), extra_cone=(420.0, 395.0))
    r_dup = det.detect(img_two)
    assert r_dup.point_uv is None
    assert "不唯一" in r_dup.diagnostic

    # legacy 后端仍可选：支持旧版平行直柱销中心线回退及无锥提示
    det_legacy = RefTipSideDetector({"backend": "legacy"})
    assert det_legacy.detect(img_no_ref).point_uv is None
    assert "未识别到对刀标定尖" in det_legacy.detect(img_no_ref).diagnostic
    pin = np.full((480, 640), 235, dtype=np.uint8)
    cv2.rectangle(pin, (315, 420), (325, 479), 20, -1)
    r_pin = det_legacy.detect(pin)
    assert r_pin.point_uv is not None
    assert abs(r_pin.point_uv[0] - 320.0) < 0.6
    assert abs(r_pin.point_uv[1] - 420.0) < 1.2

    # 正面仅两帧有标定尖，未达到五帧中的多数。
    frames_bad = {
        "front": [img, img, img_no_ref, img_no_ref, img_no_ref],
        "side": [img] * 5,
    }
    dual = measure_dual_tips(frames_bad, {"front": {"method": "trident"}, "side": {"method": "trident"}}, None)
    assert dual["ok"] is False
    assert "正面标定尖" in dual["reason"]


@pytest.mark.parametrize(("tilt_deg", "noise_px"), [(0.0, 0.0), (0.0, 0.1), (3.0, 0.0)])
def test_alignment_converges_and_corrects_residual(tilt_deg, noise_px):
    if tilt_deg:
        j_f, j_s = _tilted_jacobians(tilt_deg=tilt_deg, scale_px_per_mm=65.0)
    else:
        j_f = np.array([[65.0, 0.0, 0.0], [0.0, 0.0, -65.0]])
        j_s = np.array([[0.0, 65.0, 0.0], [0.0, 0.0, -65.0]])
    target_xy = (112.40, 58.60)
    true_offset_xy = (12.35, -8.42)
    # 标定尖三维虚拟位置：当工具走到 true_tool_at_tip 时，两视图中工具尖与标定尖重合
    true_aligned_xyz = (target_xy[0] + true_offset_xy[0], target_xy[1] + true_offset_xy[1], -6.5)
    r_f = np.array([320.0, 395.0])
    r_s = np.array([320.0, 395.0])
    # 第一次限幅移动后特意留下大于 0.01 mm 的残差。
    p0 = (true_aligned_xyz[0] - 0.535, true_aligned_xyz[1] + 0.532, -2.2)
    rng = np.random.default_rng(8)

    def obs(pose):
        dxyz = np.asarray(pose, dtype=float) - np.asarray(true_aligned_xyz, dtype=float)
        return (
            {"front": tuple(r_f + j_f @ dxyz + rng.normal(0, noise_px, 2)),
             "side": tuple(r_s + j_s @ dxyz + rng.normal(0, noise_px, 2))},
            {"front": tuple(r_f.tolist()), "side": tuple(r_s.tolist())},
        )

    travel = ((80.0, 200.0), (-10.0, 150.0), (-15.0, 5.0))
    cfg = AlignConfig(align_tol_mm=0.05, max_align_iterations=10, max_step_mm=0.5, max_total_mm=3.0, min_gap_mm=1.0)
    sess = ToolAlignmentSession(1, target_xy, travel, cfg)

    pose = p0
    probes_seen = []
    align_iters = 0
    while True:
        tp, rp = obs(pose)
        dec = sess.step(pose, tp, rp)
        if dec["status"] == "converged":
            break
        assert dec["status"] == "move", dec
        nxt = dec["target"]
        if dec["phase"] == "probing":
            probes_seen.append(tuple(round(nxt[i] - p0[i], 4) for i in range(3)))
        else:
            align_iters += 1
            assert abs(nxt[0] - pose[0]) <= 0.5 + 1e-9
            assert abs(nxt[1] - pose[1]) <= 0.5 + 1e-9
            assert nxt[2] == pytest.approx(p0[2])
            assert max(abs(nxt[i] - p0[i]) for i in range(3)) <= 3.0 + 1e-9
        pose = nxt

    assert probes_seen == [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 2.0), (0.0, 0.0, -2.0)]
    assert 1 <= align_iters <= 5
    if not noise_px:
        assert np.allclose(sess.jacobians["front"], j_f, atol=1e-6)
        assert np.allclose(sess.jacobians["side"], j_s, atol=1e-6)
        dx, _, _ = solve_view_delta(tp["front"], rp["front"], j_f[:, 0], j_f[:, 2])
        dy, _, _ = solve_view_delta(tp["side"], rp["side"], j_s[:, 1], j_s[:, 2])
        assert dec["delta_xy_mm"] == pytest.approx((dx, dy), abs=1e-9)
    assert dec["p_final"] == pose
    assert max(abs(a - b) for a, b in zip(dec["offset_xy_uncorrected"], true_offset_xy)) > 0.01
    assert dec["offset_xy"] == pytest.approx(true_offset_xy, abs=0.01)
    dx, dy = dec["delta_xy_mm"]
    assert abs(dx) <= 0.05 and abs(dy) <= 0.05
    assert dec["offset_xy"] == pytest.approx(np.array(dec["offset_xy_uncorrected"]) + [dx, dy], abs=1e-12)

    # 预计向下仅剩 0.2 mm，改为 P0+4 mm 后仍能拟合并收敛。
    p0_close = (true_aligned_xyz[0] - 0.3, true_aligned_xyz[1] + 0.2, -4.3)
    sess_col = ToolAlignmentSession(1, target_xy, travel, cfg)
    pose = p0_close
    for _ in range(3):
        tp, rp = obs(pose)
        d = sess_col.step(pose, tp, rp)
        assert d["status"] == "move"
        pose = d["target"]
    tp, rp = obs(pose)
    lift = sess_col.step(pose, tp, rp)
    assert (lift["status"], lift["kind"], lift["probe_step"]) == ("move", "lift", 4)
    assert lift["target"] == pytest.approx((*p0_close[:2], p0_close[2] + 4))
    assert lift["predicted_gap_before_lift_mm"] < 1.0
    assert lift["predicted_gap_mm"] > 2.0
    pose = lift["target"]
    move = sess_col.step(pose, *obs(pose))
    assert move["status"] == "move"
    # 12-04：探测抬到 P0+4 后，对准回到 P0 高度附近做（间隙不足时只抬到够用为止）。
    assert p0_close[2] - 1e-9 <= move["target"][2] < pose[2]
    assert move["predicted_gap_mm"] >= 2.0 - 1e-9
    assert sess_col.step(move["target"], *obs(move["target"]))["status"] == "converged"


def test_alignment_detects_swapped_front_side_cameras(monkeypatch):
    """12-04 现场：两台对刀相机 USB 插口对调后，正面像素随 Y 动、侧面随 X 动，应直接报“对调”。"""
    # 现场 12-04 实测量级：正面 u 随 X 8.5、随 Y −70 px/mm；侧面 u 随 X −85、随 Y 7.5 px/mm。
    j_f = np.array([[8.5, -70.0, 1.0], [0.5, 1.0, -74.0]])
    j_s = np.array([[-85.0, 7.5, 0.5], [1.0, 0.5, -86.0]])
    aligned = np.array((100.0, 50.0, -8.0))
    ref = np.array([320.0, 395.0])

    def obs(pose):
        d = np.asarray(pose, dtype=float) - aligned
        return ({"front": tuple(ref + j_f @ d), "side": tuple(ref + j_s @ d)},
                {"front": tuple(ref), "side": tuple(ref)})

    def fixed_gap(*_args, **_kwargs):  # 只验相机角色判定，间隙给足
        return ClearanceEvaluation("replay", 5.0, 5.0, conservative_gap_mm=5.0), {}

    monkeypatch.setattr(alignment, "evaluate_collision_gap", fixed_gap)
    sess = ToolAlignmentSession(1, (100.0, 50.0), ((80.0, 200.0), (-10.0, 150.0), (-15.0, 5.0)),
                                AlignConfig(max_total_mm=3.0, min_gap_mm=1.0))
    pose = (100.3, 50.2, -2.0)
    for _ in range(4):
        d = sess.step(pose, *obs(pose))
        assert d["status"] == "move", d
        pose = d["target"]
    d = sess.step(pose, *obs(pose))
    assert d["status"] == "failed"
    assert "对调" in d["reason"] and "USB" in d["reason"]


@pytest.mark.parametrize("lift_gain,max_total,expected_z_above_p0,blocked_by", [
    (1.0, 3.0, 0.0, None),
    (0.5, 3.0, 0.244, None),
    (0.0, 1.0, None, "累计位移"),
    (0.0, 5.0, None, "三次抬升"),
])
def test_field_replay_alignment_returns_to_p0_from_low_probe(
    monkeypatch, lift_gain, max_total, expected_z_above_p0, blocked_by,
):
    p0 = (100.0, 50.0, -33.891)
    aligned = np.array((100.5, 50.0, -37.0))
    jacobians = {
        "front": np.array([[65.0, 0.0, 0.0], [0.0, 0.0, -65.0]]),
        "side": np.array([[0.0, 65.0, 0.0], [0.0, 0.0, -65.0]]),
    }
    ref = {"front": (320.0, 395.0), "side": (320.0, 395.0)}
    actual_gaps = {0.0: 2.883, 2.0: 4.9, -2.0: 1.008}
    actual = p0

    def replay_gap(_tool, _ref, _jacobians, move_xyz, **_kwargs):
        dz = round(actual[2] - p0[2], 3)
        gap = actual_gaps[dz] + move_xyz[2]
        if dz == -2.0 and move_xyz[0] > 0:
            gap = 0.956 + lift_gain * move_xyz[2]
        return ClearanceEvaluation("replay", gap, gap, conservative_gap_mm=gap), {}

    monkeypatch.setattr(alignment, "evaluate_collision_gap", replay_gap)
    session = ToolAlignmentSession(1, tuple(aligned[:2]), config=AlignConfig(max_total_mm=max_total))
    # 回放已经实际到达的低位探测点。现在的新会话在发出第四步前也会避开这个低位。
    poses = [p0, (100.5, 50.0, p0[2]), (100.0, 50.5, p0[2]),
             (100.0, 50.0, p0[2] + 2), (100.0, 50.0, p0[2] - 2)]
    for actual in poses[:-1]:
        tip = {view: tuple(ref[view] + j @ (np.asarray(actual) - aligned)) for view, j in jacobians.items()}
        decision = session.step(actual, tip, ref)
        assert decision["status"] == "move"

    actual = poses[-1]
    tip = {view: tuple(ref[view] + j @ (np.asarray(actual) - aligned)) for view, j in jacobians.items()}
    decision = session.step(actual, tip, ref)
    assert decision["current_gap_mm"] == pytest.approx(1.008)
    if blocked_by:
        assert decision["status"] == "collision"
        assert "已尝试抬高 Z 仍不足" in decision["reason"]
        assert blocked_by in decision["reason"]
        return

    assert decision["status"] == "move"
    assert decision["predicted_gap_before_lift_mm"] == pytest.approx(0.956)
    assert decision["predicted_gap_mm"] == pytest.approx(0.956 + lift_gain * (2 + expected_z_above_p0))
    assert decision["target"] == pytest.approx((100.5, 50.0, p0[2] + expected_z_above_p0))
    assert decision["kind"] == session.history[-1]["kind"] == "lift"


@pytest.mark.parametrize("max_total,z_max,blocked_by", [
    (3.0, 0.0, None),
    (0.5, 0.0, "累计位移"),
    (3.0, -5.7, "超出行程"),
])
def test_current_low_gap_pure_lift_and_limits(max_total, z_max, blocked_by):
    actual = (100.0, 50.0, -6.0)
    ref = {"front": (320.0, 395.0), "side": (320.0, 395.0)}
    low_tip = {"front": (320.0, 355.0), "side": (320.0, 355.0)}
    session = ToolAlignmentSession(
        1, actual[:2], ((99.0, 101.0), (49.0, 51.0), (-10.0, z_max)),
        AlignConfig(max_total_mm=max_total), scales_um_per_px={"front": 20.0, "side": 20.0},
    )
    decision = session.step(actual, low_tip, ref)
    assert decision["current_gap_mm"] < 1.0
    if blocked_by:
        assert decision["status"] == "collision"
        assert "已尝试抬高 Z 仍不足" in decision["reason"]
        assert blocked_by in decision["reason"]
        return

    assert (decision["status"], decision["kind"]) == ("move", "lift")
    target = decision["target"]
    assert target[:2] == actual[:2]
    assert target[2] > actual[2]
    assert decision["predicted_gap_mm"] >= 2.0
    still_low = session.step(target, low_tip, ref)
    assert still_low["status"] == "collision"
    assert "纯抬 Z 后重新识别" in still_low["reason"]


def _oblique_main_cal() -> tuple[Calibration, tuple[int, int]]:
    K = np.array([[1162.5, 0.0, 505.0], [0.0, 1163.75, 377.5], [0.0, 0.0, 1.0]])
    D = np.array([-0.06, 0.03, 0.0002, -0.0001, 0.0])
    R = cv2.Rodrigues(np.array([0.006, 0.0086, 0.02]))[0] @ np.diag([1.0, -1.0, -1.0])
    T = np.array([-52.5, -40.0, 0.0])
    return Calibration(K, D, R, T, 0.0), (1006, 759)


def _render_cone_for_pose(pose, tip_xyz, cal, size=(1006, 759)):
    from nest_clear.tooloffset.triangulation import project_point

    w, h = size
    tx, ty, tz = tip_xyz
    apex = np.array([tx, ty, tz], dtype=float)
    base_c = np.array([tx, ty, tz - 20.0], dtype=float)
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    base_pts = [base_c + np.array([1.2 * math.cos(a), 1.2 * math.sin(a), 0.0]) for a in angles]
    uv_a = project_point(apex, pose, cal)
    uv_b = [project_point(p, pose, cal) for p in base_pts]
    pts_2d = np.array([uv_a, *[p for p in uv_b if p is not None]], dtype=np.float32)
    hull = pts_2d[cv2.convexHull(pts_2d, returnPoints=False).ravel()]
    ss = 4
    hi = np.full((h * ss, w * ss), 225.0, dtype=np.float32)
    cv2.fillPoly(hi, [np.round(hull * ss + 0.5 * (ss - 1)).astype(np.int32)], 40.0, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0.6).astype(np.uint8)


@pytest.mark.usefixtures('legacy_station_scales')
def test_fake_plc_full_register_sequence_tool1_tool2_and_guards(tmp_path, monkeypatch):
    """完整真实 Modbus TCP 寄存器交互验证：90->91->100(4步+对准)->111->130，工具2，130不一致，999与40905=2防撞。"""
    main_cal, main_size = _oblique_main_cal()
    tip_true = (92.0, 30.0, 12.0)
    tool_offsets = {1: (10.5, -5.2), 2: (-8.3, 6.4)}
    ref_uv = {"front": (320.0, 415.0), "side": (320.0, 415.0)}
    offset_ref_uv = (320.0, 555.0)
    j_front, j_side = _tilted_jacobians(tilt_deg=3.0, scale_px_per_mm=50.0)
    # 标定尖高度对应的工具尖理论重合 Z=-10.0；工具停在 Z=-6.8 时间隙 3.2 mm。
    tip_z_contact = -10.0

    # 保存真实 config + baseline + tools + camera
    save_calibration(CalibResult(main_cal, {}), tmp_path / "camera.yaml", tmp_path / "history")
    initialize_tools(tmp_path / "tools.yaml")
    save_tools(tmp_path / "tools.yaml", 1, (0.0, 0.0, -9.2), source="init")
    save_tools(tmp_path / "tools.yaml", 2, (0.0, 0.0, -9.8), source="init")
    # 也准备一套 40905=2 用的基准（target 在 ref 上方 3mm，与 40905=2 兼容）
    for tool in (1, 2):
        save_baseline(
            ToolTipBaseline(
                f"tool{tool}",
                (100.0, 30.0, -6.8),
                (
                    ViewCalib("front", (320.0, 280.0), j_front),
                    ViewCalib("side", (320.0, 280.0), j_side),
                ),
                (0.0, 0.0, -9.2 if tool == 1 else -9.8),
            ),
            tmp_path / f"tool{tool}_baseline.yaml",
            tool=tool,
            source="test",
        )

    cfg = load_config("config/nest_clear.yaml")
    scan = Scan(((160.0, 0.0), (100.0, 0.0), (160.0, 140.0)), 60.0, 70.0, 110.0)
    expected_scale = scale_um_per_px(main_cal, main_cal.plane_z, scan.z)
    small = cfg.vision.small_hair_settings
    tc = replace(
        cfg.tool_calibration,
        enabled=True,
        directory=str(tmp_path),
        cameras={"front": {"backend": "mock"}, "side": {"backend": "mock"}},
    )
    cfg = replace(
        cfg,
        tools=((0.0, 0.0, -9.2), (0.0, 0.0, -9.8)),
        travel=((50.0, 260.0), (-20.0, 160.0), (-15.0, 150.0)),
        scan=scan,
        vision=replace(
            cfg.vision,
            calibration=str(tmp_path / "camera.yaml"),
            camera_backend="mock",
            responsibility_zone=False,
            small_hair=replace(small, hair_detector=replace(small.hair_detector,
                                                           expected_um_per_px=expected_scale)),
        ),
        tool_calibration=tc,
        record_directory=str(tmp_path / "runs"),
        tool_offset={
            **cfg.tool_offset,
            "prefocus": {"enabled": False},
            "ref_tip_top": {**cfg.tool_offset["ref_tip_top"], "backend": "legacy"},
            "settle_window_s": 0.005,
            "triangulation": {
                **cfg.tool_offset["triangulation"],
                "approx_tip_z_mm": 12.0,
                "max_ray_residual_mm": 0.15,
            },
            "align": {
                **cfg.tool_offset["align"],
                "max_align_iterations": 10,
                "align_tol_mm": 0.05,
                "consistency_tolerance_mm": 0.05,
                "min_gap_mm": 1.0,
            },
        },
    )

    state = {"active_tool": 1, "tooltip_tip_offset": [0.0, 0.0, 0.0], "hide_cone": False}

    with FakePLC() as plc:
        cfg = replace(cfg, plc=replace(cfg.plc, ip=plc.host, port=plc.port))
        app = Application(cfg, "config/nest_clear.yaml")

        # 重写主相机工作线程采集：返回真实 3D 斜视圆锥渲染图
        def mock_main_execute(payload):
            pose = app.io.read_real32_block(plc.contract["actual_x"].address, 3)
            img = _render_cone_for_pose(pose, tip_true, main_cal, main_size)
            return img, {}

        app.camera.execute = mock_main_execute

        # 重写两台对刀相机模拟帧：同时渲染顶部三棱针 + 底部标定锥
        def make_calib_capture(view: str):
            J = j_front if view == "front" else j_side

            def cap():
                pose = np.asarray(app.io.read_real32_block(plc.contract["actual_x"].address, 3), dtype=float)
                mode = app.events.status.data.get("mode", "空闲")
                if mode.startswith("对刀中"):
                    # 40905=2：相对 baseline.p0 (100, 30, -6.8) 偏移
                    base_target = np.array([320.0, 280.0], dtype=float)
                    tool_uv = base_target + J @ (pose - np.array([100.0, 30.0, -6.8]) + np.asarray(state["tooltip_tip_offset"]))
                    cone = None if state["hide_cone"] else ref_uv[view]
                    return _render_backlit_scene(tuple(tool_uv), cone, tilt_deg=2.0)
                else:
                    # 40905=1：扩展合成画面的高度，覆盖 P0+4 mm 时的针身。
                    off = tool_offsets[state["active_tool"]]
                    aligned = np.array([tip_true[0] + off[0], tip_true[1] + off[1], tip_z_contact], dtype=float)
                    tool_uv = offset_ref_uv + J @ (pose - aligned)
                    return _render_backlit_scene(tuple(tool_uv), offset_ref_uv, size=(640, 620), tilt_deg=2.0)

            return cap

        for view_name in ("front", "side"):
            cam_obj = app.calib_camera.cameras[view_name]
            cam_obj.capture = make_calib_capture(view_name)

        stop = threading.Event()
        errors = []

        def loop():
            try:
                while not stop.is_set():
                    app.step()
                    time.sleep(0.002)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=loop)
        thread.start()
        try:
            def assert_latched_and_clear(expected_code: int, *, verify_reject: bool = False) -> None:
                bb = app.handle.batch.blackboard
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and (
                    not bb.read("fault_latched") or app.events.request_pending
                ):
                    time.sleep(0.002)
                assert bb.read("fault_latched") is True
                assert bb.read("fault_code") == expected_code
                if verify_reject:
                    r_latched = plc.wait_reply(plc.request(90, tool_id=1), 5)
                    assert r_latched["func_code"] == 999
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and app.events.request_pending:
                        time.sleep(0.002)
                    time.sleep(0.01)
                # 模拟 PLC 初始化清除故障锁存（同 test_camera_calibration_flow.py 写法）
                bb.write("fault_latched", False, "test")
                bb.write("fault_code", None, "test")
                bb.write("fault_reason", None, "test")

            # 1) 会话外收到 100 且 40905=1 -> 回 999 并写 40935=1
            r_oos = plc.wait_reply(plc.request(100, tool_id=1), 5)
            assert (r_oos["func_code"], r_oos["pc_tool_id"]) == (999, 1)
            assert_latched_and_clear(999, verify_reject=True)

            def run_full_tool_offset(tool: int, p0_xy: tuple[float, float], p0_z: float = -6.8):
                state["active_tool"] = tool
                plc.set_actual_xyz((162.0, 70.0, 122.0))
                tri_steps = 0
                while True:
                    rep = plc.wait_reply(plc.request(90, tool_id=1), 8)
                    assert rep["pc_tool_id"] == 1
                    tri_steps += 1
                    if rep["func_code"] == 91:
                        break
                    assert rep["func_code"] == 90, app.events.status.data.get("tooloffset")
                    plc.set_actual_xyz(rep["scan_xyz"])
                assert 4 <= tri_steps <= 6

                plc.set_actual_xyz((p0_xy[0], p0_xy[1], p0_z))
                req_code = 100 if tool == 1 else 110
                done_code = 111 if tool == 1 else 121
                probes = 0
                align_cmds = []
                while True:
                    rep = plc.wait_reply(plc.request(req_code, tool_id=1), 8)
                    assert rep["pc_tool_id"] == 1
                    if rep["func_code"] == done_code:
                        break
                    assert rep["func_code"] == req_code, app.events.status.data.get("tooloffset", {}).get("message")
                    nxt = rep[f"calibration{tool}_xyz"]
                    if probes < 4:
                        probes += 1
                    else:
                        align_cmds.append(nxt)
                    plc.set_actual_xyz(nxt)
                assert probes == 4 and len(align_cmds) >= 1

                p_final = plc.io.read_real32_block(plc.contract["actual_x"].address, 3)
                plc.set_calibration_final(tool, p_final)
                rep130 = plc.wait_reply(plc.request(130, tool_id=1), 8)
                assert (rep130["func_code"], rep130["pc_tool_id"]) == (130, 1)
                return p_final

            # 2) 完成工具 1
            p0_1 = (tip_true[0] + tool_offsets[1][0] - 0.65, tip_true[1] + tool_offsets[1][1] + 0.55)
            run_full_tool_offset(1, p0_1)
            off1 = load_offset(tmp_path / "tool_offset.yaml", 1)
            # 合成主相机锥尖的三角定位 X 偏差约 0.0153 mm，计入最终寄存器级误差。
            assert off1 == pytest.approx(tool_offsets[1], abs=0.02)
            t1_doc = yaml.safe_load((tmp_path / "tool_offset.yaml").read_text(encoding="utf-8"))["tool1"]
            assert t1_doc["baseline_stale"] is True
            tools_disk = load_tools(tmp_path / "tools.yaml")["tools"]
            assert tools_disk["tool1"]["offset_xyz"] == pytest.approx([off1[0], off1[1], -9.2], abs=1e-6)
            assert app.config.tools[0] == pytest.approx((off1[0], off1[1], -9.2), abs=1e-6)

            # 3) 紧接着从 90 重启标工具 2
            p0_2 = (tip_true[0] + tool_offsets[2][0] + 0.52, tip_true[1] + tool_offsets[2][1] - 0.48)
            run_full_tool_offset(2, p0_2)
            off2 = load_offset(tmp_path / "tool_offset.yaml", 2)
            assert off2 == pytest.approx(tool_offsets[2], abs=0.02)
            tools_disk2 = load_tools(tmp_path / "tools.yaml")["tools"]
            assert tools_disk2["tool2"]["offset_xyz"] == pytest.approx([off2[0], off2[1], -9.8], abs=1e-6)
            # 确认 tool1 未被破坏
            assert tools_disk2["tool1"]["offset_xyz"] == pytest.approx([off1[0], off1[1], -9.2], abs=1e-6)

            # 4) 验证保存路径：session_record.json 与 原图/叠加图 均落盘
            sessions_dir = list((app.events.run_directory / "tooloffset").iterdir())
            assert len(sessions_dir) == 2
            for sd in sessions_dir:
                assert (sd / "session_record.json").is_file()
                rec = json.loads((sd / "session_record.json").read_text(encoding="utf-8"))
                assert rec["outcome"] == "done"
                assert rec["replies"][-1]["reply_func"] == 130
                raw = np.array(rec["alignment"]["offset_xy_uncorrected_mm"])
                delta = np.array(rec["alignment"]["residual_xy_mm"])
                assert rec["offset_xy_mm"] == pytest.approx(raw + delta, abs=1e-12)
                target_xy = np.array(rec["triangulation"]["result"]["target_xy"])
                aligned_xy = np.array(rec["offset_xy_mm"]) + target_xy
                expected_xy = np.array(tip_true[:2]) + tool_offsets[rec["tool"]]
                assert aligned_xy == pytest.approx(expected_xy, abs=0.01)
                assert any(sd.glob("tri_s01_ovl.png"))
                first_align = rec["alignment"]["rounds"][0]["step"]
                assert (sd / f"align_s{first_align:02d}_front_ovl.png").is_file()

            # 5) 130 坐标不一致 -> 回 99，且不覆写已保存结果
            state["active_tool"] = 1
            plc.set_actual_xyz((162.0, 70.0, 122.0))
            while True:
                rep = plc.wait_reply(plc.request(90, tool_id=1), 8)
                if rep["func_code"] == 91:
                    break
                plc.set_actual_xyz(rep["scan_xyz"])
            plc.set_actual_xyz((p0_1[0] + 0.2, p0_1[1] - 0.2, -6.8))
            while True:
                rep = plc.wait_reply(plc.request(100, tool_id=1), 8)
                if rep["func_code"] == 111:
                    break
                plc.set_actual_xyz(rep["calibration1_xyz"])
            p_f = plc.io.read_real32_block(plc.contract["actual_x"].address, 3)
            # T116：130 只核对稳定后的实时坐标；40917 写什么都不影响，工具实际移动 0.5mm 才拒绝
            plc.set_calibration_final(1, (0.0, 0.0, 0.0))
            plc.set_actual_xyz((p_f[0] + 0.5, p_f[1], p_f[2]))
            rep_bad130 = plc.wait_reply(plc.request(130, tool_id=1), 8)
            assert (rep_bad130["func_code"], rep_bad130["pc_tool_id"]) == (99, 1)
            assert_latched_and_clear(99)

            # 6) 40905=1 低间隙：第四步改抬 Z 至 P0+4 mm，仍能对准。
            plc.set_actual_xyz((162.0, 70.0, 122.0))
            while True:
                rep = plc.wait_reply(plc.request(90, tool_id=1), 8)
                if rep["func_code"] == 91:
                    break
                plc.set_actual_xyz(rep["scan_xyz"])
            plc.set_actual_xyz((p0_1[0], p0_1[1], -7.8))
            for step in range(10):
                rep = plc.wait_reply(plc.request(100, tool_id=1), 8)
                assert rep["pc_tool_id"] == 1
                if rep["func_code"] == 111:
                    break
                assert rep["func_code"] == 100, app.events.status.data["tooloffset"]["message"]
                if step == 3:
                    assert rep["calibration1_xyz"][2] == pytest.approx(-3.8)
                    assert "抬 Z 探测再识别" in app.events.status.data["tooloffset"]["message"]
                plc.set_actual_xyz(rep["calibration1_xyz"])
            assert rep["func_code"] == 111
            assert plc.wait_reply(plc.request(130, tool_id=1), 8)["func_code"] == 130

            from nest_clear.calibration_chain import prepare_baseline
            baseline_file = tmp_path / 'tool1_baseline.yaml'
            old_baseline = load_baseline(baseline_file)
            xyz, lineage, chain = prepare_baseline(app.config, tmp_path / 'camera.yaml', 1, old_baseline.p0)
            baseline = replace(old_baseline, offset_xyz=xyz, tool_offset_lineage_id=lineage, baseline_chain_id=chain)
            save_baseline(baseline, baseline_file, tool=1, source='test')
            # 7) 40905=2（换针对刀）防撞：T171 间隙不足先纯抬 Z，无法继续抬升或连抬 2 次仍不足才回 131；缺标定尖回 131
            plc.set_actual_xyz((100.0, 30.0, -6.8))
            # baseline target_uv=(320, 280), ref_uv=(320, 430), 间隙 = (430-280)/50 = 3.0mm;
            # 让针尖向下错位 tip_offset_z = -2.5mm，实测间隙 0.5mm 小于 1mm -> 先保持 XY 纯抬 Z。
            state["tooltip_tip_offset"] = [0.0, 0.0, -2.5]
            rep_lift1 = plc.wait_reply(plc.request(100, tool_id=2), 8)
            assert (rep_lift1["func_code"], rep_lift1["pc_tool_id"]) == (100, 2)
            assert rep_lift1["calibration1_xyz"][:2] == pytest.approx((100.0, 30.0), abs=1e-4)
            assert rep_lift1["calibration1_xyz"][2] > -6.8
            # 模拟抬升后仍被卡住（仍维持低位间隙不足），再抬 1 次后第 3 次报 131 且含“已尝试抬高 Z 仍不足”
            rep_lift2 = plc.wait_reply(plc.request(100, tool_id=2), 8)
            assert (rep_lift2["func_code"], rep_lift2["pc_tool_id"]) == (100, 2)
            rep_col2 = plc.wait_reply(plc.request(100, tool_id=2), 8)
            assert (rep_col2["func_code"], rep_col2["pc_tool_id"]) == (131, 2)
            assert "已尝试抬高 Z 仍不足" in app.events.status.data["tooltip"]["message"]
            assert_latched_and_clear(131)

            state["tooltip_tip_offset"] = [0.0, 0.0, 0.0]
            state["hide_cone"] = True
            rep_miss2 = plc.wait_reply(plc.request(100, tool_id=2), 8)
            assert (rep_miss2["func_code"], rep_miss2["pc_tool_id"]) == (131, 2)
            assert_latched_and_clear(131)
        finally:
            stop.set()
            thread.join(3)
            app.close()
            assert not errors


def test_real_formal2_captures_ref_cone_and_legacy_regression():
    """实拍图回归（只读）：formal2 10 组两路全部识别成功并与 T99 RefConeDetector 一致 ≤0.01px；legacy 仍可选。"""
    from pathlib import Path
    from nest_clear.tooloffset.ref_tip_side import measure_ref_tip_frames
    from nest_clear.tooltip.ref_cone import RefConeDetector

    formal2 = Path("/home/shuow/nest-clear-field/20261130_cone_capture/formal2")
    if not formal2.is_dir():
        pytest.skip("实拍目录 /home/shuow/nest-clear-field/20261130_cone_capture/formal2 不存在")

    # 10 组（含必测 24/69/121/138/150 及 142–175 无针组）
    prefixes = ("000001", "000024", "000045", "000069", "000090", "000121", "000138", "000150", "000160", "000175")
    adapter_det = RefTipSideDetector()
    t99_det = RefConeDetector()
    legacy_det = RefTipSideDetector({"backend": "legacy"})

    for prefix in prefixes:
        group_frames = {}
        for view in ("front", "side"):
            matches = sorted(formal2.glob(f"{prefix}_*_{view}.png"))
            assert len(matches) == 1, f"{prefix} {view} 缺失"
            gray = cv2.imread(str(matches[0]), cv2.IMREAD_GRAYSCALE)
            assert gray is not None

            res_t99 = t99_det.detect(gray)
            res_new = adapter_det.detect(gray)
            assert res_t99.ok and res_t99.gap_resolvable and res_t99.point_uv is not None
            assert res_new.point_uv is not None and res_new.focused and res_new.gap_resolvable is True
            assert res_new.quality > 0.4
            assert math.hypot(res_new.point_uv[0] - res_t99.point_uv[0], res_new.point_uv[1] - res_t99.point_uv[1]) <= 0.01

            # 旧 legacy 后端仍可选，且在实拍平顶锥上按预期失败
            res_old = legacy_det.detect(gray)
            assert res_old.point_uv is None
            assert not res_old.focused

            group_frames[view] = [gray] * 5

        reps, meas = measure_ref_tip_frames(group_frames, {"backend": "ref_cone"}, std_max=0.3)
        assert meas["backend"] == "ref_cone"
        assert not meas["rejected"], meas["reason"]
        for view in ("front", "side"):
            assert meas["views"][view]["accepted"]
            assert math.hypot(
                meas["views"][view]["median_uv"][0] - reps[view].point_uv[0],
                meas["views"][view]["median_uv"][1] - reps[view].point_uv[1],
            ) <= 0.01


def test_gap_resolvable_false_rejected_in_tooloffset_and_tooltip_change(tmp_path):
    """gap_resolvable=False（针尖与锥影像相连）→ 工具偏移标定回 99，换针对刀按原规则回 131。"""
    from types import SimpleNamespace
    from autoweaver.motion_policy.nodes.node import Status
    from nest_clear.flow.calibration import CalibrationFailed, DetectTips, _check_tooltip_collision
    from nest_clear.flow.modes import Mode
    from nest_clear.flow.tool_offset import ToolOffset
    from nest_clear.record.events import EventRecorder
    from nest_clear.tooloffset.ref_tip_side import measure_ref_tip_frames
    from nest_clear.workers.calib_camera import CaptureImages
    from nest_clear.workers.tooloffset import ToolOffsetWorker
    from test_ref_cone import make_scene
    from test_tooltip_change import Board, Events

    touching_img, _, _ = make_scene(-2, 0.6)
    res = RefTipSideDetector().detect(touching_img)
    assert res.point_uv is None
    assert res.focused is False
    assert res.gap_resolvable is False
    assert "相连" in res.diagnostic

    frames = {"front": [touching_img] * 5, "side": [touching_img] * 5}
    _, ref_meas = measure_ref_tip_frames(frames, None, std_max=0.3)
    assert ref_meas["rejected"] is True
    assert "相连" in ref_meas["reason"]

    dual = measure_dual_tips(frames, {"front": {"method": "trident"}, "side": {"method": "trident"}}, None)
    assert dual["ok"] is False
    assert "相连" in dual["reason"]

    # 1) 换针对刀（40905=2）：DetectTips 记录缺失标定尖并触发 CalibrationFailed -> 回 131
    cfg = load_config("config/nest_clear.yaml")
    for settings in cfg.tool_calibration.detection.values():
        settings["method"] = "silhouette"
    cfg = replace(cfg, tool_calibration=replace(cfg.tool_calibration, enabled=True, directory=str(tmp_path)))
    baseline = ToolTipBaseline(
        "tool1",
        (0.0, 0.0, 0.0),
        (ViewCalib("front", (252.0, 200.0), ((20, 0, 0), (0, 0, 20))), ViewCalib("side", (252.0, 200.0), ((0, 20, 0), (0, 0, 20)))),
    )
    images = CaptureImages()
    images.frames = {"front": [touching_img] * 5, "side": [touching_img] * 5}
    images["front"] = touching_img
    images["side"] = touching_img
    bb = Board(
        task_id=11,
        request_func=100,
        plc_tool_id=2,
        mode=Mode.CALIBRATING_1,
        tooltip_baseline=baseline,
        tooltip_images=images,
        tooltip_session={"tool": 1, "images": [{"raw": {}, "overlay": {}, "iteration": 1}], "rounds": [], "task_ids": [11]},
    )
    ctx = SimpleNamespace(config=cfg, events=Events(tmp_path))
    det_node = DetectTips(ctx)
    det_node._blackboard = bb
    assert det_node.on_start() == Status.FAILURE
    assert bb.read("tooltip_ref_points") == {}
    assert "相连" in bb.read("tooltip_session")["measurements"][-1]["ref_measurement"]["reason"]

    with pytest.raises(Exception, match="对刀标定尖不可识别"):
        _check_tooltip_collision(ctx, bb, {"front": (252.0, 200.0), "side": (252.0, 200.0)})
    fail_node = CalibrationFailed(ctx)
    fail_node._blackboard = bb
    fail_node.perform()
    assert bb.read("reply_func") == 131

    # 2) 工具偏移标定（40905=1）：Worker 执行 align_step 后由 ToolOffset._handle_tool_align 统一回 99
    worker = ToolOffsetWorker()
    align_sess = ToolAlignmentSession(1, (100.0, 50.0), ((-50.0, 250.0), (-50.0, 200.0), (-20.0, 20.0)))
    align_images = CaptureImages()
    align_images.frames = {"front": [touching_img] * 5, "side": [touching_img] * 5}
    align_images["front"] = touching_img
    align_images["side"] = touching_img
    events = EventRecorder(tmp_path / "runs", run=True)
    to_ctx = SimpleNamespace(config=cfg, events=events)
    step_res = worker.execute({
        "operation": "align_step",
        "images": align_images,
        "actual": (100.0, 50.0, -5.0),
        "step_index": 1,
        "context": to_ctx,
        "session": {"directory": "s1", "tool": 1, "shots": 0},
        "align_session": align_sess,
        "task_id": 12,
    })
    assert step_res["ok"] is False
    assert "相连" in step_res["reason"]

    to_node = ToolOffset(to_ctx)
    to_bb = Board(
        task_id=12,
        request_func=100,
        plc_tool_id=1,
        mode=Mode.TOOL_OFFSET,
        tooloffset_session={
            "tool": 1,
            "plc_tool_id": 1,
            "path": tmp_path / "tool_offset.yaml",
            "hash": "abc",
            "shots": 0,
            "commands": [],
            "requests": [],
            "replies": [],
            "start_time": events.clock().isoformat(),
            "directory": "s1",
            "align_session": align_sess,
            "p0": None,
        },
        tooloffset_align_step=step_res,
    )
    to_node._blackboard = to_bb
    to_node.actual = (100.0, 50.0, -5.0)
    assert to_node._handle_tool_align() == Status.SUCCESS
    assert to_bb.read("reply_func") == 99
