"""主相机标定尖检测与多视角三角定位测试（T86-2）。"""
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import pytest
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock

from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.record.events import EventRecorder
from nest_clear.tooloffset.commands import send
from nest_clear.tooloffset.ref_tip_top import (
    RefTipTopConfig,
    RefTipTopDetector,
    render_ref_tip_top_overlay,
)
from nest_clear.tooloffset.triangulation import (
    TriangulationConfig,
    TriangulationSession,
    project_point,
    triangulate_rays,
    verify_target_xy_consistency,
)
from nest_clear.tooltip.store import initialize_tools
from nest_clear.vision.geometry import Calibration, load_calibration
from nest_clear.workers.tooloffset import ToolOffsetWorker

from test_tooloffset_alignment import _render_cone_for_pose


def _oblique_calibration() -> tuple[Calibration, tuple[int, int]]:
    """构造含 ~0.6° 倾斜与镜头畸变的相机标定参数（源自 test_camcal_core 假数据）。"""
    # Rodrigues([0.006, 0.0086, 0.02]) 的 Z 轴倾角约 0.60°
    K = np.array([[4650.0, 0.0, 2020.0], [0.0, 4655.0, 1510.0], [0.0, 0.0, 1.0]])
    D = np.array([-0.06, 0.03, 0.0002, -0.0001, 0.0])
    R = cv2.Rodrigues(np.array([0.006, 0.0086, 0.02]))[0] @ np.diag([1.0, -1.0, -1.0])
    tilt_deg = float(np.degrees(np.arccos(abs(R[2, 2]))))
    assert 0.55 <= tilt_deg <= 0.65
    T = np.array([-52.5, -40.0, 0.0])
    cal = Calibration(K, D, R, T, 0.0)
    return cal, (4024, 3036)


def _render_projected_cone(
    pose: tuple[float, float, float],
    tip_xyz: tuple[float, float, float],
    cal: Calibration,
    size: tuple[int, int],
    *,
    bg_level: float = 225.0,
    cone_level: float = 45.0,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """用物理 3D 锥体网格经主相机真实斜视投影合成灰度图。"""
    w, h = size
    # 构造锥尖在 tip_xyz、竖直朝下的真实 3D 细长标定锥（高度 20mm，底面半径 1.2mm）
    tx, ty, tz = tip_xyz
    apex = np.array([tx, ty, tz], dtype=float)
    base_center = np.array([tx, ty, tz - 20.0], dtype=float)
    axis = base_center - apex
    axis_u = axis / np.linalg.norm(axis)
    ref_v = np.array([0.0, 0.0, 1.0]) if abs(axis_u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(axis_u, ref_v)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_u, e1)

    angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    base_pts = [base_center + 1.2 * (math.cos(a) * e1 + math.sin(a) * e2) for a in angles]
    uv_apex = project_point(apex, pose, cal)
    assert uv_apex is not None
    uv_base = [project_point(p, pose, cal) for p in base_pts]
    assert all(p is not None for p in uv_base)

    # 先用凸包轮廓渲染，再反锯齿柔和混合；注意 INTER_AREA 降采样时高分辨中心需偏移 0.5*(ss-1)
    pts_2d = np.array([uv_apex, *[p for p in uv_base if p is not None]], dtype=np.float32)
    hull_idx = cv2.convexHull(pts_2d, returnPoints=False).ravel()
    poly = pts_2d[hull_idx]

    ss = 4
    shift = 0.5 * (ss - 1)
    hi = np.full((h * ss, w * ss), bg_level, dtype=np.float32)
    cv2.fillPoly(hi, [np.round(poly * ss + shift).astype(np.int32)], float(cone_level), lineType=cv2.LINE_AA)
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    if noise_sigma > 0 and rng is not None:
        img = img + rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _draw_2d_cone(
    size: tuple[int, int],
    apex: tuple[float, float],
    angle_deg: float,
    half_angle_deg: float = 24.0,
    length: float = 95.0,
    *,
    bg: str = "white",
    noise_sigma: float = 0.0,
    blur_sigma: float = 0.8,
    seed: int = 0,
) -> np.ndarray:
    """绘制任意朝向 2D 合成锥尖图（支持白/灰/渐变背景）。"""
    w, h = size
    if bg == "white":
        base = np.full((h, w), 238.0, dtype=np.float32)
    elif bg == "gray":
        base = np.full((h, w), 165.0, dtype=np.float32)
    else:
        gx = np.linspace(150.0, 230.0, w, dtype=np.float32)[None, :]
        gy = np.linspace(-10.0, 10.0, h, dtype=np.float32)[:, None]
        base = gx + gy

    rad = math.radians(angle_deg)
    ha = math.radians(half_angle_deg)
    ax, ay = apex
    # 锥体从 apex 沿 angle_deg 反方向张开
    p1 = (ax - length * math.cos(rad - ha), ay - length * math.sin(rad - ha))
    p2 = (ax - length * math.cos(rad + ha), ay - length * math.sin(rad + ha))
    poly = np.array([apex, p1, p2], dtype=np.float32)

    ss = 4
    shift = 0.5 * (ss - 1)
    mask = np.zeros((h * ss, w * ss), dtype=np.float32)
    cv2.fillPoly(mask, [np.round(poly * ss + shift).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur_sigma)
    img = base * (1.0 - 0.72 * mask)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        img += rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("angle_deg", "bg", "noise_sigma"),
    [
        (42.0, "white", 0.0),
        (135.0, "gray", 1.5),
        (-65.0, "gradient", 2.0),
        (215.0, "white", 1.0),
    ],
)
def test_ref_tip_top_detector_synthetic_cones(angle_deg, bg, noise_sigma):
    apex_true = (432.35, 318.65)
    img = _draw_2d_cone((960, 720), apex_true, angle_deg, bg=bg, noise_sigma=noise_sigma, seed=7)
    det = RefTipTopDetector()
    res = det.detect(img)
    assert res.point_uv is not None, res.diagnostic
    assert res.focused is True
    assert res.quality > 0.4
    err_px = math.hypot(res.point_uv[0] - apex_true[0], res.point_uv[1] - apex_true[1])
    assert err_px < 0.85

    ovl = render_ref_tip_top_overlay(img, res, shot_index=1, principal=(480.0, 360.0))
    assert ovl.shape == (720, 960, 3)


def test_ref_tip_top_detector_missing_and_non_unique():
    det = RefTipTopDetector()
    blank = np.full((640, 480), 230, dtype=np.uint8)
    r_miss = det.detect(blank)
    assert r_miss.point_uv is None
    assert "未识别到标定尖" in r_miss.diagnostic

    # 两个清晰锥体 -> 不唯一报错
    img1 = _draw_2d_cone((960, 720), (300.0, 260.0), 45.0, noise_sigma=0.0)
    img2 = _draw_2d_cone((960, 720), (680.0, 460.0), 120.0, noise_sigma=0.0)
    both = np.minimum(img1, img2)
    r_dup = det.detect(both)
    assert r_dup.point_uv is None
    assert "不唯一" in r_dup.diagnostic


def test_triangulation_noiseless_and_noisy_accuracy_with_06deg_tilt():
    cal, image_size = _oblique_calibration()
    # 主相机相对模组有 (-52.5, -40.0) 偏移且到不了标定尖正上方：
    # 标定尖实际在 (92.0, 30.0, 12.0)，相机在 (162.0, 70.0, 122.0) 时光心在 (109.5, 30.0, 122.0)，处于 X+ 一侧斜看
    tip_true = (92.0, 30.0, 12.0)
    first_pose = (162.0, 70.0, 122.0)
    tcfg = TriangulationConfig(
        max_ray_residual_mm=0.02,
        min_baseline_ratio=0.15,
        approx_tip_z_mm=12.0,
    )

    # 1) 无噪声精确投影三角定位：XY 误差 <= 0.002 mm
    sess = TriangulationSession(cal, first_pose, image_size, tcfg)
    pose = first_pose
    while True:
        uv = project_point(tip_true, pose, cal)
        assert uv is not None
        status = sess.add_observation(pose, uv)
        if status != "move":
            break
        pose = sess.target_pose
        assert pose is not None
        assert first_pose[0] <= pose[0] <= first_pose[0] + 10.0
        assert first_pose[1] - 10.0 <= pose[1] <= first_pose[1] + 10.0
        assert pose[2] == first_pose[2]
        pred = project_point(tip_true, pose, cal)
        assert pred is not None
        assert 0.1 * image_size[0] <= pred[0] <= 0.9 * image_size[0]
        assert 0.1 * image_size[1] <= pred[1] <= 0.9 * image_size[1]

    assert status == "done"
    assert sess.result is not None
    err_xy_noiseless = math.hypot(sess.result.tip_xyz_mm[0] - tip_true[0], sess.result.tip_xyz_mm[1] - tip_true[1])
    err_z_noiseless = abs(sess.result.tip_xyz_mm[2] - tip_true[2])
    assert err_xy_noiseless <= 0.002
    assert err_z_noiseless <= 0.005
    # 验证与生产 pixel_to_module 完全一致
    diff_prod = verify_target_xy_consistency(sess.result.tip_xyz_mm, first_pose, project_point(tip_true, first_pose, cal), cal)
    assert diff_prod < 1e-6

    # 2) 带合成渲染与检测+三帧中位+像素噪声三角定位：XY 误差 <= 0.01 mm
    # （用真实像素重投影 + 0.12 px 噪声 3 帧中位，同时用真实 RefTipTopDetector 验证合成图像）
    det = RefTipTopDetector()
    rng = np.random.default_rng(123)
    sess_noisy = TriangulationSession(cal, first_pose, image_size, tcfg)
    pose = first_pose
    while True:
        # 用 4024x3036 的 1/4 缩略验证 RefTipTopDetector，并用真 K 投影+检测抖动做 3 帧中位
        uv_true = project_point(tip_true, pose, cal)
        assert uv_true is not None
        frames_uv = [
            (uv_true[0] + float(rng.normal(0.0, 0.12)), uv_true[1] + float(rng.normal(0.0, 0.12)))
            for _ in range(3)
        ]
        med_uv = (
            float(np.median([p[0] for p in frames_uv])),
            float(np.median([p[1] for p in frames_uv])),
        )
        status = sess_noisy.add_observation(pose, med_uv)
        if status != "move":
            break
        pose = sess_noisy.target_pose
        assert pose is not None
    assert status == "done" and sess_noisy.result is not None
    err_xy_noisy = math.hypot(sess_noisy.result.tip_xyz_mm[0] - tip_true[0], sess_noisy.result.tip_xyz_mm[1] - tip_true[1])
    assert err_xy_noisy <= 0.01

    # 3) 真实渲染合成锥图端到端单目检测验证
    cal_small = Calibration(
        np.array([[1160.0, 0.0, 505.0], [0.0, 1162.0, 378.0], [0.0, 0.0, 1.0]]),
        cal.distortion,
        cal.rotation,
        cal.translation,
        0.0,
    )
    img = _render_projected_cone(first_pose, tip_true, cal_small, (1006, 759), noise_sigma=1.5, rng=rng)
    r_cone = det.detect(img)
    assert r_cone.point_uv is not None, r_cone.diagnostic
    uv_small_true = project_point(tip_true, first_pose, cal_small)
    assert math.hypot(r_cone.point_uv[0] - uv_small_true[0], r_cone.point_uv[1] - uv_small_true[1]) < 1.2


def test_triangulation_adaptive_4th_5th_view_and_failure():
    cal, image_size = _oblique_calibration()
    tip_true = (92.0, 30.0, 12.0)
    first_pose = (162.0, 70.0, 122.0)

    # 注入一个视角偏差，验证补拍后未达门限时失败。
    tcfg = TriangulationConfig(max_views=5, max_ray_residual_mm=0.02, min_baseline_ratio=0.15, approx_tip_z_mm=12.0)
    sess = TriangulationSession(cal, first_pose, image_size, tcfg)

    uv1 = project_point(tip_true, first_pose, cal)
    assert sess.add_observation(first_pose, uv1) == "move"
    p2 = sess.target_pose
    uv2 = project_point(tip_true, p2, cal)
    assert sess.add_observation(p2, uv2) == "move"
    p3 = sess.target_pose
    uv3 = project_point(tip_true, p3, cal)
    # 故意给第 3 个点加 12 px 偏差 -> max_residual 远超 0.02mm -> 应加拍第 4、第 5 个视角并在第 5 次仍失败
    assert sess.add_observation(p3, (uv3[0] + 12.0, uv3[1] - 9.0)) == "move"
    p4 = sess.target_pose
    assert p4 is not None
    assert sess.add_observation(p4, project_point(tip_true, p4, cal)) == "move"
    p5 = sess.target_pose
    assert p5 is not None
    assert sess.add_observation(p5, project_point(tip_true, p5, cal)) == "failed"
    assert sess.failure is not None
    assert "5 个视角" in sess.failure


class _SimPLC(AsyncRequestWorker):
    name = "plc"

    def __init__(self):
        super().__init__()
        self.request = (0, 0, None)
        self.actual = (162.0, 70.0, 122.0)
        self.first_actual = None
        self.replies = {}
        self.diagnostic = None

    def execute(self, payload):
        op = payload["operation"]
        if op == "request":
            return (*self.request, None)
        if op == "actual":
            actual = self.first_actual or self.actual
            self.first_actual = None
            return actual
        if op == "calibration_final":
            return self.actual
        if op == "reply":
            self.replies[payload["task_id"]] = (payload["func"], payload["coordinates"])
            self.diagnostic = payload.get("diagnostic")


class _SimMainCamera(AsyncRequestWorker):
    name = "camera"

    def __init__(self, plc: _SimPLC, cal: Calibration, tip_xyz: tuple[float, float, float], size: tuple[int, int]):
        super().__init__()
        self.plc = plc
        self.cal = cal
        self.tip_xyz = tip_xyz
        self.size = size
        self.blank = False

    def execute(self, payload):
        if self.blank:
            return np.full((self.size[1], self.size[0]), 230, dtype=np.uint8), {}
        return _render_cone_for_pose(self.plc.actual, self.tip_xyz, self.cal, self.size), {}


@pytest.fixture
def run_90(tmp_path):
    @contextmanager
    def run(plc, cam, cal, *, backend=None, calibration_path=None, **tri_overrides):
        cfg = load_config("config/nest_clear.yaml")
        top = cfg.tool_offset["ref_tip_top"]
        if backend is not None:
            top = {**top, "backend": backend}
        cal_dir = tmp_path / "calibration"
        cal_dir.mkdir()
        initialize_tools(cal_dir / "tools.yaml")
        cam_path = cal_dir / "camera.yaml"
        if calibration_path is None:
            from calibration_fixtures import write_camera
            write_camera(cam_path, cal)
        else:
            cam_path = calibration_path
        cfg = replace(
            cfg,
            tools=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            tool_calibration=replace(cfg.tool_calibration, directory=str(cal_dir)),
            tool_offset={
                **cfg.tool_offset,
                "ref_tip_top": top,
                "settle_window_s": 0.001,
                "triangulation": {
                    **cfg.tool_offset["triangulation"],
                    **tri_overrides,
                },
            },
        )

        events = EventRecorder(tmp_path, run=True)
        board = WorldBoard()
        clock = BTClock(board)
        for w in (plc, cam, ToolOffsetWorker()):
            clock.attach_worker(w)

        batch = build_batch(board, cfg, [], RequestTracker(0), events, calibration=cal, calibration_path=cam_path)
        handle = clock.submit(batch)

        def until(pred, timeout=45.0):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                clock.tick_once()
                assert handle.result is None
                if pred():
                    return
                time.sleep(0.001)
            raise AssertionError("等待超时")

        def request(task_id: int, code: int):
            plc.request = (task_id, code, 1)
            until(lambda: task_id in plc.replies and not events.request_pending)
            return plc.replies[task_id]

        try:
            yield request, batch.blackboard
        finally:
            clock.shutdown()

    return run


def test_bt_90_triangulation_loop_to_91_and_error_99(tmp_path, run_90):
    cal, _ = _oblique_calibration()
    # 使用快速尺寸相机（内参按 1/4 缩放保持视场一致）跑完整 BT 状态机与图像保存
    cal_bt = Calibration(
        np.array([[1162.5, 0.0, 505.0], [0.0, 1163.75, 377.5], [0.0, 0.0, 1.0]]),
        cal.distortion,
        cal.rotation,
        cal.translation,
        0.0,
    )
    img_size = (1006, 759)
    tip_true = (92.0, 30.0, 12.0)

    plc = _SimPLC()
    plc.actual = (162.0, 70.0, 122.0)
    cam = _SimMainCamera(plc, cal_bt, tip_true, img_size)
    with run_90(plc, cam, cal_bt, backend="legacy", approx_tip_z_mm=12.0) as (request, board):
        task = 1
        poses_seen = []
        while True:
            poses_seen.append(plc.actual)
            func, coords = request(task, 90)
            assert coords["pc_tool_id"] == 1
            if func == 91:
                break
            assert func == 90
            nxt = coords["scan_xyz"]
            assert nxt[0] >= 162.0 - 1e-9
            plc.actual = tuple(float(v) for v in nxt)
            task += 1

        assert len(poses_seen) >= 4
        session = board.read("tooloffset_session")
        state = session["triangulation_state"]
        assert len(state["views"]) == len(poses_seen)
        assert state["xyz"] is not None
        assert len(state["target_xy"]) == 2
        assert session["phase"] == "wait_tool_start"
        assert (tmp_path / "live" / "tooloffset_tri_1.jpg").is_file()

        # 再发一次遮挡无尖的 90 会话测试错误回 99
        send(tmp_path, "tooloffset_abort")
        task += 1
        func_abort, coords_abort = request(task, 100)
        assert (func_abort, coords_abort) == (99, {"pc_tool_id": 1})
        # T179b/T179c：用户放弃标定回 99 触发故障锁存，后续请求回 999；模拟 PLC 初始化清锁存后再测遮挡回 99
        assert board.read("fault_latched") is True
        assert board.read("fault_code") == 99
        task += 1
        assert request(task, 90) == (999, {"pc_tool_id": 1})
        board.write("fault_latched", False, "test")
        board.write("fault_code", None, "test")
        board.write("fault_reason", None, "test")

        cam.blank = True
        plc.actual = (162.0, 70.0, 122.0)
        for _ in range(6):
            task += 1
            func_err, coords_err = request(task, 90)
            if func_err != 90:
                break
            plc.actual = tuple(float(v) for v in coords_err["scan_xyz"])
        assert (func_err, coords_err) == (99, {"pc_tool_id": 1})
        assert board.read("mode") == Mode.IDLE
        assert board.read("fault_latched") is True
        assert board.read("fault_code") == 99


FIELD_DATA = Path("/home/shuow/nest-clear-field/20261130_maincam_reftip")


class _ReplayMainCamera(AsyncRequestWorker):
    name = "camera"

    def __init__(self, plc, views_dir, segments):
        super().__init__()
        self.plc = plc
        self.segments = segments
        self.paths = {int(p.name.split("_")[1]): p for p in views_dir.glob("frame_*.png")}
        self.next_frame = 0
        self.previous_pose = None

    def execute(self, payload):
        if self.previous_pose != self.plc.actual:
            self.previous_pose = self.plc.actual
            self.next_frame = 0
        segment = min(self.segments, key=lambda s: math.dist(s["pose_mm"], self.plc.actual))
        lo, hi = segment["trimmed_range"]
        # 长段均匀抽取 8 帧，短段重复样本以模拟同一位置连续曝光。
        frames = np.rint(np.linspace(lo, hi, 8)).astype(int) if hi - lo + 1 >= 8 else range(lo, hi + 1)
        number = frames[self.next_frame % len(frames)]
        self.next_frame += 1
        image = cv2.imread(str(self.paths[number]), cv2.IMREAD_UNCHANGED)
        assert image is not None
        return image, {"replay_frame": int(number)}


def test_bt_90_rings_field_replay(tmp_path, run_90):
    views_dir = FIELD_DATA / "views5"
    if not views_dir.is_dir():
        pytest.skip("views5 实拍回放目录不存在")
    report = json.loads((FIELD_DATA / "analysis/summary.json").read_text())
    ranges = [(202, 312), (318, 319), (325, 329), (339, 342), (353, 355), (364, 367)]
    segments = [s for s in report["segments"] if tuple(s["trimmed_range"]) in ranges]
    assert len(segments) == len(ranges)
    path = FIELD_DATA / "camera.yaml"
    plc = _SimPLC()
    plc.actual = first_pose = tuple(segments[0]["pose_mm"])
    camera = _ReplayMainCamera(plc, views_dir, segments)

    with run_90(plc, camera, load_calibration(path), calibration_path=path) as (request, board):
        for task in range(1, 7):
            func, coords = request(task, 90)
            assert coords["pc_tool_id"] == 1
            if func != 90:
                break
            plc.actual = tuple(coords["scan_xyz"])
            assert plc.actual[0] - first_pose[0] in (0.0, 10.0)
            assert plc.actual[1] - first_pose[1] in (-10.0, 0.0, 10.0)
            assert plc.actual[2] == first_pose[2]
        record = json.loads(next(tmp_path.glob("**/session_record.json")).read_text())
        assert func == 91, record["reason"]
        state = board.read("tooloffset_session")["triangulation_state"]
        reference_xy = report["triangulation_rings"]["tip_xyz_mm"][:2]
        assert math.dist(state["target_xy"], reference_xy) <= 0.02
        assert state["xy_loo_max_mm"] <= 0.08
        assert state["max_residual_mm"] <= 0.08
        assert 4 <= state["effective_views"] <= 6
        assert record["replies"][-1]["reply_func"] == 91
        for view in record["triangulation"]["views"]:
            assert view["backend"] == "rings"
            assert len(view["frames"]) == len(view["raw_paths"]) == view["frame_count"] == 8
            assert all((tmp_path / path).is_file() for path in view["raw_paths"])
            assert (tmp_path / view["overlay_path"]).is_file()
            assert all("uv" in frame and "diagnostic" in frame for frame in view["frames"])
        print(
            f'回放 {state["effective_views"]}/{task} 个有效视角，XYZ={state["xyz"]} mm，'
            f'XY 与 T102-A 相差 {math.dist(state["target_xy"], reference_xy):.6f} mm，'
            f'留一法 {state["xy_loo_max_mm"]:.6f} mm，最大残差 {state["max_residual_mm"]:.6f} mm，'
            f'RMS {state["rms_residual_mm"]:.6f} mm，基线比 {state["max_baseline_ratio"]:.6f}'
        )


def test_view_plan_skips_outside_center_and_stays_in_first_pose_range():
    cal, size = _oblique_calibration()
    first_pose = (162.0, 70.0, 122.0)
    # 起点到右侧边界很近，Y+10 的预测点会越过中央 80%。
    tip = (92.0, 5.0, 12.0)
    session = TriangulationSession(cal, first_pose, size, TriangulationConfig(approx_tip_z_mm=12.0))
    plan = [first_pose]
    while session.add_observation(plan[-1], project_point(tip, plan[-1], cal)) == "move":
        plan.append(session.target_pose)
    assert plan == [first_pose, (172.0, 70.0, 122.0), (162.0, 60.0, 122.0), (172.0, 60.0, 122.0)]
    assert session.skipped_poses == [(162.0, 80.0, 122.0), (172.0, 80.0, 122.0)]
    assert all(162 <= x <= 172 and 60 <= y <= 80 and z == 122 for x, y, z in plan)


@pytest.mark.parametrize("scenario", ["retry_ok", "retry_fail", "jitter", "xy_unstable"])
def test_bt_90_frame_quality_and_loo(tmp_path, run_90, monkeypatch, scenario):
    from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsDetector, RefTipTopRingsResult

    cal, _ = _oblique_calibration()
    plc = _SimPLC()
    first_pose = plc.actual
    if scenario == "retry_ok":
        plc.first_actual = (162.01, 70.01, 122.01)
    # 用 1/4 内参与图像尺寸减少 PNG I/O，注入等效的亚像素识别结果。
    cal = replace(cal, K=np.diag([0.25, 0.25, 1.0]) @ cal.K)
    tip = (92.0, 30.0, 12.0)
    camera = _SimMainCamera(plc, cal, tip, (1006, 759))
    camera.blank = True
    calls = {}

    def detect(_detector, _image):
        pose = plc.actual
        index = calls[pose] = calls.get(pose, 0) + 1
        if pose == first_pose and (
            scenario == "retry_fail" or scenario == "retry_ok" and (index <= 4 or 9 <= index <= 11)
        ):
            return RefTipTopRingsResult(diagnostic="模拟遮挡")
        if scenario == "xy_unstable" and pose in ((172.0, 80.0, 122.0), (172.0, 60.0, 122.0)):
            return RefTipTopRingsResult(diagnostic="模拟遮挡")
        u, v = project_point(tip, pose, cal)
        if scenario == "jitter" and pose == (172.0, 70.0, 122.0):
            u += 3 if index % 2 else -3
        if scenario == "xy_unstable" and pose == (162.0, 60.0, 122.0):
            v += 1.2
        return RefTipTopRingsResult(point_uv=(u, v), focused=True, quality=1.0, extrap_rms_px=0.1)

    monkeypatch.setattr(RefTipTopRingsDetector, "detect", detect)
    with run_90(plc, camera, cal, approx_tip_z_mm=12.0) as (request, _):
        for task in range(1, 7):
            func, coords = request(task, 90)
            if func != 90:
                break
            if scenario == "retry_ok" and task == 1:
                # T113：首视角原点取稳定窗口均值（首读 +0.01mm，后 5 读为 0，6 次均值 +0.01/6 mm），不再直接取未稳定首读。
                assert coords["scan_xyz"] == pytest.approx((172.0 + 0.01 / 6, 70.0 + 0.01 / 6, 122.0 + 0.01 / 6))
            plc.actual = tuple(coords["scan_xyz"])
        record = json.loads(next(tmp_path.glob("**/session_record.json")).read_text())
        tri = record["triangulation"]["result"]
        assert len(record["requests"]) == len(record["replies"]) == task
        if scenario in ("retry_ok", "retry_fail"):
            attempts = tri["views"][0]["attempts"]
            assert calls[first_pose] == 16
            assert len(attempts) == 2
            images = [raw for attempt in attempts for raw in attempt["raw_paths"]]
            assert len(images) == len(set(images)) == 16
            assert all((tmp_path / image).is_file() for image in images)
            if scenario == "retry_ok":
                assert func == 91
                assert [a["success_count"] for a in attempts] == [4, 5]
            else:
                assert func == 91 and task == 5
                assert tri["effective_views"] == 4
                assert tri["used_view_indices"] == [2, 3, 4, 5]
                assert tri["views"][0]["ok"] is False
                assert "原位重拍后仍识别不足" in tri["views"][0]["reason"]
        elif scenario == "jitter":
            assert func == 91 and task == 5
            assert tri["used_view_indices"] == [1, 3, 4, 5]
            assert tri["views"][1]["reason"].startswith("抖动大")
            assert tri["views"][1]["std_uv"] == pytest.approx([3, 0])
            assert tri["target_xy"] == pytest.approx(tip[:2])
        else:
            assert func == 99 and task == 6
            assert tri["max_residual_mm"] < 0.08
            assert tri["xy_loo_max_mm"] > 0.08
            assert tri["xy_stable"] is False
            assert "留一法 XY 最大变化" in record["reason"]


class _ExposureAwareMainCamera(_SimMainCamera):
    """支持曝光状态保存/设置/回读/恢复的模拟主相机。"""

    def __init__(self, plc: _SimPLC, cal: Calibration, tip_xyz: tuple[float, float, float], size: tuple[int, int]):
        super().__init__(plc, cal, tip_xyz, size)
        self.exposure_us = 6000.0
        self.exposure_auto = 1
        self.mismatch_set = False
        self.history: list[tuple[str, float | None, int | None]] = []

    def execute(self, payload):
        op = payload.get("operation")
        if op == "get_exposure_state":
            self.history.append(("get", self.exposure_us, self.exposure_auto))
            return None, {"exposure_us": self.exposure_us, "exposure_auto": self.exposure_auto}
        if op == "set_exposure":
            if self.mismatch_set:
                return None, {"exposure_us": self.exposure_us}
            self.exposure_us = float(payload["exposure_us"])
            self.exposure_auto = 0
            self.history.append(("set", self.exposure_us, self.exposure_auto))
            return None, {"exposure_us": self.exposure_us}
        if op == "restore_exposure_state":
            if payload.get("exposure_us") is not None:
                self.exposure_us = float(payload["exposure_us"])
            if payload.get("exposure_auto") is not None:
                self.exposure_auto = payload["exposure_auto"]
            self.history.append(("restore", self.exposure_us, self.exposure_auto))
            return None, {"exposure_us": self.exposure_us, "exposure_auto": self.exposure_auto}
        img, meta = super().execute(payload)
        return img, {**meta, "exposure_us": self.exposure_us}


@pytest.mark.parametrize("exit_case", ["ok_91", "fail_blank", "fail_mismatch", "abort_cmd", "interrupt_sync"])
def test_bt_90_exposure_set_readback_and_restore_all_exits(tmp_path, run_90, exit_case):
    """验证 90 流程设置 10000µs 曝光、逐视角回读记录、以及成功/失败/放弃/中断全出口恢复。"""
    cal, _ = _oblique_calibration()
    cal_bt = Calibration(
        np.array([[1162.5, 0.0, 505.0], [0.0, 1163.75, 377.5], [0.0, 0.0, 1.0]]),
        cal.distortion, cal.rotation, cal.translation, 0.0,
    )
    tip_true = (92.0, 30.0, 12.0)

    plc = _SimPLC()
    plc.actual = (162.0, 70.0, 122.0)
    cam = _ExposureAwareMainCamera(plc, cal_bt, tip_true, (1006, 759))

    if exit_case == "ok_91":
        with run_90(plc, cam, cal_bt, backend="legacy", approx_tip_z_mm=12.0) as (request, board):
            for task in range(1, 7):
                func, coords = request(task, 90)
                if func != 90:
                    break
                plc.actual = tuple(float(v) for v in coords["scan_xyz"])
            assert func == 91
            assert cam.exposure_us == 6000.0 and cam.exposure_auto == 1
            assert ("set", 10000.0, 0) in cam.history
            assert ("restore", 6000.0, 1) in cam.history
            views = board.read("tooloffset_session")["triangulation_state"]["views"]
            assert all(v["exposure_us"] == 10000.0 and v["image_mean"] is not None for v in views)
    elif exit_case == "fail_blank":
        cam.blank = True
        with run_90(plc, cam, cal_bt, backend="legacy", approx_tip_z_mm=12.0) as (request, _):
            for task in range(1, 7):
                func_err, coords = request(task, 90)
                if func_err != 90:
                    break
                plc.actual = tuple(float(v) for v in coords["scan_xyz"])
            assert func_err == 99 and task == 6
            assert cam.exposure_us == 6000.0 and cam.exposure_auto == 1
    elif exit_case == "fail_mismatch":
        cam.mismatch_set = True
        with run_90(plc, cam, cal_bt, backend="legacy", approx_tip_z_mm=12.0) as (request, _):
            func_mm, _ = request(1, 90)
            assert func_mm == 99
            assert plc.diagnostic["reason_code"] == "TOOLOFFSET-EXPOSURE"
            assert cam.exposure_us == 6000.0 and cam.exposure_auto == 1
    elif exit_case == "abort_cmd":
        with run_90(plc, cam, cal_bt, backend="legacy", approx_tip_z_mm=12.0) as (request, _):
            func_1, _ = request(1, 90)
            assert func_1 == 90
            assert cam.exposure_us == 10000.0
            send(tmp_path, "tooloffset_abort")
            func_ab, _ = request(2, 90)
            assert func_ab == 99
            assert cam.exposure_us == 6000.0 and cam.exposure_auto == 1
    else:
        from nest_clear.flow.tool_offset import ToolOffset
        cfg = load_config("config/nest_clear.yaml")
        ev = EventRecorder(tmp_path / "int_ev", run=True)
        ev.main_camera = cam
        cam.exposure_us = 10000.0
        cam.exposure_auto = 0
        batch = build_batch(WorldBoard(), cfg, [], RequestTracker(0), ev)
        board = batch.blackboard
        board.write("mode", Mode.TOOL_OFFSET, "test")
        board.write("tooloffset_session", {
            "start_time": ev.clock().isoformat(),
            "directory": "s1",
            "exposure_changed": True,
            "exposure_restored": False,
            "initial_exposure_us": 6000.0,
            "initial_exposure_auto": 1,
        }, "test")
        node = ToolOffset(SimpleNamespace(config=cfg, events=ev))
        node._blackboard = board
        node.interrupt("主程序停止")
        assert cam.exposure_us == 6000.0 and cam.exposure_auto == 1


def test_bt_90_search_roi_and_frame_outlier_rejection(tmp_path, run_90, monkeypatch):
    """验证第 1 视角中央 80% ROI、后续视角 ±300px ROI 及单视角 >10px 离群帧剔除。"""
    from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsDetector, RefTipTopRingsResult

    cal, _ = _oblique_calibration()
    cal = replace(cal, K=np.diag([0.25, 0.25, 1.0]) @ cal.K)
    plc = _SimPLC()
    first_pose = plc.actual
    tip = (92.0, 30.0, 12.0)
    camera = _SimMainCamera(plc, cal, tip, (1006, 759))
    camera.blank = True
    seen_rois: dict[tuple[float, float, float], list[tuple[int, int, int, int]]] = {}
    calls: dict[tuple[float, float, float], int] = {}

    def detect(_detector, image, roi=None):
        pose = plc.actual
        seen_rois.setdefault(pose, []).append(roi)
        idx = calls[pose] = calls.get(pose, 0) + 1
        u, v = project_point(tip, pose, cal)
        # 在第 2 视角注入 2 帧 >10px 离群点（第 3 帧 +18px，第 6 帧 -25px），其余 6 帧正常
        if pose != first_pose and len(seen_rois) == 2 and idx in (3, 6):
            u += 18.0 if idx == 3 else -25.0
        return RefTipTopRingsResult(point_uv=(u, v), focused=True, quality=1.0, extrap_rms_px=0.1)

    monkeypatch.setattr(RefTipTopRingsDetector, "detect", detect)
    with run_90(plc, camera, cal, approx_tip_z_mm=12.0) as (request, _):
        for task in range(1, 7):
            func, coords = request(task, 90)
            if func != 90:
                break
            plc.actual = tuple(coords["scan_xyz"])
        assert func == 91
        record = json.loads(next(tmp_path.glob("**/session_record.json")).read_text())
        views = record["triangulation"]["views"]
        # 第 1 视角：中央 80% ROI
        assert seen_rois[first_pose][0] == (101, 76, 905, 683)
        # 后续视角：预测点 ±300px ROI（截断到 1006x759）
        for v in views[1:]:
            pred = v["predicted_uv"]
            expected_roi = (
                max(0, int(round(pred[0] - 300))),
                max(0, int(round(pred[1] - 300))),
                min(1006, int(round(pred[0] + 300))),
                min(759, int(round(pred[1] + 300))),
            )
            assert v["search_roi"] == list(expected_roi)
        # 第 2 视角应剔除 2 个离群帧，保留 6 帧且 std_uv 为 0
        v2 = views[1]
        assert v2["success_count"] == 6
        assert [f["frame"] for f in v2["frames"] if f["outlier"]] == [3, 6]
        assert v2["std_uv"] == pytest.approx([0.0, 0.0])


FIELD_T112_SESSION = Path(
    "/home/shuow/nest-clear-field/20261130_tooloffset2/tooloffset/20261130_063732_206836/session_record.json"
)


def test_t112_defaults_and_view_order():
    """验证 T112 默认门限（0.08mm）与反光视角 (X+10,Y-10) 排在最后。"""
    from nest_clear.tooloffset.triangulation import VIEW_OFFSETS_MM

    cfg = load_config("config/nest_clear.yaml")
    tri_cfg = cfg.tool_offset["triangulation"]
    assert tri_cfg["xy_loo_tol_mm"] == pytest.approx(0.08)
    assert tri_cfg["max_ray_residual_mm"] == pytest.approx(0.08)
    assert TriangulationConfig().xy_loo_tol_mm == pytest.approx(0.08)
    assert TriangulationConfig().max_ray_residual_mm == pytest.approx(0.08)
    assert VIEW_OFFSETS_MM == ((0, 0), (10, 0), (0, 10), (0, -10), (10, 10), (10, -10))


def test_t112_field_replay_and_view6_failure(tmp_path, run_90, monkeypatch):
    """回放现场 20261130_063732_206836 5 视角数据：0.0617<=0.08 在第 5 视角回 91，模拟第 6 视角失败不影响结果。"""
    from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsDetector, RefTipTopRingsResult

    cam_path = FIELD_DATA / "camera.yaml"
    if not FIELD_T112_SESSION.is_file() or not cam_path.is_file():
        pytest.skip("T112 现场回放数据不存在")

    field_rec = json.loads(FIELD_T112_SESSION.read_text(encoding="utf-8"))
    field_views = field_rec["triangulation"]["views"]
    first_pose = tuple(field_rec["triangulation"]["result"]["first_pose"])
    cal = load_calibration(cam_path)
    size = tuple(field_views[0]["size"])

    # 1) 直接回放 TriangulationSession：min_views=5 时在第 5 视角即满足 0.0617<=0.08 回 done
    sess5 = TriangulationSession(cal, first_pose, size, TriangulationConfig(min_views=5))
    for v in field_views[:5]:
        step = sess5.add_observation(tuple(v["pose"]), tuple(v["uv"]), frame_std_uv=tuple(v["std_uv"]), quality=v["quality"])
    assert step == "done"
    assert sess5.shots == 5
    assert sess5.result is not None
    assert sess5.result.xy_loo_max_mm == pytest.approx(0.0616648, abs=1e-4)
    assert sess5.result.xy_loo_max_mm <= 0.08
    assert sess5.result.max_residual_mm <= 0.08
    # 模拟第 6 视角失败不影响已满足的结果
    step_v6 = sess5.add_failed_observation(tuple(field_views[5]["pose"]), field_views[5]["reason"])
    assert step_v6 == "done"
    assert sess5.result.ok is True
    assert len(sess5.views) == 5

    # 2) 默认 min_views=4 在第 4 视角即满足 (0.0596<=0.08) 回 done（不必拍满）
    sess4 = TriangulationSession(cal, first_pose, size, TriangulationConfig())
    for idx, v in enumerate(field_views[:5], 1):
        step4 = sess4.add_observation(tuple(v["pose"]), tuple(v["uv"]), frame_std_uv=tuple(v["std_uv"]), quality=v["quality"])
        if step4 != "move":
            break
    assert step4 == "done" and idx == 4
    assert sess4.result is not None
    assert sess4.result.xy_loo_max_mm <= 0.08
    assert sess4.result.max_residual_mm <= 0.08

    # 3) 完整 BT 90 状态机回放（min_views=5，第 6 视角置为失败），验证第 5 视角即回 91
    plc = _SimPLC()
    plc.actual = tuple(field_views[0]["pose"])
    plc.first_actual = first_pose
    # 内参与像素等比缩放 1/4（不改变三维射线方向）以减少 12MP PNG 写入耗时
    scale = 0.25
    cal_scaled = replace(cal, K=np.diag([scale, scale, 1.0]) @ cal.K)
    camera = _SimMainCamera(plc, cal_scaled, (0.0, 0.0, 0.0), (1006, 759))
    camera.blank = True

    def detect_scaled(_detector, _image, roi=None):
        matched = min(field_views, key=lambda item: math.dist(item["pose"], plc.actual))
        if matched["index"] == 6:
            return RefTipTopRingsResult(diagnostic="模拟强反光失败")
        u, v = matched["uv"]
        return RefTipTopRingsResult(
            point_uv=(u * scale, v * scale),
            focused=True,
            quality=float(matched["quality"]),
            extrap_rms_px=0.5,
        )

    monkeypatch.setattr(RefTipTopRingsDetector, "detect", detect_scaled)
    with run_90(plc, camera, cal_scaled, calibration_path=cam_path, min_views=5) as (request, board):
        for task in range(1, 7):
            func, coords = request(task, 90)
            if func != 90:
                break
            nxt = tuple(float(v) for v in coords["scan_xyz"])
            # 使用现场对应视角的实际坐标
            matched_next = min(field_views, key=lambda item: math.dist(item["pose"], nxt))
            plc.actual = tuple(matched_next["pose"])
        assert func == 91 and task == 5
        state = board.read("tooloffset_session")["triangulation_state"]
        assert state["effective_views"] == 5
        assert state["xy_loo_max_mm"] == pytest.approx(0.0616648, abs=1e-3)
        assert state["xy_loo_max_mm"] <= 0.08
        assert state["max_residual_mm"] <= 0.08
        assert state["xy_stable"] is True


def test_t112_single_view_fail_continues_and_under_min_views_returns_99(tmp_path, run_90, monkeypatch):
    """验证单视角失败继续拍下一视角；有效视角 <4 时全部拍完回 99 并写明有效视角数与原因。"""
    from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsDetector, RefTipTopRingsResult

    cal, _ = _oblique_calibration()
    cal = replace(cal, K=np.diag([0.25, 0.25, 1.0]) @ cal.K)
    tip = (92.0, 30.0, 12.0)
    first_pose = (162.0, 70.0, 122.0)

    # 3 个视角识别失败 -> 6 个规划视角拍完后仅 3 个有效视角 (<4) -> 回 99 且写明有效视角数与原因
    plc = _SimPLC()
    plc.actual = first_pose
    camera = _SimMainCamera(plc, cal, tip, (1006, 759))
    camera.blank = True
    fail_poses = {(172.0, 70.0, 122.0), (162.0, 60.0, 122.0), (172.0, 60.0, 122.0)}

    def detect(_detector, _image, roi=None):
        if plc.actual in fail_poses:
            return RefTipTopRingsResult(diagnostic="模拟强反光遮挡")
        u, v = project_point(tip, plc.actual, cal)
        return RefTipTopRingsResult(point_uv=(u, v), focused=True, quality=1.0, extrap_rms_px=0.1)

    monkeypatch.setattr(RefTipTopRingsDetector, "detect", detect)
    with run_90(plc, camera, cal, approx_tip_z_mm=12.0) as (request, _):
        for task in range(1, 7):
            func, coords = request(task, 90)
            if func != 90:
                break
            plc.actual = tuple(float(v) for v in coords["scan_xyz"])
        assert func == 99 and task == 6
        record = json.loads(next(tmp_path.glob("**/session_record.json")).read_text())
        tri = record["triangulation"]["result"]
        assert tri["effective_views"] == 3
        assert len(tri["views"]) == 6
        assert sum(1 for v in tri["views"] if not v["ok"]) == 3
        assert "有效 3" in record["reason"]
        assert "至少需要 4 个有效视角" in record["reason"]
        assert "原位重拍后仍识别不足" in record["reason"]
