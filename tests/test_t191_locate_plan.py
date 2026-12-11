"""用合成菲林及现场离线图片验证开盘定位、覆盖和握手。"""

from dataclasses import replace
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock
from nest_clear.config import _film_window_config, load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.work_cycle import Reply, State, WorkCycle
from nest_clear.guard import GuardError
from nest_clear.plan.window_views import in_polygon, plan_window_views
from nest_clear.record.events import EventRecorder
from nest_clear.record.images import ImageArchive
from nest_clear.record.summary import TraySummary
from nest_clear.ui.model import picking_text, status_indicators
from nest_clear.vision.detector import PixelTarget
from nest_clear.vision.film_window import FilmPose, consistent_frames
from nest_clear.vision.fine import FineResult
from nest_clear.vision.geometry import Calibration, load_calibration, pixel_to_module
from nest_clear.workers.vision import HairDetector, VisionWorker, stub_observation
from test_flow_recovery_no_tcp import MemoryPLC
from test_t190_film_window import COARSE, FIELD, FINE, draw_marker, project


LEGACY = [(155., 0., -3.), (155., 50., -3.)]


@pytest.fixture
def config():
    cfg = load_config("config/nest_clear.yaml")
    exposure = replace(cfg.vision.exposure_gate, shadow_record=False)
    return replace(cfg, vision=replace(cfg.vision, exposure_gate=exposure))


@pytest.fixture(scope="module")
def calibration():
    return Calibration(np.array([[2440., 0., 1095.], [0., 2441., 855.], [0., 0., 1.]]),
                       np.array([-.08, .045, .0002, -.0003, -.02]),
                       np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]]),
                       np.array([.25, -.1, 0.]), -120.6)


@pytest.fixture(scope="module")
def nominal():
    return FilmPose(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]),
                    np.array([156.8, -40., -125.]))


def shifted(film, dx=5., degrees=1.):
    radians = math.radians(degrees)
    rotation = cv2.Rodrigues(np.array([0., 0., radians]))[0]
    center = film.corners_xyz([[128.5, 68.5]])[0]
    translation = center + [dx, 0., 0.] + rotation @ (film.translation - center)
    return FilmPose(rotation @ film.rotation, translation)


def scene(cfg, cal, film, pose, *, occluded=0.):
    """将布局中的标记投影到含畸变画幅，可覆盖指定比例的可见标记。"""
    image = np.full((1660, 2200), 220, np.uint8)
    if occluded == 1.:
        return image
    layout = cfg.vision.film_window.layout_data
    r, t = film.camera_extrinsics(pose, cal)
    ids = list(layout.marker_corners)
    all_uv = np.concatenate(list(layout.marker_corners.values()))
    targets = project(all_uv, cv2.Rodrigues(r)[0], t, cal).reshape(-1, 4, 2)
    visible = [(i, target) for i, target in zip(ids, targets)
               if (target >= 5).all() and (target <= [image.shape[1] - 5, image.shape[0] - 5]).all()]
    hidden = set(np.random.default_rng(191).choice(len(visible), math.ceil(occluded * len(visible)), replace=False))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    for index, (marker, target) in enumerate(visible):
        draw_marker(image, cv2.aruco.generateImageMarker(dictionary, marker, 96), target)
        if index in hidden:
            cv2.fillConvexPoly(image, np.rint(target).astype(np.int32), 195)
    return image


def make_worker(cfg, cal):
    return VisionWorker(HairDetector(cfg.vision.hair_detector), cal, 0., 30, cfg.vision)


def make_cycle(cfg, **kwargs):
    positions = tuple((*xy, cfg.scan.z) for xy in cfg.vision.film_window.locate_xy)
    return WorkCycle(LEGACY, lambda xyz, pose: pose, lambda xyz: (xyz, xyz), cfg.vision,
                     locate_positions=positions, **kwargs)


def locate(worker, cfg, cycle, pose, image):
    return worker.execute(dict(work_action="locate", cycle=cycle, image=image, pose=pose,
                               scan_z=cfg.scan.z, min_overlap_mm=cfg.scan.min_overlap_mm, travel=cfg.travel))


def advance_location(cycle, result):
    if "error" in result:
        raise result["error"]
    return cycle.on_locate(result["frame"], result["calibration_token"], result.get("plan"))


def acquire(cfg, cal, films, occlusions):
    worker, cycle = make_worker(cfg, cal), make_cycle(cfg)
    reply = cycle.start()
    results = []
    for film, blocked in zip(films, occlusions):
        assert cycle.expect(20) == "locate"
        pose = reply.scan_xyz
        result = locate(worker, cfg, cycle, pose, scene(cfg, cal, film, pose, occluded=blocked))
        results.append(result)
        if "error" in result:
            break
        reply = advance_location(cycle, result)
        if cycle.state == State.WAIT_COARSE:
            break
    return worker, cycle, results, reply


@pytest.mark.parametrize("occluded", [0., .6])
def test_two_frames_and_partial_occlusion(config, calibration, nominal, occluded):
    worker, cycle, results, reply = acquire(config, calibration, [nominal] * 2, [occluded] * 2)
    assert cycle.state == State.WAIT_COARSE and cycle.view_index == 0
    assert reply.scan_xyz == cycle.views[0] and reply.removable_count == 0
    assert cycle.film_plan.frame_indices == (1, 2)
    assert cycle.film_plan.residual_px < 1
    for result in results:
        assert len(result["frame"].markers) >= config.vision.film_window.min_markers
        assert result["frame"].residual_px < 1.
    expected = nominal.corners_xyz(worker._film_window.inner)
    assert np.linalg.norm(np.asarray(cycle.film_plan.corners_xyz) - expected, axis=1).max() <= .5
    assert len(cycle.views) == 6


@pytest.mark.parametrize("failure", ["covered", "moved"])
def test_backup_frame_selected(config, calibration, nominal, failure):
    second = shifted(nominal, 3., 0.) if failure == "moved" else nominal
    occlusions = [0., float(failure == "covered"), 0.]
    _, cycle, results, reply = acquire(config, calibration, [nominal, second, nominal], occlusions)
    assert len(results) == 3
    assert results[1].get("plan") is None and results[1].get("error") is None
    assert results[2]["frame"].camera_pose == (60., 75., -3.)
    assert cycle.film_plan.frame_indices == (1, 3)
    assert reply.scan_xyz == cycle.views[0]
    if failure == "moved":
        assert results[1]["differences"][0, 1] == pytest.approx(3., abs=.15)
    else:
        assert len(results[1]["frame"].markers) == 0


def test_all_three_frames_fail_and_no_hair_detection(config, calibration, nominal, monkeypatch):
    worker = make_worker(config, calibration)
    detector = Mock(side_effect=AssertionError("定位阶段调用了毛检测"))
    monkeypatch.setattr(worker.detector, "detect", detector)
    cycle = make_cycle(config)
    reply = cycle.start()
    for index in range(3):
        pose = reply.scan_xyz
        image = scene(config, calibration, nominal, pose, occluded=1.)
        result = locate(worker, config, cycle, pose, image)
        if index < 2:
            reply = advance_location(cycle, result)
    with pytest.raises(GuardError) as error:
        advance_location(cycle, result)
    assert error.value.code == "FILM-WINDOW"
    assert error.value.where == "标定框定位"
    assert error.value.what.count("检出标记 0 个，残差 不可用") == 3
    assert "差值" in error.value.what
    assert cycle.views == () and cycle.film_plan is None
    detector.assert_not_called()


def check_grid(views, corners, cal, fov, *, min_overlap):
    """在转动后的内框上逐点检查覆盖，并从主点坐标复算重叠。"""
    centers = np.asarray([pixel_to_module(cal.K[0, 2], cal.K[1, 2], xyz, cal)[:2] for xyz in views])
    columns = [np.unique(centers[:, axis].round(8)) for axis in (0, 1)]
    assert all(np.all(width - np.diff(values) >= min_overlap)
               for width, values in zip(fov, columns))
    grid = np.linspace(0., 1., 81)
    a, b, c, d = corners
    points = ((1 - grid)[:, None] * a + grid[:, None] * b)[:, None, :] * (1 - grid)[None, :, None]
    points += ((1 - grid)[:, None] * d + grid[:, None] * c)[:, None, :] * grid[None, :, None]
    coverage = np.all(np.abs(points[:, :, None, :] - centers) <= np.asarray(fov) / 2 + 1e-8, axis=-1)
    assert coverage.any(axis=-1).all()


def test_translation_rotation_coverage_and_limits(config, calibration, nominal):
    worker, reference, _, _ = acquire(config, calibration, [nominal] * 2, [0.] * 2)
    moved = shifted(nominal)
    _, cycle, _, _ = acquire(config, calibration, [moved] * 2, [0.] * 2)
    plan = cycle.film_plan
    inner = worker._film_window.inner
    corners = np.asarray(plan.corners_xyz)[:, :2]
    assert np.linalg.norm(np.asarray(plan.corners_xyz) - moved.corners_xyz(inner), axis=1).max() <= .5
    old_views = np.asarray(reference.views)
    assert not np.allclose(old_views, plan.scan.views)
    assert np.mean(np.asarray(plan.scan.views)[:, 0] - old_views[:, 0]) == pytest.approx(5., abs=.15)
    assert plan.scan.views[0][0] > plan.scan.views[-1][0]
    assert plan.scan.views[0][1] > plan.scan.views[2][1]
    check_grid(plan.scan.views, corners, calibration, plan.scan.fov_mm, min_overlap=config.scan.min_overlap_mm)
    # 夹紧高 X 侧的一排相机位后仍覆盖内框，且实际下发留足行程余量。
    clamp = ((45., 110.), config.travel[1], config.travel[2])
    clamped = plan_window_views(corners, calibration, config.scan.z, (1660, 2200),
                                config.scan.min_overlap_mm, clamp)
    assert max(v[0] for v in clamped.views) == pytest.approx(109.8)
    check_grid(clamped.views, corners, calibration, clamped.fov_mm, min_overlap=config.scan.min_overlap_mm)
    narrow = ((100., 170.), config.travel[1], config.travel[2])
    with pytest.raises(GuardError, match="X小值侧缺 [0-9.]+ mm") as error:
        plan_window_views(corners, calibration, config.scan.z, (1660, 2200), config.scan.min_overlap_mm, narrow)
    assert error.value.code == "FILM-WINDOW-COVERAGE"


def normal_frame(worker, cycle, image, pose):
    return worker.execute(dict(work_action="coarse", cycle=cycle, pose=pose, image=image))


def test_shift_guard_fallback_and_fresh_tray(config, calibration, nominal, monkeypatch):
    window = replace(config.vision.film_window, tray_shift_mm=1.5)
    config = replace(config, vision=replace(config.vision, film_window=window))
    worker, tray, _, _ = acquire(config, calibration, [nominal] * 2, [0.] * 2)
    detector = Mock(return_value=[])
    monkeypatch.setattr(worker.detector, "detect", detector)
    position = tray.locate_positions[0]
    result = normal_frame(worker, tray, scene(config, calibration, nominal, position), position)
    assert result["film_window"]["source"] == "markers"
    empty = scene(config, calibration, nominal, position, occluded=1.)
    assert normal_frame(worker, tray, empty, position)["film_window"]["source"] == "tray_pose"
    changed = scene(config, calibration, shifted(nominal), position)
    with pytest.raises(GuardError, match="料盘在挑取过程中移动") as error:
        normal_frame(worker, tray, changed, position)
    assert error.value.code == "FILM-WINDOW-SHIFT"

    new = make_cycle(config, tray=tray.tray)
    assert new.start().scan_xyz == new.locate_positions[0]
    assert new.views == () and new.film_plan is None and new.locate_frames == ()
    with pytest.raises(GuardError, match="FILM-WINDOW"):
        normal_frame(worker, new, empty, position)
    # 新盘重新解算，允许与上一盘有明显位置差。
    for xyz in new.locate_positions[:2]:
        reply = advance_location(new, locate(worker, config, new, xyz, scene(config, calibration, shifted(nominal), xyz)))
    assert reply.scan_xyz == new.views[0] and new.views != tray.views

    worker.update_calibration(calibration)
    with pytest.raises(GuardError, match="相机标定已更新"):
        normal_frame(worker, tray, empty, position)


def test_rotated_pick_region_and_fine_out_of_range(config, calibration, nominal):
    _, cycle, _, _ = acquire(config, calibration, [shifted(nominal)] * 2, [0.] * 2)
    polygon = cycle.film_plan.pick_window
    xy = np.asarray(polygon)
    low, high = xy.min(axis=0), xy.max(axis=0)
    outside = next(tuple(p) for p in ([low[0], low[1]], [low[0], high[1]], [high[0], low[1]], [high[0], high[1]])
                   if not in_polygon(p, polygon))
    inside = tuple(xy.mean(axis=0))
    pose = cycle.views[0]
    obs_out = SimpleNamespace(status="eligible", reason=None, area=4., target=SimpleNamespace(xyz=(*outside, -120.6)))
    obs_in = SimpleNamespace(status="eligible", reason=None, area=2., target=SimpleNamespace(xyz=(*inside, -120.6)))
    # 旧矩形与转动后的本盘四边形取交集。
    cycle._params = replace(cycle._params, pick_region_mm=((inside[0] - 1, inside[0] + 1), (low[1], high[1])))
    assert cycle.in_pick_region((*inside, -120.6))
    assert not cycle.in_pick_region((inside[0] + 2., inside[1], -120.6))
    reply = cycle.on_coarse(pose, [obs_out, obs_in])
    assert reply.removable_count == 1 and obs_out.status == "out_of_range"
    reply = cycle.on_fine(pose, FineResult("ok", target_xyz=(*outside, -120.6)))
    assert reply.func_code == 1 and reply.event["reason"] == "fine_out_of_range"


@pytest.mark.parametrize("update", [
    {"locate_xy": [[130., 0.]]}, {"locate_xy": [[130., 0.], [130., 0.]]},
    {"locate_xy": [[False, 0.], [130., 170.]]}, {"min_locate_frames": 4},
    {"min_locate_frames": True}, {"frame_consistency_mm": 0}, {"tray_shift_mm": float("nan")},
])
def test_locate_config_validation(update):
    with pytest.raises(GuardError, match="vision.film_window"):
        _film_window_config(update, "config/nest_clear.yaml")


def test_real_joint_fit_and_plan(config):
    paths = [next(FIELD.glob(f"{prefix}*.png"), None) for prefix in ("000001", "000002")]
    if any(path is None for path in paths) or not (FIELD / "camera.yaml").exists():
        pytest.skip("T190 实拍回归文件缺失")
    cal = load_calibration(FIELD / "camera.yaml")
    worker, cycle = make_worker(config, cal), make_cycle(config)
    cycle.start()
    for path, pose in zip(paths, (COARSE, FINE)):
        image = cv2.imread(str(path))
        result = locate(worker, config, cycle, pose, image)
        assert result["frame"].residual_px <= 1.
        advance_location(cycle, result)
    assert cycle.state == State.WAIT_COARSE
    plan = cycle.film_plan
    xyz = np.asarray(plan.corners_xyz)
    assert np.linalg.norm(xyz - np.roll(xyz, -1, axis=0), axis=1) == pytest.approx([207, 87, 207, 87], abs=.3)
    _, differences = consistent_frames(cycle.locate_frames, worker._film_window.inner, 1.)
    assert differences[0, 1] <= .5
    assert len(plan.scan.views) == 6
    check_grid(plan.scan.views, xyz[:, :2], cal, plan.scan.fov_mm, min_overlap=config.scan.min_overlap_mm)
    print("实拍", [(len(x.markers), x.residual_px) for x in cycle.locate_frames], "帧间四角差", differences,
          "联合残差", plan.residual_px, "四角", xyz.tolist(), "视野", plan.scan)


class TrayCamera(AsyncRequestWorker):
    """以内存提供当前定位位的图像和采图元数据。"""

    name = "camera"

    def __init__(self, plc, cfg, cal, nominal):
        super().__init__()
        self.plc, self.cfg, self.cal, self.nominal = plc, cfg, cal, nominal

    def execute(self, payload):
        stage = payload["stage"]
        image = scene(self.cfg, self.cal, self.nominal, self.plc.actual) if stage == "locate" else np.full((64, 64), 220, np.uint8)
        return image, dict(width=image.shape[1], height=image.shape[0])


class TrayVision(VisionWorker):
    """定位走真实算法，毛候选使用确定性数据以验证完整握手。"""

    def __init__(self, cfg, cal):
        super().__init__(HairDetector(cfg.vision.hair_detector), cal, 0., 30, cfg.vision)
        self.actions = []

    def execute(self, payload):
        cycle, stage, pose = payload["cycle"], payload["work_action"], payload["pose"]
        self.actions.append(stage)
        if stage == "locate":
            return super().execute(payload)
        assert payload["scan_path"] == cycle.views and payload["scan"] == cycle.views[cycle.view_index]
        if stage == "fine":
            target = cycle.current_target().target.xyz
            return {"observations": [], "fine_result": FineResult("ok", target_xyz=target)}
        if cycle.view_index == 0 and cycle.coarse_shots == 0:
            u, v = self.calibration.K[:2, 2]
            return {"observations": [stub_observation(PixelTarget(u, v, 1.), pose, self.calibration)]}
        return {"observations": []}


def test_complete_memory_handshake_and_record(config, calibration, nominal, tmp_path, calibrated_default_chain):
    cfg = replace(config, record_directory=str(tmp_path))
    board, plc = WorldBoard(), MemoryPLC()
    clock = BTClock(board)
    vision = TrayVision(cfg, calibration)
    for worker in (plc, TrayCamera(plc, cfg, calibration, nominal), vision):
        clock.attach_worker(worker)
    events = EventRecorder(tmp_path, run=True)
    TraySummary(events)
    events.archive = ImageArchive(events, True, "png", 3, 30)
    batch = build_batch(board, cfg, LEGACY, RequestTracker(0), events, calibration=calibration)
    handle = clock.submit(batch)
    task = 0

    def request(code, pose=None):
        nonlocal task
        task += 1
        if pose is not None:
            plc.actual = pose
        plc.request = (task, code, None)
        deadline = time.monotonic() + 5
        while task not in plc.replies and time.monotonic() < deadline:
            clock.tick_once()
            assert handle.result is None
            time.sleep(.001)
        assert task in plc.replies
        return plc.replies[task]

    try:
        func, coords = request(1)
        assert (func, coords) == (1, {"scan_xyz": (130., 0., -3.)})
        cycle = batch.blackboard.read("work_cycle")
        assert cycle.views == () and cycle.state == State.WAIT_LOCATE
        assert "定位标定框" in picking_text(dict(state=cycle.state.value, tray=1, total_views=0))
        supervisor = dict(pid=1, child_pid=2, child_state="运行")
        main = dict(mode="挑毛中", picking=dict(state=cycle.state.value, total_views=0))
        assert status_indicators(supervisor, main, supervisor_age=0)["主程序"][1] == "定位标定框"

        func, coords = request(20, coords["scan_xyz"])
        assert (func, coords) == (1, {"scan_xyz": (130., 170., -3.), "removable_count": 0})
        func, coords = request(20, coords["scan_xyz"])
        assert (func, coords) == (1, {"scan_xyz": cycle.views[0], "removable_count": 0})
        assert cycle.state == State.WAIT_COARSE and len(cycle.views) == 6

        func, coords = request(20, coords["scan_xyz"])
        assert func == 1 and coords["removable_count"] == 1
        func, coords = request(20, coords["scan_xyz"])
        assert func == 3 and {"pick1_xyz", "pick2_xyz"} == set(coords)
        assert request(60) == (60, {})
        func, coords = request(1)
        assert func == 1 and coords["scan_xyz"] == cycle.views[0]
        for _ in cycle.views:
            func, coords = request(20, coords["scan_xyz"])
        assert (func, coords) == (9, {"removable_count": 0})

        assert request(1) == (1, {"scan_xyz": (130., 0., -3.)})
        fresh = batch.blackboard.read("work_cycle")
        assert fresh is not cycle and fresh.views == () and fresh.film_plan is None
    finally:
        clock.shutdown()
        events.archive.close()

    rows = [json.loads(line) for line in (events.run_directory / "events.jsonl").read_text().splitlines()]
    locate_rows = [row for row in rows if row["event"] == "film_locate"]
    assert [row["index"] for row in locate_rows] == [1, 2]
    captures = [r for r in rows if r["event"] == "capture" and r.get("kind") == "locate"]
    assert [row["shot"] for row in captures] == ["l01", "l02"]
    for row in captures:
        assert (tmp_path / row["raw_path"]).is_file()
        assert (tmp_path / row["ovl_path"]).is_file()
    plans = [row for row in rows if row["event"] == "film_window_plan"]
    assert len(plans) == 1 and plans[0]["total_views"] == len(cycle.views)
    assert not any(r["event"] == "detection" and r.get("kind") == "locate" for r in rows)
    progress = [r["total_views"] for r in rows if r["event"] == "work_cycle"]
    assert progress[:3] == [0, 0, 6] and progress[-1] == 0
    summary = json.loads((events.run_directory / "summary.jsonl").read_text().splitlines()[0])
    assert summary["locate_shots"] == 2 and summary["scans"] == 8
    assert vision.actions[:5] == ["locate", "locate", "coarse", "fine", "coarse"]


@pytest.mark.parametrize("film,repeat,enabled", [(False, False, False), (True, False, True), (True, True, True)])
def test_legacy_protocol_unchanged(config, film, repeat, enabled):
    old = replace(config.vision, film_window=replace(config.vision.film_window, enabled=False))
    updated = replace(config.vision, film_window=replace(config.vision.film_window, enabled=enabled))

    def run(params, positions):
        cycle = WorkCycle(LEGACY, lambda xyz, pose: pose, lambda xyz: (xyz, xyz), params,
                          film_mode=film, locate_positions=positions)
        if repeat:
            cycle.repeat_position = SimpleNamespace(start_view=lambda c, p, o, ident: Reply(1, scan_xyz=p),
                                                   stage="repeat_align")
        replies = [cycle.start()]
        for view in LEGACY:
            assert cycle.expect(20) == "coarse"
            replies.append(cycle.on_coarse(view, []))
            if repeat:
                assert cycle.expect(20) == "repeat_align"
                replies.append(cycle.next_repeat_view({"type": "repeat"}))
        return replies

    assert run(updated, make_cycle(config).locate_positions if enabled else ()) == run(old, ())


def test_consistency_ignores_extrapolated_height():
    """盘 0018：高度外推差 3 mm 不算料盘移动，平面移动超限仍拒绝。"""
    from types import SimpleNamespace

    import numpy as np

    from nest_clear.vision.film_window import FilmPose, consistent_frames

    corners = [(0, 0), (100, 0), (100, 200), (0, 200)]

    def frame(shift):
        return SimpleNamespace(film_pose=FilmPose(np.eye(3), np.asarray(shift, float)), inlier_markers=10)

    assert consistent_frames((frame((0, 0, 0)), frame((.5, 0, 3.4))), corners, 2.5)[0] == (0, 1)
    assert len(consistent_frames((frame((0, 0, 0)), frame((3, 0, 0))), corners, 2.5)[0]) == 1
