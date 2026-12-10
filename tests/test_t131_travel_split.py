"""T131 拆分全局行程：全局 travel 为料盘上运动模组新行程，各标定流程固定沿用原有行程不变。"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from nest_clear.config import DEFAULT_CAMERA_CALIBRATION_TRAVEL, load_config
from nest_clear.flow.camera_calibration import CheckTarget, Prepare
from nest_clear.flow.picking import WorkRequest, calculate_pick_coords
from nest_clear.guard import GuardError
from nest_clear.plan.scan_path import build_scan_path, guard_position
from nest_clear.vision.geometry import Calibration
from test_camera_calibration_flow import FakeSession, rig as camcal_rig  # noqa: F401
from test_tooloffset_flow import pick_accuracy_rig as pickacc_rig  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
NEW_GLOBAL_TRAVEL = ((45.0, 170.0), (-42.0, 221.0), (-13.0, 0.0))
OLD_CAMCAL_TRAVEL = ((80.0, 180.0), (-10.0, 150.0), (-15.0, 0.0))
DEPTH_TRAVEL = ((32.0, 158.6), (-15.0, 201.0), (-12.0, 0.0))


def test_load_config_travel_split_values_and_validation(tmp_path: Path) -> None:
    """a) load_config 后全局 travel=新值，各标定独立行程=旧值，depth_calibration.travel 不变。"""
    cfg = load_config(ROOT / "config/nest_clear.yaml", require_tools=False)
    assert cfg.travel == NEW_GLOBAL_TRAVEL
    assert cfg.camera_calibration["travel"] == OLD_CAMCAL_TRAVEL
    assert cfg.camera_calibration["travel"] == DEFAULT_CAMERA_CALIBRATION_TRAVEL
    assert cfg.depth_calibration["travel"] == DEPTH_TRAVEL
    assert cfg.pick_depth_z == -7.8
    assert cfg.travel[2][0] <= cfg.pick_depth_z <= cfg.travel[2][1]
    assert cfg.travel[2][0] <= cfg.scan.z <= cfg.travel[2][1]

    # 省略 camera_calibration.travel 时默认回退旧全局行程（80..180, -10..150, -15..0）
    raw = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text(encoding="utf-8"))
    raw["camera_calibration"].pop("travel", None)
    (tmp_path / "film_frame_layout.yaml").write_bytes((ROOT / "config/film_frame_layout.yaml").read_bytes())
    omitted_path = tmp_path / "omitted.yaml"
    omitted_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    omitted_cfg = load_config(omitted_path, require_tools=False)
    assert omitted_cfg.camera_calibration["travel"] == OLD_CAMCAL_TRAVEL

    # camera_calibration.start_xyz 按 camera_calibration.travel 校验：
    # X=178 在旧行程内（新全局外）应通过；X=79 在新全局内（旧行程外）应报错
    ok_raw = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text(encoding="utf-8"))
    ok_raw["camera_calibration"]["start_xyz"] = [178.0, 70.0, -3.0]
    ok_path = tmp_path / "camcal_start_178.yaml"
    ok_path.write_text(yaml.safe_dump(ok_raw), encoding="utf-8")
    assert load_config(ok_path, require_tools=False).camera_calibration["start_xyz"] == [178.0, 70.0, -3.0]

    bad_start_raw = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text(encoding="utf-8"))
    bad_start_raw["camera_calibration"]["start_xyz"] = [79.0, 70.0, -3.0]
    bad_start_path = tmp_path / "camcal_start_79.yaml"
    bad_start_path.write_text(yaml.safe_dump(bad_start_raw), encoding="utf-8")
    with pytest.raises(GuardError, match="camera_calibration.start_xyz"):
        load_config(bad_start_path, require_tools=False)

    # camera_calibration.travel 非法值（min >= max / 非有限数）必须被拒绝
    for bad_x in ([180.0, 80.0], [80.0, 80.0], [float("nan"), 180.0], [80.0, float("inf")]):
        bad_raw = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text(encoding="utf-8"))
        bad_raw["camera_calibration"]["travel"] = {"x": bad_x, "y": [-10.0, 150.0], "z": [-15.0, 0.0]}
        bad_path = tmp_path / "bad_camcal_travel.yaml"
        bad_path.write_text(yaml.safe_dump(bad_raw), encoding="utf-8")
        with pytest.raises(GuardError, match="camera_calibration.travel"):
            load_config(bad_path, require_tools=False)


def test_camcal_flow_allows_x178_outside_new_global_travel(camcal_rig) -> None:
    """b1) 相机标定流程使用 camera_calibration.travel（旧值），对 X=178 不报越界。"""
    cfg = load_config(ROOT / "config/nest_clear.yaml", require_tools=False)
    # 恢复生产配置中的新全局行程 + 旧相机标定行程
    object.__setattr__(camcal_rig.cfg, "travel", cfg.travel)
    camcal_rig.cfg.camera_calibration["travel"] = cfg.camera_calibration["travel"]
    camcal_rig.cfg.camera_calibration["start_xyz"] = [175.0, 70.0, -3.0]

    # 1) 起点 X=175（新全局外、旧行程内）触发 goto_start 不越界
    camcal_rig.plc.actual = (100.0, 70.0, -3.0)
    assert camcal_rig.request(1, 80) == (80, {"scan_xyz": (175.0, 70.0, -3.0)})

    # 2) 到位后下一步目标 X=178（旧行程内、新全局外）经 CheckTarget 不报越界
    camcal_rig.plc.actual = (175.0, 70.0, -3.0)
    FakeSession.target = (178.0, 70.0, -3.0)
    assert camcal_rig.request(2, 80) == (80, {"scan_xyz": (178.0, 70.0, -3.0)})

    # 3) 若超过旧行程上限 X=181，则必须拦截
    camcal_rig.plc.actual = (178.0, 70.0, -3.0)
    FakeSession.target = (181.0, 70.0, -3.0)
    # 先完成本次或直接验证 CheckTarget 对 X=181 抛 POSITION-TRAVEL
    from autoweaver.motion_policy.blackboard import Blackboard

    bb = Blackboard()
    bb.write("reply_func", 80, "test")
    bb.write("reply_coordinates", {"scan_xyz": (181.0, 70.0, -3.0)}, "test")
    bb.write("camcal_session", None, "test")
    bb.write("mode", None, "test")
    checker = CheckTarget(SimpleNamespace(config=camcal_rig.cfg, events=camcal_rig.events))
    checker._blackboard = bb
    with pytest.raises(GuardError, match="POSITION-TRAVEL"):
        checker.perform()


def test_production_and_picking_enforce_new_global_travel(tmp_path: Path) -> None:
    """b2) 主流程/挑取对 X=172 的工具坐标判越界/不可达，对 X=169 可达；新全局 Y/Z 边界生效。"""
    cfg = load_config(ROOT / "config/nest_clear.yaml", require_tools=False)
    offsets = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    # 工具坐标 X=172 越界（超过新全局 X 上限 170）
    with pytest.raises(GuardError, match="POSITION-TRAVEL"):
        calculate_pick_coords((172.0, 50.0, 0.0), offsets, cfg.pick_depth_z, cfg.travel, task_id=1)

    # 工具坐标 X=169 可达（在新全局 X [45, 170] 内）
    p1, p2 = calculate_pick_coords((169.0, 50.0, 0.0), offsets, cfg.pick_depth_z, cfg.travel, task_id=2)
    assert p1 == (169.0, 50.0, cfg.pick_depth_z)
    assert p2 == (169.0, 50.0, cfg.pick_depth_z)

    # 新全局扩展的 X=76、Y=-35、Y=215 在生产行程内；Z=-13.5 越界（新 Z 下限 -13）
    guard_position((76.0, -35.0, -13.0), cfg.travel, "新全局边界")
    guard_position((169.0, 215.0, 0.0), cfg.travel, "新全局边界")
    with pytest.raises(GuardError, match="POSITION-TRAVEL"):
        guard_position((100.0, 50.0, -13.5), cfg.travel, "Z 越界")

    # 主流程 WorkCycle.reachable 预判：X=172 不可达，X=169 可达
    cal = Calibration(
        np.array([[2000.0, 0.0, 2000.0], [0.0, 2000.0, 1500.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        np.diag([1.0, -1.0, -1.0]),
        np.zeros(3),
        -105.0,
    )
    test_cfg = replace(
        cfg,
        tools=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        tool_calibration=replace(cfg.tool_calibration, directory=str(tmp_path)),
    )
    from calibration_fixtures import seed_chain, write_camera
    camera = write_camera(tmp_path / 'camera.yaml', cal)
    test_cfg = replace(test_cfg, vision=replace(test_cfg.vision, calibration=str(camera)))
    seed_chain(tmp_path, camera, test_cfg.tools)
    from autoweaver.motion_policy.blackboard import Blackboard

    bb = Blackboard()
    bb.write("work_cycle", None, "test")
    bb.write("task_id", 1, "test")
    bb.write("request_func", 1, "test")
    bb.write("mode", None, "test")
    bb.write("plc_test_mode", 0, "test")
    events = SimpleNamespace(emit=lambda *a, **k: None, xid=0, calibration_placeholder=False)
    ctx = SimpleNamespace(
        config=test_cfg,
        calibration=cal,
        events=events,
        path=build_scan_path(test_cfg.scan, test_cfg.travel),
    )
    node = WorkRequest(ctx)
    node._blackboard = bb
    node.perform()
    cycle = bb.read("work_cycle")
    cycle._coarse_pose = (160.0, 50.0, -3.0)
    assert cycle._reachable((169.0, 50.0, 0.0)) is True
    assert cycle._reachable((172.0, 50.0, 0.0)) is False


def test_pick_accuracy_uses_new_global_travel(pickacc_rig) -> None:
    """c) pick_accuracy 使用新全局行程（不再与旧 80..180/-10..150/-15..0 取交集）。"""
    cfg = load_config(ROOT / "config/nest_clear.yaml", require_tools=False)
    object.__setattr__(pickacc_rig.cfg, "travel", cfg.travel)
    # 起始点设在新全局内、旧安全行程外（X=76.5 < 80, Y=200 > 150）
    pickacc_rig.cfg.camera_calibration["start_xyz"] = [76.5, 200.0, -3.0]

    pickacc_rig.plc.request = (1, 150, 1)
    pickacc_rig.until(lambda: 1 in pickacc_rig.plc.replies)
    session = pickacc_rig.batch.blackboard.read("pickaccuracy_session")
    assert session["travel"] == NEW_GLOBAL_TRAVEL

    assert pickacc_rig.plc.replies[1][0] == 150
    assert pickacc_rig.plc.replies[1][1]["scan_xyz"] == (76.5, 200.0, -3.0)

    # 验证 engine 也使用新全局行程：X=169 可达、X=172 不可达、Y=-35/Y=215 可达、Z=-13.5 越界
    engine = session["engine"]
    assert engine.travel == NEW_GLOBAL_TRAVEL
    assert engine._within((76.0, -35.0, -13.0)) is True
    assert engine._within((169.0, 215.0, 0.0)) is True
    assert engine._within((172.0, 50.0, -3.0)) is False
    assert engine._within((100.0, 50.0, -13.5)) is False
