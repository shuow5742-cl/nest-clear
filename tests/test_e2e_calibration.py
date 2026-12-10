"""真实 TCP 握手下的双相机对刀迭代。"""

from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import pytest

from calibration_fixtures import seed_chain, with_chain, write_camera
from flow_fixtures import legacy_picking_config
from nest_clear.config import Scan, load_config
from nest_clear.main import Application
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.store import initialize_tools, load_tools, save_baseline, save_tools
from nest_clear.vision.detector import PixelTarget
from sim.fake_plc import FakePLC

ROOT = Path(__file__).resolve().parents[1]
P0 = (10.0, 20.0, 30.0)
VIEWS = (
    ViewCalib("front", (320, 242), ((74, 0, 0), (0, 0, 74))),
    ViewCalib("side", (320, 242), ((0, 74, 0), (0, 0, 74))),
)


@pytest.fixture
def rig(tmp_path: Path):
    """建立可用基准，并让模拟相机根据 PLC 实时坐标生成剪影。"""
    camera_path = write_camera(tmp_path / 'camera.yaml')
    offsets = ((1., 2., 3.), (0., 0., 0.))
    seed_chain(tmp_path, camera_path, offsets, z=load_config(ROOT / "config/nest_clear.yaml").pick_depth_z)
    for tool in (1, 2):
        baseline = ToolTipBaseline(f"tool{tool}", P0, VIEWS, offsets[tool - 1])
        save_baseline(with_chain(baseline, tool), tmp_path / f"tool{tool}_baseline.yaml", tool=tool, source="test")
    with FakePLC() as plc:
        config = legacy_picking_config(load_config(ROOT / "config/nest_clear.yaml"))
        for detection in config.tool_calibration.detection.values(): detection['method'] = 'silhouette'
        tc = replace(config.tool_calibration, enabled=True, directory=str(tmp_path), cameras={"front": {"backend": "mock"}, "side": {"backend": "mock"}}, station_z_max_mm=100.0)
        config = replace(config, travel=((-500., 500.),)*3, tools=((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)), plc=replace(config.plc, ip=plc.host, port=plc.port),
                         vision=replace(config.vision, calibration=str(tmp_path / "camera.yaml"), camera_backend="mock", allow_placeholder_calibration=True,
                                        responsibility_zone=False),
                         record_directory=str(tmp_path / "runs"), tool_calibration=tc)
        config = replace(config, scan=Scan(((1.0, 0.0), (0.0, 0.0), (1.0, 0.0)), 1.0, 1.0, 0.0))
        class Detector:
            def __init__(self):
                self.calls = 0
            def detect(self, image):
                self.calls += 1
                if self.calls == 1:
                    return [PixelTarget(640, 480, 0.9), PixelTarget(660, 480, 0.8)]
                return [PixelTarget(660, 480, 0.8)] if self.calls == 2 else []
        app = Application(config, ROOT / "config/nest_clear.yaml", detector=Detector())
        for view in VIEWS:
            camera = app.calib_camera.cameras[view.name]
            camera.position = lambda: app.io.read_real32_block(plc.contract["actual_x"].address, 3)
            camera.config.update(target_uv=[320, 240], p0=P0, jacobian=view.jacobian, tip_offset=[0, 0, 0], ref_tip_uv=[320, 400])
        stop = threading.Event()
        errors = []

        def loop():
            """高频运行主循环并保留异常。"""
            try:
                while not stop.is_set():
                    app.step()
                    time.sleep(0.002)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=loop)
        thread.start()
        yield plc, app, tmp_path
        stop.set()
        thread.join(3)
        app.close()
        assert not errors


def offset(app, xyz):
    """设置模拟针尖相对基准的偏差。"""
    for camera in app.calib_camera.cameras.values():
        camera.config["tip_offset"] = [-x for x in xyz]


def assert_latched_and_clear(plc, app, expected_code: int, *, verify_func: int | None = None, verify_tool_id: int | None = None) -> int | None:
    """断言故障已锁存，可选验证下一请求回 999，然后模拟 PLC 初始化清除锁存。"""
    bb = app.handle.batch.blackboard
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (not bb.read("fault_latched") or app.events.request_pending):
        time.sleep(0.002)
    assert bb.read("fault_latched") is True
    assert bb.read("fault_code") == expected_code
    latched_task = None
    if verify_func is not None:
        kwargs = {} if verify_tool_id is None else {"tool_id": verify_tool_id}
        latched_task = plc.request(verify_func, **kwargs)
        assert plc.wait_reply(latched_task, 5)["func_code"] == 999
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and app.events.request_pending:
            time.sleep(0.002)
        time.sleep(0.01)
    # 模拟 PLC 初始化清除故障锁存（同 test_tooloffset_alignment.py T179c 写法）
    bb.write("fault_latched", False, "test")
    bb.write("fault_code", None, "test")
    bb.write("fault_reason", None, "test")
    return latched_task


def test_direct_and_one_offset(rig):
    """零偏差直接完成；新会话偏移坐标等于 P0 加真实偏差。"""
    plc, app, _ = rig
    assert [r["func_code"] for r in plc.start_tool_calibration(1, P0)] == [111]
    # 完成后仍在对刀模式，模拟 PLC 重启进程由独立测试验证偏移。
    task = plc.request(1)
    assert plc.wait_reply(task)["func_code"] == 999


@pytest.mark.parametrize("tool", [1, 2])
def test_offset_and_wrong_tool(rig, tool):
    """两工具首次偏移、地址及工具号模式检查对称。"""
    plc, app, _ = rig
    offset(app, (0.5, 0.3, 0.2))
    plc.set_actual_xyz(P0)
    task = plc.request(100 if tool == 1 else 110, tool_id=2)
    first = plc.wait_reply(task, 5)
    assert first["func_code"] == (100 if tool == 1 else 110)
    xyz = first[f"calibration{tool}_xyz"]
    assert xyz == pytest.approx([10.5, 20.3, 30.2], abs=0.03)
    assert plc.contract[f"calibration{tool}_x"].address in [a for a, _ in plc.writes]
    plc.set_actual_xyz(xyz)
    mismatch = plc.wait_reply(plc.request(100 if tool == 1 else 110, tool_id=1), 5)
    assert (mismatch["func_code"], mismatch["pc_tool_id"]) == (999, 1)
    assert "40905 从 2 变为 1" in app.events.status.data["tooltip"]["message"]
    # T179 故障锁存：999 后后续任意请求均回 999，须 PLC 重新初始化
    task = plc.request(110 if tool == 1 else 100, tool_id=2)
    assert plc.wait_reply(task, 5)["func_code"] == 999
    task = plc.request(1)
    assert plc.wait_reply(task, 5)["func_code"] == 999
    task = plc.request(100 if tool == 1 else 110, tool_id=2)
    assert plc.wait_reply(task, 5)["func_code"] == 999


def test_multiple_offsets(rig):
    """到位坐标超差后继续以实测坐标闭环。"""
    plc, app, _ = rig
    object.__setattr__(app.config.tool_calibration, "tip_tolerance_mm", 0.03)
    offset(app, (0.5, 0.3, 0.2))
    plc.set_actual_xyz(P0)
    first = plc.wait_reply(plc.request(100, tool_id=2), 5)
    assert first["func_code"] == 100
    x, y, z = first["calibration1_xyz"]
    plc.set_actual_xyz((x + .2, y, z))
    second = plc.wait_reply(plc.request(100, tool_id=2), 5)
    assert second["func_code"] == 100
    plc.set_actual_xyz(second["calibration1_xyz"])
    assert plc.wait_reply(plc.request(100, tool_id=2), 5)["func_code"] == 111


def test_scale_error_converges_automatically(rig, monkeypatch):
    import nest_clear.flow.calibration as flow

    plc, app, path = rig
    cfg = app.config.tool_calibration
    views = tuple(replace(view, target_uv=(320, 352), jacobian=(view.jacobian[0], (0, 0, -74))) for view in VIEWS)
    save_baseline(with_chain(ToolTipBaseline('tool1', P0, views, app.config.tools[0]), 1),
                  path / 'tool1_baseline.yaml', tool=1, source='test')
    for view in views:
        z_scale = 1.05 if view.name == 'side' else 1.0
        app.calib_camera.cameras[view.name].config.update(
            target_uv=[320, 350], jacobian=(view.jacobian[0], (0, 0, -74 * z_scale)),
            ref_tip_uv=[320, 510], size=[600, 640],
        )
    offset(app, (0.6, -0.7, -3.0))
    checks = []
    check_quality = flow.check_quality

    def record_quality(result, max_residual_mm, max_condition):
        quality = check_quality(result, max_residual_mm, max_condition)
        checks.append((result, max_residual_mm, quality))
        return quality

    monkeypatch.setattr(flow, 'check_quality', record_quality)
    records = plc.start_tool_calibration(1, P0, timeout_s=5)
    codes = [r['func_code'] for r in records]
    assert len(codes) > 2 and codes == [100] * (len(codes) - 1) + [111]
    rows = [json.loads(line) for line in (app.events.run_directory / 'events.jsonl').read_text().splitlines()]
    assert not any(r['event'] == 'tooltip_state' and r.get('phase') == 'limit' for r in rows)
    moves = [r for r in rows if r['event'] == 'tooltip_offset']
    assert len(moves) == len(codes) - 1 and all(r['automatic'] for r in moves)
    first, first_limit, quality = checks[0]
    assert first.axis_disagreement['z'] == pytest.approx(.15, abs=.02)
    assert first_limit == cfg.max_residual_mm < quality.residuals_mm['side']
    assert not quality.ok
    assert any(row['event'] == 'tooltip_advisory' and '侧面相机投影残差' in row['quality_warning'] for row in rows)
    final, final_limit, quality = checks[-1]
    assert max(abs(final.delta_xyz)) <= cfg.tip_tolerance_mm
    assert final_limit == cfg.max_residual_mm and quality.ok
    assert final.axis_disagreement['z'] <= cfg.z_disagreement_mm


@pytest.mark.parametrize("case", ["initial", "moves", "detect", "placeholder", "disabled"])
def test_failures_recover_to_idle(rig, case):
    """每种业务失败返回 131，随后可正常开始挑毛。"""
    plc, app, path = rig
    offset(app, (1.2, 0, 0))
    if case == "initial":
        object.__setattr__(app.config.tool_calibration, "station_z_max_mm", 0.0)
    elif case == "moves":
        object.__setattr__(app.config.tool_calibration, "max_moves", 1)
    elif case == "detect":
        app.calib_camera.cameras["front"].config["undetectable"] = True
    elif case == "placeholder":
        (path / "tool1_baseline.yaml").write_text('status: "占位，未标定"\n', encoding="utf-8")
    elif case == "disabled":
        object.__setattr__(app.config.tool_calibration, "enabled", False)
    records = plc.start_tool_calibration(1, P0, timeout_s=5)
    expected_fail = 999 if case == "placeholder" else 131
    assert records[-1]["func_code"] == expected_fail
    assert records[-1]["pc_tool_id"] == 2
    assert_latched_and_clear(plc, app, expected_fail, verify_func=1)
    task = plc.request(1)
    assert plc.wait_reply(task, 5)["func_code"] == (999 if case == "placeholder" else 1)
    events = [json.loads(line) for line in next((path / "runs").glob("*/*/events.jsonl")).read_text().splitlines()]
    assert any(event["event"] == "tooltip_failed" for event in events)


@pytest.mark.parametrize("tool", [1, 2])
def test_finish_saves_compensation(rig, tool, monkeypatch):
    plc, app, path = rig
    offset(app, (0.5, 0.3, 0.2))
    before = load_tools(path / "tools.yaml")
    plc.writes.clear()
    records = plc.start_tool_calibration(tool, P0, timeout_s=5, finish=True)
    func, aligned, target = (100, 111, 40948) if tool == 1 else (110, 121, 40954)
    assert [r["request_func"] for r in records] == [func, func, 130]
    assert [r["func_code"] for r in records] == [func, aligned, 130]
    writes = [(addr, words) for addr, words in plc.writes if addr != 40932]
    assert [addr for addr, _ in writes] == [target, 40935, 40934, 40933, 40935, 40934, 40933, 40935, 40934, 40933]
    assert [words for addr, words in writes if addr == 40933] == [[r["task_id"]] for r in records]
    assert all(r["pc_tool_id"] == 2 for r in records)
    final = records[0][f"calibration{tool}_xyz"]
    assert app.config.tool_calibration.tip_tolerance_mm == 0.02
    assert all(abs(x - p - delta) <= 0.04 for x, p, delta in zip(final, P0, (0.5, 0.3, 0.2)))
    events = [json.loads(line) for line in next((path / 'runs').glob('*/*/events.jsonl')).read_text().splitlines()]
    assert not any(row["event"] == "tooltip_state" and row["phase"] in ("probe", "confirm_move", "in_range")
                   for row in events)
    assert not any(row["event"] == "tooloffset_command" and row["command"].startswith("tooltip_confirm")
                   for row in events)
    base = (1, 2, 3) if tool == 1 else (0, 0, 0)
    expected = [b + x - p for b, x, p in zip(base, final, P0)]
    assert load_tools(path / "tools.yaml")["tools"][f"tool{tool}"]["offset_xyz"] == pytest.approx(expected)
    assert app.config.tools[tool - 1] == pytest.approx(expected)
    backups = list(path.glob("tools.yaml.bak.*"))
    assert any(load_tools(p) == before for p in backups)
    history = [json.loads(line) for line in (path / "tools_history.jsonl").read_text().splitlines()]
    assert {"Task_ID", "tool", "P0", "P_final", "delta", "old_compensation", "new_compensation"} <= history[-1].keys()
    from types import SimpleNamespace
    from nest_clear.vision.fine import FineResult
    from nest_clear.workers.vision import VisionWorker
    def work_vision(worker, payload):
        """以确定目标验证新工具补偿传入两工具输出。"""
        if payload["work_action"] == "fine":
            return {"fine_result": FineResult("ok", target_xyz=(1., 0., 0.))}
        cycle = payload["cycle"]
        observations = []
        if cycle.view_index == 0 and not cycle.attempted:
            observations = [SimpleNamespace(target=SimpleNamespace(xyz=(1., 0., 0.)), status="eligible", reason=None, area=1.)]
        return {"observations": observations}
    monkeypatch.setattr("nest_clear.flow.picking.render", lambda image, *args, **kwargs: image)
    monkeypatch.setattr(VisionWorker, "execute", work_vision)
    records = plc.drive_tray(timeout_s=5)
    assert records[-1]["func_code"] == 9
    pick = next(r for r in records if r["func_code"] == 3)
    expected1 = expected if tool == 1 else (1, 2, 3)
    expected2 = expected if tool == 2 else (0, 0, 0)
    depth = app.config.pick_depth_z
    assert pick["pick1_xyz"] == pytest.approx([1 + expected1[0], expected1[1], depth + expected1[2]])
    assert pick["pick2_xyz"] == pytest.approx([1 + expected2[0], expected2[1], depth + expected2[2]])
    assert {plc.contract["pick1_x"].address, plc.contract["pick2_x"].address} <= {address for address, _ in plc.writes}


def test_finish_uses_confirmed_position_and_rejects_unfinished_session(rig):
    plc, app, path = rig
    offset(app, (0.5, 0.3, 0.2))
    records = plc.start_tool_calibration(1, P0, timeout_s=5, finish=True, final_error=(0.2, 0, 0))
    assert records[-1]["func_code"] == 130
    assert load_tools(path / "tools.yaml")["tools"]["tool1"]["offset_xyz"] == pytest.approx([1.5, 2.3, 3.2], abs=.03)
    plc.set_actual_xyz(P0)
    assert plc.wait_reply(plc.request(100, tool_id=2), 5)["func_code"] == 100
    assert plc.wait_reply(plc.request(130, tool_id=2), 5)["func_code"] == 131


def test_finish_without_offset_and_realtime_check(rig):
    plc, app, _ = rig
    actual = (P0[0] + .51, *P0[1:])
    offset(app, (.51, 0, 0))
    records = plc.start_tool_calibration(1, actual, timeout_s=5, finish=True, final_error=(0.02, 0, 0))
    assert [r['func_code'] for r in records] == [111, 130]
    assert records[-1]["func_code"] == 130
    plc.set_actual_xyz(actual)
    assert plc.wait_reply(plc.request(100, tool_id=2), 5)["func_code"] == 111
    plc.set_calibration_final(1, P0)
    plc.set_actual_xyz((11, 20, 30))
    assert plc.wait_reply(plc.request(130, tool_id=2), 5)["func_code"] == 130
    assert app.config.tools[0] == pytest.approx([1.51, 2, 3])


def test_t118_task_98_field_arrival_replay(rig):
    plc, app, path = rig
    # 20261130_change1 / 194547_9038, tooltip_arrival (task 98, 100, 40905=2).
    p0 = (-11.307598749796549, 223.73861694335938, -34.425254821777344)
    actual = (-10.795762538909912, 222.96011352539062, -33.89090347290039)
    views = tuple(replace(view, jacobian=(tuple(view.jacobian[0]), (0, 0, -74))) for view in VIEWS)
    save_baseline(with_chain(ToolTipBaseline('tool1', p0, views, app.config.tools[0]), 1),
                  path / 'tool1_baseline.yaml', tool=1, source='test')
    for view in views:
        app.calib_camera.cameras[view.name].config.update(p0=p0, jacobian=view.jacobian)
    plc.set_actual_xyz(actual)
    plc.task_id = 97
    first = plc.wait_reply(plc.request(100, tool_id=2), 5)
    assert first['func_code'] == 100
    assert first['calibration1_xyz'][2] == pytest.approx(actual[2])
    rows = [json.loads(line) for line in next((path / 'runs').glob('*/*/events.jsonl')).read_text().splitlines()]
    arrival = next(row for row in rows if row['event'] == 'tooltip_arrival' and row['task_id'] == 98)
    assert arrival['actual'] == pytest.approx(actual)
    assert arrival['target'] is None and arrival['stable'] and not arrival['timed_out']
    assert any(row['event'] == 'tooltip_offset' and row['task_id'] == 98 and row['automatic'] for row in rows)
    assert not any(row['event'] == 'tooltip_state' and row['phase'] in ('limit', 'confirm_move') for row in rows)
    assert not any(row['event'] == 'tooltip_failed' for row in rows)


def test_finish_save_failure(rig, monkeypatch):
    plc, app, path = rig
    old = app.config.tools
    before = (path / "tools.yaml").read_bytes()
    def broken(*args, **kwargs):
        raise OSError("injected save failure")
    monkeypatch.setattr("nest_clear.flow.calibration.save_tools", broken)
    records = plc.start_tool_calibration(1, P0, timeout_s=5, finish=True)
    assert records[-1]["func_code"] == 999
    assert app.config.tools == old and (path / "tools.yaml").read_bytes() == before


def test_calibration_record_and_report(rig):
    """成功和识别失败的会话可由图片、摘要及日报完整追溯。"""
    from datetime import date
    from nest_clear.record.report import report

    plc, app, path = rig
    offset(app, (0.5, 0.3, 0.2))
    success = plc.start_tool_calibration(1, P0, timeout_s=5, finish=True)
    assert success[-1]["func_code"] == 130
    plc.set_actual_xyz(P0)
    app.calib_camera.cameras["front"].config["undetectable"] = True
    failure = plc.start_tool_calibration(1, P0, timeout_s=5)
    assert failure[-1]["func_code"] == 131
    latched_task = assert_latched_and_clear(plc, app, 131, verify_func=130, verify_tool_id=2)
    mode_task = plc.request(130, tool_id=2)
    assert plc.wait_reply(mode_task, 5)["func_code"] == 999
    app.archive.close()
    directory = app.events.run_directory
    rows = [json.loads(line) for line in (directory / "tooltip_summary.jsonl").read_text().splitlines()]
    good, bad = rows
    updates = [json.loads(line) for line in (directory / "meta_updates.jsonl").read_text().splitlines()]
    assert updates[-1]["task_id"] in good["task_ids"]
    assert updates[-1]["old"] == pytest.approx(good["old_compensation"])
    assert updates[-1]["new"] == pytest.approx(good["new_compensation"])
    assert {"start_time", "end_time", "tool", "iterations", "result", "reason", "delta", "old_compensation", "new_compensation", "task_ids", "images"} <= good.keys()
    assert good["result"] == "成功"
    assert good["moves"] == 1 and good["iterations"] == 0
    assert good["delta"] == pytest.approx([0.5, 0.3, 0.2], abs=0.03)
    assert good["old_compensation"] == pytest.approx([1, 2, 3])
    assert good["new_compensation"] == pytest.approx([1.5, 2.3, 3.2], abs=0.03)
    assert len(good["task_ids"]) == 3 and len(good["images"]) == 2
    assert bad["result"] == "失败" and "无法识别针尖" in bad["reason"]
    for capture in good["images"]:
        for image_path in (*capture["raw"].values(), *capture["overlay"].values()):
            assert image_path and (path / "runs" / image_path).is_file()
            assert "calib_front_" in image_path or "calib_side_" in image_path
    assert all((path / "runs" / image_path).is_file() for image_path in bad["images"][0]["raw"].values())
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    captures = [row for row in events if row["event"] == "capture"]
    assert {row["kind"] for row in captures} == {"calib_front", "calib_side"}
    assert len({row["capture_id"] for row in captures}) == len(captures)
    for capture in captures:
        assert capture["pc_time_after"] >= capture["pc_time_before"]
        assert capture["actual_xyz"] is not None and capture["target_xyz"] is not None
        assert any(row["event"] == "image_written" and row["capture_id"] == capture["capture_id"] and row["path"] == capture["raw_path"] for row in events)
    assert any(row["event"] == "tooltip_detect" and row["images"]["overlay"]["front"] for row in events)
    assert any(row["event"] == "tooltip_failed" and row["images"][0]["raw"]["front"] for row in events)
    text = report(path / "runs", date.fromisoformat(directory.parent.name))
    assert "工具标定：" in text and "移动 1 次，精对齐 0 次，成功" in text
    assert "需要人看的：" in text and "对刀 131" in text and "无法识别针尖" in text
    assert "模式 空闲 → 对刀中(工具1)" in text
    attention = text.split("需要人看的：", 1)[1]
    assert "原因：未知" not in text
    assert f"Task_ID={latched_task}" in attention
    assert "上次流程出错（应答 131，正面相机无法识别针尖）" in attention
    assert attention.count(f"Task_ID={mode_task}") == 1
    assert "模式不允许：空闲 时收到 130（对刀完成），须先开始对应工具的对刀会话" in attention
    assert "no dark component" not in text
    assert "front" not in text
    assert text.count("    错误码：TOOLTIP-FAILED；发生了什么：正面相机无法识别针尖") == 2
    assert text.count("    排查建议：检查背光与曝光，以及针尖是否在画面内。") == 2
    assert "位置：对刀" not in text
    failed_event = next(row for row in events if row["event"] == "tooltip_failed")
    assert "位置：对刀" in failed_event["reason"]
    print("\n" + text)


def test_calibration_record_images_disabled(rig):
    """关闭图片归档仍可完成对刀并写摘要。"""
    plc, app, path = rig
    app.archive.enabled = False
    records = plc.start_tool_calibration(1, P0, timeout_s=5, finish=True)
    assert records[-1]["func_code"] == 130
    row = json.loads(next((path / "runs").glob("*/*/tooltip_summary.jsonl")).read_text())
    assert row["result"] == "成功"
    assert all(value is None for value in row["images"][0]["raw"].values())
    assert all(value is None for value in row["images"][0]["overlay"].values())


def test_calibration_capture_failure_returns_131(rig, monkeypatch):
    plc, app, path = rig
    def broken():
        raise RuntimeError('Failed to capture image')
    monkeypatch.setattr(app.calib_camera.cameras['front'], 'capture', broken)
    plc.set_actual_xyz(P0)
    task = plc.request(100, tool_id=2)
    assert plc.wait_reply(task, 5)['func_code'] == 131
    rows = [json.loads(line) for line in next((path / 'runs').glob('*/*/events.jsonl')).read_text().splitlines()]
    assert any(r['event'] == 'tooltip_failed' and r['task_id'] == task and '取图超时' in r['reason'] for r in rows)


@pytest.mark.parametrize('kind', ['residual', 'condition', 'z'])
@pytest.mark.parametrize('hard', [True, False])
def test_calibration_quality_limits_are_advisory(rig, monkeypatch, kind, hard):
    from types import SimpleNamespace
    import nest_clear.flow.calibration as module
    plc, app, path = rig
    object.__setattr__(app.config.tool_calibration, 'quality_hard_fail', hard)
    cfg = app.config.tool_calibration
    object.__setattr__(cfg, 'max_residual_mm', .03)
    object.__setattr__(cfg, 'max_condition', 100.)
    object.__setattr__(cfg, 'z_disagreement_mm', .03)
    residual = cfg.max_residual_mm * 2 if kind == 'residual' else 0.
    condition = cfg.max_condition * 2 if kind == 'condition' else 1.
    disagreement = cfg.z_disagreement_mm * 2 if kind == 'z' else 0.
    solve = module.solve_correction
    def altered(*args, **kwargs):
        return replace(solve(*args, **kwargs), condition_number=condition, axis_disagreement={'z': disagreement})
    monkeypatch.setattr(module, 'solve_correction', altered)
    monkeypatch.setattr(module, 'check_quality', lambda *args: SimpleNamespace(ok=kind == 'z', residuals_mm={'front': residual}, condition_number=condition))
    plc.set_actual_xyz(P0)
    task = plc.request(100, tool_id=2)
    reply = plc.wait_reply(task, 5)
    assert reply['func_code'] == 111
    rows = [json.loads(line) for line in next((path / 'runs').glob('*/*/events.jsonl')).read_text().splitlines()]
    assert any(r['event'] == 'tooltip_quality_warning' and r['task_id'] == task for r in rows)
    assert not any(r['event'] == 'tooltip_state' and r.get('phase') == 'limit' for r in rows)
    expected = {'residual': '投影残差', 'condition': '条件数', 'z': 'Z 分歧'}[kind]
    assert any(r['event'] == 'tooltip_advisory' and expected in r['quality_warning'] for r in rows)


def test_unstable_plc_position_resamples_before_alignment(rig, monkeypatch):
    plc, app, _ = rig
    execute = app.plc.execute
    started = None
    reads = 0

    def jitter_then_settle(payload):
        nonlocal started, reads
        if payload['operation'] == 'actual':
            now = time.monotonic()
            if started is None:
                started = now
            if now - started <= app.config.arrival_settle['settle_timeout_s'] + .1:
                reads += 1
                return (P0[0] + (-1) ** reads * .2, *P0[1:])
        return execute(payload)

    monkeypatch.setattr(app.plc, 'execute', jitter_then_settle)
    plc.set_actual_xyz(P0)
    task = plc.request(100, tool_id=2)
    assert plc.wait_reply(task, 5)['func_code'] == 111
    record_path = app.events.run_directory / 'tooltip' / str(task) / 'session_record.json'
    record = json.loads(record_path.read_text())
    assert record['arrivals'][0]['timed_out']
    assert record['arrivals'][-1]['stable']
    assert record['aligned_position'] == pytest.approx(P0)
    assert any('继续采样' in reason for note in record['quality_notes'] for reason in note['reasons'])
