"""工具偏移新协议骨架与挑取精度测试共享夹具。"""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import json
import math
import time

import cv2
import numpy as np
import pytest
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock

from nest_clear.comm.function_codes import uses_pickacc_tool_id
from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.record.events import EventRecorder
from nest_clear.tooloffset.commands import send
from nest_clear.tooloffset.session import nominal_targets
from nest_clear.tooltip.store import initialize_tools
from nest_clear.vision.geometry import Calibration
from nest_clear.workers.tooloffset import ToolOffsetWorker


class PLC(AsyncRequestWorker):
    name = 'plc'

    def __init__(self):
        super().__init__()
        self.request = (0, 0, None)
        self.actual = (130., 70., -5.)
        self.final_coords = {1: (130., 70., -5.), 2: (130., 70., -5.)}
        self.replies = {}
        self.jitter = 0.
        self.jitter_axes = (0, 1, 2)
        self.reads = 0

    def execute(self, payload):
        op = payload['operation']
        if op == 'request':
            task, code, tool_id, *pickacc = self.request
            pickacc_tool_id = tool_id if uses_pickacc_tool_id(code) else None
            return task, code, tool_id, pickacc[0] if pickacc else pickacc_tool_id
        if op == 'actual':
            self.reads += 1
            delta = self.jitter * (1 if self.reads % 2 else -1)
            return tuple(x + delta if axis in self.jitter_axes else x for axis, x in enumerate(self.actual))
        if op == 'calibration_final':
            return self.final_coords[payload['tool']]
        if op == 'reply':
            self.replies[payload['task_id']] = (payload['func'], payload['coordinates'])
            self.diagnostic = payload['diagnostic']


class Camera(AsyncRequestWorker):
    """兼容 pick_accuracy 测试使用的合成菲林图相机。"""
    name = 'camera'

    def __init__(self, plc):
        super().__init__()
        self.plc = plc
        self.scale = 1.005
        self.blank = False
        self.sheet = 'v2'
        self.angle = .02

    def execute(self, payload):
        image = np.full((3000, 4000), 255, np.uint8)
        if self.blank:
            return image, {}
        angle = self.angle
        mat = self.scale * np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        origin = np.array([130., 70.])
        pose = self.plc.actual

        def pixel(p):
            world = origin + mat @ np.asarray(p)
            return np.array([2000 + 20 * (world[0] - pose[0]), 1500 - 20 * (world[1] - pose[1])])

        if self.sheet == 'v3':
            from nest_clear.pickaccuracy.layout import v3_nominal_targets
            layout = v3_nominal_targets('x')
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        elif self.sheet in ('v4', 'v6'):
            from nest_clear.pickaccuracy.layout import v4_nominal_targets, v6_nominal_targets
            targets = v4_nominal_targets() if self.sheet == 'v4' else v6_nominal_targets()
            center = np.mean(list(targets.values()), axis=0)
            origin = center
            layout = {i: pt - center for i, pt in targets.items()}
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        else:
            layout = nominal_targets()
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for i, pt in layout.items():
            c = pixel(pt)
            if not (-200 < c[0] < 4200 and -200 < c[1] < 3200):
                continue
            ic = tuple(np.round(c).astype(int))
            cv2.circle(image, ic, 37, 0, 6, cv2.LINE_AA)
            for axis in ([5, 0], [0, 5]):
                p1, p2 = pixel(pt - np.asarray(axis)), pixel(pt + np.asarray(axis))
                cv2.line(image, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)), 0, 2, cv2.LINE_AA)
            marker = cv2.aruco.generateImageMarker(d, i, 100)
            dest = np.float32([pixel(pt + [5, 9]), pixel(pt + [9, 9]), pixel(pt + [9, 5]), pixel(pt + [5, 5])])
            transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [99, 0], [99, 99], [0, 99]]), dest)
            warped = cv2.warpPerspective(marker, transform, (4000, 3000), borderValue=255)
            image = np.minimum(image, warped)
        return image, {}


@contextmanager
def make_rig(tmp_path, camera_state, *, pick_prerequisites=False):
    cfg = load_config('config/nest_clear.yaml')
    directory = tmp_path / 'calibration'
    directory.mkdir()
    initialize_tools(directory / 'tools.yaml')
    camera_path = directory / 'camera.yaml'
    v3 = camera_state == 'v3'
    v4 = camera_state == 'v4'
    v6 = camera_state == 'v6'
    tray_sheet = v4 or v6
    cfg = replace(
        cfg,
        tools=((29.349, 24.027, 0.), (29.996, -25.712, 0.)) if tray_sheet else ((0., 0., 0.), (0., 0., 0.)),
        tool_calibration=replace(cfg.tool_calibration, directory=str(directory)),
        vision=replace(cfg.vision, calibration=str(camera_path)),
        travel=((0, 260), (-60, 200), (-15, 0)) if v3 else cfg.travel if tray_sheet else ((80, 180), (-10, 150), (-15, 0)),
        camera_calibration={**cfg.camera_calibration, 'start_xyz': [106.715, 91.83, -5.] if v4 else
                            cfg.camera_calibration['start_xyz'] if v6 else [130., 70., -5.], 'board_thickness_mm': 0.},
        tool_offset={**cfg.tool_offset, 'settle_window_s': .001},
        pick_accuracy={**cfg.pick_accuracy, 'sheet': 'v3' if v3 else 'v4' if v4 else cfg.pick_accuracy['sheet']},
    )
    cal = Calibration(np.array([[2000., 0, 2000], [0, 2000., 1500], [0, 0, 1]]), np.zeros(5), np.diag([1., -1., -1.]), np.zeros(3), -105., placeholder=camera_state == 'placeholder')
    from calibration_fixtures import seed_chain, write_camera
    if camera_state != 'missing':
        write_camera(camera_path, cal)
        if pick_prerequisites:
            seed_chain(directory, camera_path, cfg.tools, pick=False)
    events = EventRecorder(tmp_path, run=True)
    board = WorldBoard()
    plc = PLC()
    clock = BTClock(board)
    camera = Camera(plc)
    if v3:
        camera.sheet = 'v3'
        camera.angle += math.pi / 2
    elif tray_sheet:
        camera.sheet = camera_state
    for w in (plc, camera, ToolOffsetWorker()):
        clock.attach_worker(w)
    batch = build_batch(board, cfg, [], RequestTracker(0), events, calibration=cal, calibration_path=camera_path)
    handle = clock.submit(batch)

    def until(predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            clock.tick_once()
            assert handle.result is None
            if predicate():
                return
            time.sleep(.001)
        raise AssertionError('等待超时')

    def submit_request(task, code, tool_id=1, *, pickacc_tool_id=None):
        plc.request = (task, code, tool_id) if pickacc_tool_id is None else (task, code, tool_id, pickacc_tool_id)
        until(lambda: task in plc.replies)
        return plc.replies[task]

    try:
        yield SimpleNamespace(plc=plc, camera=camera, clock=clock, batch=batch, events=events,
                              until=until, request=submit_request, root=tmp_path, cfg=cfg)
    finally:
        clock.shutdown()


@pytest.fixture
def rig(tmp_path, request):
    with make_rig(tmp_path, getattr(request, 'param', 'ready')) as tools:
        yield tools


@pytest.fixture
def pick_accuracy_rig(tmp_path, request):
    with make_rig(tmp_path, getattr(request, 'param', 'ready'), pick_prerequisites=True) as tools:
        yield tools


def test_removed_95_and_out_of_session_requests(rig):
    assert rig.request(1, 95, 1) == (999, {'pc_tool_id': 1})
    assert rig.request(2, 100, 1) == (999, {'pc_tool_id': 1})
    assert rig.request(3, 110, 1) == (999, {'pc_tool_id': 1})
    assert rig.request(4, 130, 1) == (999, {'pc_tool_id': 1})
    rig.batch.blackboard.write('mode', Mode.PICKING, 'test')
    assert rig.request(5, 90, 1) == (999, {'pc_tool_id': 1})
    assert rig.request(6, 100, 1) == (999, {'pc_tool_id': 1})
    assert rig.request(7, 110, 1) == (999, {'pc_tool_id': 1})
    assert rig.request(8, 100, 2) == (999, {'pc_tool_id': 2})


@pytest.mark.parametrize(('rig', 'reason_code'), [
    ('missing', 'CALIBRATION-MISSING'),
    ('placeholder', 'CALIBRATION-PLACEHOLDER'),
], indirect=['rig'])
def test_unusable_camera_calibration_rejects_90_with_99(rig, reason_code):
    assert rig.request(1, 90, 1) == (99, {'pc_tool_id': 1})
    assert rig.plc.diagnostic['reason_code'] == reason_code
    assert rig.batch.blackboard.read('tooloffset_session') is None
    assert rig.batch.blackboard.read('mode') == Mode.IDLE
    state = rig.events.status.data['tooloffset']
    assert state['phase'] == 'failed' and state['failure_code'] == reason_code
    record_path, = (rig.events.run_directory / 'tooloffset').glob('*/session_record.json')
    record = json.loads(record_path.read_text(encoding='utf-8'))
    assert record['outcome'] == 'failed' and record['reason'] == rig.plc.diagnostic['what']
    assert record['requests'] == [{'task_id': 1, 'func': 90, 'plc_tool_id': 1}]
    assert record['replies'] == [{'task_id': 1, 'reply_func': 99, 'coordinates': {}, 'reason': record['reason']}]


def test_90_while_baseline_is_active_replies_99(rig):
    rig.batch.blackboard.write('mode', Mode.BASELINE, 'test')
    assert rig.request(1, 90, 1) == (99, {'pc_tool_id': 1})
    assert rig.plc.diagnostic['reason_code'] == 'TOOLOFFSET-BUSY'
    assert rig.batch.blackboard.read('mode') == Mode.BASELINE


def test_preview_release_failure_replies_99(rig):
    def fail_release():
        raise OSError('主相机预览释放失败')

    rig.events.stop_main_preview = fail_release
    assert rig.request(1, 90, 1) == (99, {'pc_tool_id': 1})
    assert rig.plc.diagnostic['what'] == '主相机预览释放失败'
    assert rig.batch.blackboard.read('tooloffset_session') is None
