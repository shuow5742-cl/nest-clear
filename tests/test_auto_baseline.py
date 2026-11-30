"""T97 闭环仿真。机械坐标、倾斜焦平面与针尖图可独立注入噪声。"""

from dataclasses import replace
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pytest
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker import AsyncRequestWorker
from autoweaver.worker.clock import BTClock

from nest_clear.baseline.auto_capture import FocusCapture
from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoBaselineFailed, AutoSearch, Sample, VIEWS
from nest_clear.comm import load_contract
from nest_clear.comm.codec import decode_real32, encode_real32
from nest_clear.comm.handshake import Handshake
from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.calibration import StartCalibration
from nest_clear.flow.context import FlowContext, RequestTracker
from nest_clear.flow.modes import Mode
from nest_clear.record.events import EventRecorder
from nest_clear.tooltip.store import load_baseline
from nest_clear.tooloffset.commands import send
from nest_clear.workers.calib_camera import CaptureImages
from nest_clear.workers.plc import PlcWorker

TRAVEL = ((-10, 10),) * 3
START = (-.96, -.72, 300 / 74)
J = {'front': np.array([[74, 3, 2], [3, -1, 74]]),
     'side': np.array([[1, 74, -2], [-2, 3, 74]])}


class FocusPlanes:
    """斜置背光三棱针模拟，沿相机法向偏离焦平面时增加模糊。"""

    def __init__(self, angle=30, seed=97, optimum=(0, 0), noise=0.0):
        radians = math.radians(angle)
        self.normals = {'front': [-math.sin(radians), math.cos(radians)],
                        'side': [math.cos(radians), math.sin(radians)]}
        self.optimum = optimum
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def distance(self, name, xyz):
        return abs(np.dot(self.normals[name], np.subtract(xyz[:2], self.optimum)))

    def point(self, name, xyz, center):
        return np.array(center) + J[name] @ (np.asarray(xyz) - [*START[:2], 0])

    def sample(self, xyz, *, missing=False, shift_px=0.0):
        views = {}
        for name in VIEWS:
            uv = self.point(name, xyz, (960, 540)) + shift_px
            distance = self.distance(name, xyz)
            views[name] = {'uv': None if missing else uv.tolist(),
                           'edge': 1.5 + distance, 'size': [1920, 1080],
                           'focus': None if missing else math.exp(-(distance / .64)**2) + self.rng.normal(0, self.noise),
                           'identified_frames': 0 if missing else 5, 'measured_frames': 0 if missing else 5,
                           'reasons': ['仿真丢点'] if missing else []}
        return Sample(tuple(xyz), views)

    def render(self, name, xyz, *, size, missing=False):
        h, w = size
        frame = np.full(size, 235, np.uint8)
        if missing:
            return frame
        u, v = self.point(name, xyz, (w / 2, h / 2))
        x, y = round(u), round(v)
        # Same shaft and three-prong structure as the existing trident detector fixture.
        cv2.rectangle(frame, (x-15, 0), (x+15, y-46), 20, -1)
        for dx, end in ((-9, -9), (0, 0), (9, -4)):
            cv2.line(frame, (x+dx, y-46), (x+dx, y+end-2), 30, 5)
        sigma = math.hypot(.62, 2.6 * self.distance(name, xyz))
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
        if self.noise:
            noise = self.rng.normal(0, self.noise, frame.shape)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return frame


def drive_search(model, start=START, config=AutoBaselineConfig(), miss=(), sample=None):
    search = AutoSearch(config, TRAVEL)
    position = start
    while True:
        value = sample(search, position) if sample else model.sample(position, missing=search.moves in miss)
        position = search.step(value)
        if position is None:
            return search


@pytest.mark.parametrize('angle', [0, 15, 30])
def test_tilted_planes_center_z_and_converge(angle):
    model = FocusPlanes(angle, noise=.00008)
    search = drive_search(model, miss={14})
    assert math.dist(search.best.xyz, (0, 0, 0)) < .05
    assert search.origin[2] == pytest.approx(0, abs=.001)
    assert search.z_probe['delta_uv']['side'][1] == pytest.approx(14.8)
    assert search.rounds[-1]['intersection_delta_mm'] < .02
    assert search.grade == 'pass'
    assert all(np.allclose(search.jacobian[name]['matrix'], J[name]) for name in VIEWS)


@pytest.mark.parametrize('sign', [-1, 1])
def test_extend_scan_boundary(sign):
    model = FocusPlanes(0, optimum=(0, sign * 1.67))
    search = drive_search(model, start=(0, 0, 0))
    assert search.scans[0]['extension'] == pytest.approx([sign * 1.5, sign * 2])
    assert search.best.xyz[:2] == pytest.approx(model.optimum, abs=.03)


def test_search_range_step_limit_and_missing_retry():
    with pytest.raises(AutoBaselineFailed, match='XY 搜索范围'):
        drive_search(FocusPlanes(0, optimum=(0, 2.30)), start=(0, 0, 0))
    with pytest.raises(AutoBaselineFailed, match='超过 3 步'):
        drive_search(FocusPlanes(0), config=replace(AutoBaselineConfig(), max_moves=3))
    model = FocusPlanes(15)
    sample = lambda search, position: model.sample(position, missing=search.stage == 'scan_y' and search.scans[-1]['attempt'] == 1 and search.round == 1 and position[1] < -1.1)
    search = drive_search(model, sample=sample)
    assert search.scans[0]['loss'] > .30
    assert search.scans[1]['attempt'] == 2
    with pytest.raises(AutoBaselineFailed, match='扫Y丢点'):
        drive_search(model, sample=lambda search, xyz: model.sample(xyz, missing=search.stage == 'scan_y'))


@pytest.mark.parametrize('side_ratio,outcome', [(.90, 'pass'), (.88, 'low'), (.78, None)])
def test_with_asymmetric_measured_focus(side_ratio, outcome):
    model = FocusPlanes(0)
    cfg = replace(AutoBaselineConfig(), max_rounds=1)
    # A high side-camera peak in an unusable front frame. The two-view samples
    # near the intersection have the same weaker side score on every revisit.
    def sample(search, xyz):
        s = model.sample(xyz)
        front, side = (s.views[n] for n in VIEWS)
        if search.stage == 'scan_x':
            front['edge'] = 4
        else:
            side['focus'] *= side_ratio
        return s

    if outcome:
        search = drive_search(model, start=(0, 0, 0), config=cfg, sample=sample)
        assert search.grade == outcome
        assert search.ratios(search.best)['side'] == pytest.approx(side_ratio, abs=.001)
    else:
        with pytest.raises(AutoBaselineFailed, match='侧面.*78%.*镜头对焦'):
            drive_search(model, start=(0, 0, 0), config=cfg, sample=sample)


def test_five_frame_following_roi_on_synthetic_trident_images():
    cfg = AutoBaselineConfig()
    capture = FocusCapture({n: {'method': 'trident'} for n in VIEWS}, cfg)
    model = FocusPlanes(30, noise=.5)
    results = []
    for xyz in [(0, 0, 0), (.75, -.55, 0)]:
        images = CaptureImages()
        for n in VIEWS:
            # Four noisy frames and one recognition dropout in each view.
            images.frames[n] = [model.render(n, xyz, size=(640, 640), missing=i == 0) for i in range(5)]
        results.append(capture.measure(images, xyz))
    assert all(row.detected for row in results)
    for n in VIEWS:
        near, far = [s.views[n] for s in results]
        assert near['focus'] > far['focus']
        assert near['edge'] < far['edge']
        assert near['uv'] == pytest.approx(model.point(n, (0, 0, 0), (320, 320)), abs=2)
        assert near['identified_frames'] == 4


@pytest.mark.parametrize('angle', [0, 15, 30])
def test_search_finds_intersection_from_rendered_frames(angle, monkeypatch):
    cv2.setNumThreads(1)
    model = FocusPlanes(angle)
    cfg = AutoBaselineConfig()
    capture = FocusCapture({n: {'method': 'trident'} for n in VIEWS}, cfg)
    measure_frame = capture.measure_frame

    # Each position uses five identical frames in this noiseless case. The
    # independent noisy frames, including dropouts, are exercised above.
    measured = {}
    def once(name, frame):
        if name not in measured:
            measured[name] = measure_frame(name, frame)
        return measured[name]
    monkeypatch.setattr(capture, 'measure_frame', once)

    def render_position(search, xyz):
        measured.clear()
        images = CaptureImages()
        for name in VIEWS:
            frame = model.render(name, xyz, size=(520, 520), missing=search.moves == 14)
            images.frames[name] = [frame] * cfg.frames_per_view
        return capture.measure(images, xyz)

    search = drive_search(model, start=(*START[:2], 1.5), config=cfg, sample=render_position)
    assert math.dist(search.best.xyz, (0, 0, 0)) < .05
    assert search.grade == 'pass'
    assert search.rounds[-1]['intersection_delta_mm'] < .02


class MemoryRegisters:
    """执行真实 PlcWorker/Handshake，记录精确地址与提交顺序。"""

    def __init__(self):
        self.words = {}
        self.writes = []
        self.actual_reads = None

    def read_u16(self, address):
        return self.words.get(address, 0)

    def write_u16(self, address, word):
        self.words[address] = word
        self.writes.append(address)

    def write_real32_block(self, address, values):
        for value in values:
            for word in encode_real32(value):
                self.write_u16(address, word)
                address += 1

    def read_real32_block(self, address, count):
        if address == 40911 and self.actual_reads:
            return self.actual_reads.pop(0)
        return tuple(decode_real32([self.read_u16(a), self.read_u16(a+1)])
                     for a in range(address, address + 2*count, 2))


class MemoryCamera(AsyncRequestWorker):
    name = 'calib_camera'

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.shift = 0
        self.error = None

    def execute(self, payload):
        if self.error:
            raise self.error
        images = CaptureImages()
        for n in VIEWS:
            frame = np.full((8, 8), 225, np.uint8)
            images.frames[n] = [frame] * payload['frames_per_view']
        images.sample = self.model.sample(payload['actual'], shift_px=self.shift)
        images.camera_settings = {n: {'backend': 'mock'} for n in VIEWS}
        return images


@pytest.fixture
def plc_loop(tmp_path, monkeypatch):
    raw = load_config('config/nest_clear.yaml')
    automatic = replace(raw.tool_calibration.auto_baseline, arrival_window_s=.0001,
                        arrival_timeout_s=.025, max_rounds=3)
    config = replace(raw, travel=TRAVEL, tool_calibration=replace(raw.tool_calibration, auto_baseline=automatic))
    registers = MemoryRegisters()
    board = WorldBoard()
    clock = BTClock(board)
    events = EventRecorder(tmp_path, run=True)
    plc = PlcWorker(Handshake(registers, load_contract('config/plc_contract.yaml'), events=events))
    camera = MemoryCamera(FocusPlanes(15))
    clock.attach_worker(plc)
    clock.attach_worker(camera)
    batch = build_batch(board, config, [(0., 0., 0.)], RequestTracker(0), events)
    handle = clock.submit(batch)

    monkeypatch.setattr(FocusCapture, 'measure', lambda self, images, xyz: images.sample)
    task = 0

    def request(func, position, tool_id=3):
        nonlocal task
        task += 1
        registers.write_real32_block(40911, position)
        registers.writes.clear()
        registers.words.update({40903: task, 40904: func, 40905: tool_id})
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            clock.tick_once()
            if registers.read_u16(40933) == task and not events.request_pending:
                assert registers.writes[-1] == 40933
                assert registers.read_u16(40935) == tool_id
                assert registers.writes.index(40935) < registers.writes.index(40934)
                return registers.read_u16(40934)
            assert handle.result is None
            time.sleep(.0003)
        pytest.fail(f'未提交应答 {task} / {func}')

    try:
        yield request, registers, camera, batch, events, config
    finally:
        clock.shutdown()


def run_plc_search(loop, tool):
    request, registers, _, _, _, _ = loop
    position = START
    function, done, address = (100, 111, 40948) if tool == 1 else (110, 121, 40954)
    for _ in range(251):
        reply = request(function, position)
        if reply == done:
            return position
        assert reply == function
        assert registers.writes[:6] == list(range(address, address+6))
        position = registers.read_real32_block(address, 3)
    pytest.fail('自动搜索超时')


@pytest.mark.parametrize('tool,shift,reply', [(1, 0, 130), (2, 2.1, 131)])
def test_wire_protocol_confirm_and_compatibility(plc_loop, tool, shift, reply):
    request, registers, camera, batch, events, config = plc_loop
    path = Path(config.tool_calibration.directory) / f'tool{tool}_baseline.yaml'
    old = path.read_bytes()
    point = run_plc_search(plc_loop, tool)
    assert math.dist(point, (0, 0, 0)) < .05
    assert path.read_bytes() == old
    camera.shift = shift
    assert request(130, point) == reply
    assert registers.writes == [40935, 40934, 40933]
    assert batch.blackboard.read('mode') == Mode.IDLE
    directory, = (events.run_directory / 'baseline').iterdir()
    result = json.loads((directory / 'auto_result.json').read_text())
    assert result['conclusion'] == ('saved' if reply == 130 else 'failed')
    assert (directory / 'best_front_03.png').is_file()
    assert (directory / 'confirm_side_03.png').is_file()
    trace = (directory / 'auto_trace.csv').read_text().splitlines()
    assert 'actual_x' in trace[0] and 'side_u' in trace[0] and ',confirm,' in trace[-1]
    history = [json.loads(row) for row in (directory / 'events.jsonl').read_text().splitlines()]
    assert all(a['event'] == 'request' and b['event'] == 'reply' and a['task_id'] == b['task_id']
               for a,b in zip(history[::2], history[1::2]))
    if reply == 131:
        assert path.read_bytes() == old
        assert '像素偏差' in result['failure_reason']
    else:
        baseline = load_baseline(path)
        assert not baseline.jacobian_pending
        assert all(np.allclose(v.jacobian, J[v.name]) for v in baseline.views)
        node = StartCalibration(FlowContext(None, config, [], RequestTracker(0), events))
        node.set_blackboard(batch.blackboard)
        batch.blackboard.write('request_func', 100, 'test')
        node.perform()
        assert not batch.blackboard.read('tooltip_session')['probing']


def test_arrival_timeout_uses_window_and_abort_or_exception_answers(plc_loop):
    request, registers, camera, batch, events, _ = plc_loop
    assert request(100, START) == 100
    session = batch.blackboard.read('auto_baseline_session')
    target = session.search.target
    assert request(100, target, tool_id=2) == 999
    assert batch.blackboard.read('auto_baseline_session') is session
    shifted = (target[0], target[1], target[2] + .03)
    assert request(100, shifted) == 100
    trace = (session.directory / 'auto_trace.csv').read_text()
    assert 'timeout' in trace
    assert session.search.samples[0].xyz[2] == pytest.approx(shifted[2], abs=.0001)
    send(events.directory, 'auto_baseline_abort', {'session': session.key})
    assert request(100, session.search.target) == 131
    camera.error = RuntimeError('仿真采图异常')
    assert request(100, START) == 999
    assert batch.blackboard.read('mode') == Mode.IDLE


def test_manual_session_conflict(plc_loop):
    request, _, _, batch, events, _ = plc_loop
    batch.blackboard.write('mode', Mode.BASELINE, 'test')
    assert request(110, START) == 131
    assert batch.blackboard.read('mode') == Mode.BASELINE
    assert '手动对刀基准进行中' in events.status.data['auto_baseline']['message']
