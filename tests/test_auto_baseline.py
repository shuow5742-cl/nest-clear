"""T97 闭环仿真。机械坐标、倾斜焦平面与针尖图可独立注入噪声。"""

import csv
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

from calibration_fixtures import LEGACY_STATION_MM_PER_PX
from nest_clear.baseline.auto_capture import FocusCapture
from nest_clear.baseline.ref_cone_guard import ConeClearance, ConeGap
from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.baseline.auto_search import AutoBaselineFailed, AutoSearch, Sample, VIEWS, fit_peak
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
from nest_clear.tooltip.ref_cone import RefConeResult
from nest_clear.tooltip.ref_cone_gap import SCALE_MODE
from nest_clear.workers.calib_camera import CalibCameraWorker, CaptureImages
from nest_clear.workers.plc import PlcWorker

TRAVEL = ((-10, 10),) * 3
START = (-.96, -.72, 300 / 74)
SIM_CONFIG = AutoBaselineConfig(ref_cone_guard='off')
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


def drive_search(model, start=START, config=SIM_CONFIG, miss=(), sample=None):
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
    assert search.rounds[-1]['passed'] is True
    assert '合格→结束' in search.rounds[-1]['verify_reason']
    if angle == 0:
        assert len(search.rounds) == 1
    else:
        assert len(search.rounds) == 2
        assert '不合格→下一轮' in search.rounds[0]['verify_reason']
    assert search.grade == 'pass'
    quality = search.jacobian_quality
    assert quality['passed']
    assert [p['axis'] for p in quality['probes']] == list('XYZ')
    assert all(p['requested_delta_mm'] == .3 for p in quality['probes'])
    assert min(quality['excitation_mm'].values()) >= .2
    for name in VIEWS:
        relative_error = np.linalg.norm(search.jacobian[name]['matrix'] - J[name]) / np.linalg.norm(J[name])
        assert relative_error < .05


def test_jacobian_retries_a_missing_y_probe_and_returns_from_same_direction():
    model = FocusPlanes(0)
    config = replace(SIM_CONFIG, jacobian_radius_mm=.01)
    targets = []

    def sample(search, xyz):
        missing = False
        if search.stage == 'jacobian':
            targets.append(xyz)
            missing = len(targets) == 4  # First Y probe.
        return model.sample(xyz, missing=missing)

    search = drive_search(model, config=config, sample=sample)
    quality = search.jacobian_quality
    assert quality['passed']
    assert [p['axis'] for p in quality['probes']] == list('XYZY')
    assert not quality['probes'][1]['detected']
    assert quality['probes'][-1]['requested_delta_mm'] < -.3
    assert quality['excitation_mm']['Y'] >= .2
    best = search.best.xyz
    assert [targets[i] for i in (2, 5, 7, 10)] == [best] * 4
    assert [targets[i] for i in (1, 4, 9)] == [search.approach_start(best)] * 3
    assert targets[6][2] > best[2]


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
        drive_search(FocusPlanes(0), config=replace(SIM_CONFIG, max_moves=3))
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
    cfg = replace(SIM_CONFIG, max_rounds=1, first_step_mm=0.1)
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
    cfg = SIM_CONFIG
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
    cfg = SIM_CONFIG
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
    assert search.rounds[-1]['passed'] is True
    assert '合格→结束' in search.rounds[-1]['verify_reason']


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
        self.cone_rows = None
        self.missing_tip = None
        self.targets = []
        self.frame_counts = []

    def execute(self, payload):
        if self.error:
            raise self.error
        images = CaptureImages()
        images.sample = self.model.sample(payload['actual'], shift_px=self.shift)
        self.targets.append(payload.get('target'))
        self.frame_counts.append(payload.get('frames_per_view'))
        for n in VIEWS:
            frame = np.full((8, 8), 225, np.uint8)
            if self.cone_rows:
                frame = np.full((1080, 1440), 225, np.uint8)
                view = images.sample.views[n]
                view['size'] = [1440, 1080]
                if n == self.missing_tip:
                    view['uv'] = None
                    view['identified_frames'] = 0
                    view['measured_frames'] = 0
                view['guard_uvs'] = [view['uv']] * payload['frames_per_view']
                tip_x, tip_y = map(round, view['uv']) if view['uv'] is not None else (0, 0)
                if n != self.missing_tip:
                    cv2.rectangle(frame, (tip_x-35, 0), (tip_x+35, 64), 35, -1)
                    cv2.line(frame, (tip_x, 60), (tip_x, tip_y), 25, 9)
                y = self.cone_rows.get(n)
                if y is not None:
                    u = 960
                    half = round(8 + (1079-y)*.57)
                    cv2.fillConvexPoly(frame, np.array([(u-8, y), (u+8, y), (u+half, 1079),
                                                       (u-half, 1079)]), 35)
            images.frames[n] = [frame] * payload['frames_per_view']
        images.camera_settings = {n: {'backend': 'mock'} for n in VIEWS}
        return images


@pytest.fixture
def plc_loop(tmp_path, monkeypatch, request, legacy_station_scales):
    from calibration_fixtures import seed_offset, write_camera
    options = getattr(request, 'param', 'off')
    guard_mode, minimum = options if isinstance(options, tuple) else (options, .2)
    raw = load_config('config/nest_clear.yaml')
    automatic = replace(raw.tool_calibration.auto_baseline, arrival_window_s=.0001,
                        arrival_timeout_s=.25,
                        max_rounds=3, ref_cone_guard=guard_mode, jacobian_min_excitation_mm=minimum)
    config = replace(raw, travel=TRAVEL, tool_calibration=replace(raw.tool_calibration, auto_baseline=automatic, station_z_max_mm=10.0))
    camera_path = write_camera(tmp_path / 'camera.yaml')
    config = replace(config, vision=replace(config.vision, calibration=str(camera_path)),
                     tool_calibration=replace(config.tool_calibration, directory=str(tmp_path)))
    for tool in (1, 2):
        seed_offset(tmp_path, camera_path, tool, config.tools[tool - 1])
        example = Path(__file__).resolve().parents[1] / 'config/calibration/examples' / f'tool{tool}_baseline.yaml'
        (tmp_path / example.name).write_bytes(example.read_bytes())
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

    def send_request(func, position, tool_id=3):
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
        yield send_request, registers, camera, batch, events, config
    finally:
        clock.shutdown()


def run_plc_search(loop, tool, start=START):
    request, registers, _, _, _, _ = loop
    position = start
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
    with (directory / 'auto_trace.csv').open(encoding='utf-8') as stream:
        trace_rows = list(csv.DictReader(stream))
    scan_rows = [r for r in trace_rows if r['stage'] in ('scan_x', 'scan_y')]
    non_scan_rows = [r for r in trace_rows if r['stage'] not in ('scan_x', 'scan_y')]
    assert len(camera.frame_counts) == len(trace_rows)
    assert all(cnt == 3 for cnt, row in zip(camera.frame_counts, trace_rows) if row['stage'] in ('scan_x', 'scan_y'))
    assert all(cnt == 5 for cnt, row in zip(camera.frame_counts, trace_rows) if row['stage'] not in ('scan_x', 'scan_y'))
    assert scan_rows and non_scan_rows
    verify_rows = [r for r in trace_rows if r['stage'] in ('verify', 'confirm') and r['verify_passed']]
    assert verify_rows
    for vr in verify_rows:
        assert vr['front_peak_scan'].startswith('scan_y#')
        assert vr['side_peak_scan'].startswith('scan_x#')
        assert float(vr['front_peak']) > 0 and float(vr['side_peak']) > 0
        assert float(vr['front_ratio']) > 0 and float(vr['side_ratio']) > 0
    history = [json.loads(row) for row in (directory / 'events.jsonl').read_text().splitlines()]
    req_rep = [row for row in history if row['event'] in ('request', 'reply')]
    assert req_rep and all(a['event'] == 'request' and b['event'] == 'reply' and a['task_id'] == b['task_id']
               for a, b in zip(req_rep[::2], req_rep[1::2]))
    assert any(row['event'] == 'tip_frames' for row in history)
    verify_events = [row for row in history if row['event'] == 'verify']
    assert len(verify_events) >= 2
    assert any(row['stage'] == 'confirm' and row['passed'] is (reply == 130) for row in verify_events)
    for ve in verify_events:
        assert ve['views']['front']['scan']['stage'] == 'scan_y'
        assert ve['views']['side']['scan']['stage'] == 'scan_x'
        assert ve['views']['front']['ratio'] is not None and ve['views']['side']['ratio'] is not None
    assert (directory / 'prepare_front_01.png').is_file() and (directory / 'prepare_side_05.png').is_file()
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
    shifted = (target[0], target[1], target[2] + .03)
    assert request(100, shifted) == 100
    trace = (session.directory / 'auto_trace.csv').read_text()
    assert 'timeout' in trace
    assert session.search.samples[0].xyz[2] == pytest.approx(shifted[2], abs=.0001)
    send(events.directory, 'auto_baseline_abort', {'session': session.key})
    assert request(100, session.search.target) == 131
    # 131 非 999 不锁存，可重新发起；错工具号回 999 后触发故障锁存
    assert request(100, START) == 100
    session2 = batch.blackboard.read('auto_baseline_session')
    assert request(100, session2.search.target, tool_id=2) == 999
    assert batch.blackboard.read('auto_baseline_session') is session2
    assert batch.blackboard.read('fault_latched') is True
    assert request(100, session2.search.target) == 999


def test_unstable_arrival_never_starts_auto_baseline_capture(plc_loop):
    request, registers, camera, batch, _, _ = plc_loop
    x, y, z = START
    registers.actual_reads = [(x, y, z - .05), (x, y, z + .05)] * 100
    assert request(100, START) == 131
    assert not camera.frame_counts
    assert batch.blackboard.read('mode') == Mode.IDLE


def test_manual_session_conflict(plc_loop):
    request, _, _, batch, events, _ = plc_loop
    batch.blackboard.write('mode', Mode.BASELINE, 'test')
    assert request(110, START) == 131
    assert batch.blackboard.read('mode') == Mode.BASELINE
    assert '手动对刀基准进行中' in events.status.data['auto_baseline']['message']


class GuardFocusPlanes(FocusPlanes):
    def point(self, name, xyz, center):
        u, _ = super().point(name, xyz, center)
        return np.array((u, center[1] - xyz[2] / LEGACY_STATION_MM_PER_PX[name]))


def physical_cone_rows(side_row, center=540):
    gap_mm = (side_row - center) * LEGACY_STATION_MM_PER_PX['side']
    return {'front': round(center + gap_mm / LEGACY_STATION_MM_PER_PX['front']), 'side': side_row}


@pytest.mark.parametrize('plc_loop', ['required'], indirect=True)
def test_missing_guard_interlocks_before_target_registers(plc_loop):
    request, registers, _, batch, events, config = plc_loop
    assert config.tool_calibration.auto_baseline.ref_cone_guard == 'required'
    assert request(100, START) == 131
    assert registers.writes == [40935, 40934, 40933]
    assert batch.blackboard.read('mode') is Mode.IDLE
    assert '未找到可靠的底部锥形轮廓' in events.status.data['auto_baseline']['message']


@pytest.mark.parametrize('plc_loop', ['required'], indirect=True)
@pytest.mark.parametrize('limited', [False, True])
def test_simulated_standard_cone_and_jacobian_return(plc_loop, limited):
    request, registers, camera, batch, events, _ = plc_loop
    camera.model = GuardFocusPlanes(15)
    camera.cone_rows = physical_cone_rows(504 if limited else 950)
    p0 = run_plc_search(plc_loop, 1, start=(*START[:2], 2.0))
    session = batch.blackboard.read('auto_baseline_session')
    assert session.search.stage == 'wait_confirm'
    with (session.directory / 'auto_trace.csv').open() as stream:
        trace = list(csv.DictReader(stream))
    assert trace[0]['front_gap_mode'] == '比例尺模式'
    assert trace[-1]['front_gap_mode'] == '雅可比模式'
    assert trace[-1]['guard_decision'] == '通过'
    assert float(trace[-1]['guard_predicted_mm']) >= .5
    assert session.search.best.xyz[2] == pytest.approx(p0[2], abs=1e-7)
    assert camera.targets[-2][2] > p0[2] and all(point[2] >= p0[2] for point in camera.targets[-2:])
    if limited:
        # T111: 保守间隙扣除了不确定度余量（0.05 + rms*scale），限幅停位较原始值更保守
        assert p0[2] == pytest.approx(1.044, abs=.02)
        assert session.search.z_constraints[-1]['reason'] == '标准尖间隙下限'
        assert '间隙下限' in events.status.data['auto_baseline']['message']
    else:
        assert abs(p0[2]) < .03
    assert request(130, p0) == 130
    assert registers.writes == [40935, 40934, 40933]


@pytest.mark.parametrize(('plc_loop', 'bad_matrix'), [(('off', 5.0), False), ('off', True)], indirect=['plc_loop'])
def test_auto_baseline_saves_pending_and_records_the_reason(plc_loop, bad_matrix):
    request, _, camera, batch, events, _ = plc_loop
    if bad_matrix:
        class BadResponse(FocusPlanes):
            def point(self, name, xyz, center):
                uv = super().point(name, xyz, center)
                if name == 'front':
                    uv[0] += 50 * xyz[1]
                return uv

        camera.model = BadResponse(15)
    p0 = run_plc_search(plc_loop, 1)
    session = batch.blackboard.read('auto_baseline_session')
    assert request(130, p0) == 130
    result = json.loads((session.directory / 'auto_result.json').read_text())
    assert result['jacobian_pending'] and not result['jacobian']
    reason = '串扰' if bad_matrix else '激励不足'
    assert reason in result['jacobian_quality']['reason']
    assert reason in events.status.data['auto_baseline']['message']
    baseline = load_baseline(result['saved_path'])
    assert baseline.jacobian_pending and all(v.jacobian is None for v in baseline.views)
    assert baseline.jacobian_quality == result['jacobian_quality']


@pytest.mark.parametrize('plc_loop', ['required'], indirect=True)
@pytest.mark.parametrize('shift,expected', [(14, 110), (-100, 131)])
def test_dual_gap_tolerance_at_next_wire_target(plc_loop, shift, expected):
    request, registers, camera, _, events, _ = plc_loop
    camera.model = GuardFocusPlanes(15)
    camera.cone_rows = physical_cone_rows(950)
    assert request(110, (*START[:2], 2.0)) == 110
    target = registers.read_real32_block(40954, 3)
    camera.cone_rows['side'] += shift
    assert request(110, target) == expected
    if expected == 131:
        assert registers.writes == [40935, 40934, 40933]
        assert '疑似识别错误' in events.status.data['auto_baseline']['message']
    else:
        assert registers.writes[:6] == list(range(40954, 40960))
        assert .15 < events.status.data['auto_baseline']['cone_clearance']['difference_mm'] < .35


def test_field_scale_clearance_tolerance():
    front_px, side_px = 3.888 / .0135, 3.570 / .0135
    front = front_px * LEGACY_STATION_MM_PER_PX['front']
    side = side_px * LEGACY_STATION_MM_PER_PX['side']
    assert (front, side) == pytest.approx((3.6576, 3.570))
    search = AutoSearch(AutoBaselineConfig(), TRAVEL)
    point = (0., 0., 0.)
    def check(front_gap, side_gap, mode):
        clearance = ConeClearance(ConeGap(front_gap, mode=mode), ConeGap(side_gap, mode=mode))
        search.current = Sample(point, {}, clearance)
        return search.cone_gap()

    # T111: 比例尺模式保守间隙 = min(front, side) - (0.15 + 3% * gap)
    expected_cons = side - (0.15 + 0.03 * side)
    assert check(front, side, SCALE_MODE) == pytest.approx(expected_cons)
    assert check(side + .25, side, SCALE_MODE) == pytest.approx(expected_cons)
    # 仅在明显识别错误（单路相差 > max(0.5, 15% * gap)）时拦截
    for gaps in ((side + .65, side), (side, side + .65)):
        with pytest.raises(AutoBaselineFailed, match='疑似识别错误'):
            check(*gaps, SCALE_MODE)


def test_joint_gap_at_field_y_scan_landing():
    # 034904_214992_tool1_task1, tasks 6 and 7. The initial matrix is
    # fitted from task 1 and the Z/X/Y probe observations (tasks 2–4).
    matrices = {
        'front': [[-73.932393, 5.230418, 1.826214], [1.941286, .741172, -79.112297]],
        'side': [[-.083044, -75.887147, 1.516930], [-.373922, .177091, -74.160350]],
    }
    positions = [(-10.794883, 222.959284, -34.069019), (-10.794950, 221.453344, -34.069019)]
    tips = [((956.915300, 539.921448), (811.676889, 577.782898)),
            ((958.653306, 529.960266), (921.500101, 577.574280))]
    cones = [((962.273384, 812.996944), (806.940846, 828.916856)),
             ((962.199561, 812.992758), (806.942034, 828.922668))]

    def sample(step, front_cone_error=0):
        gaps = {}
        views = {}
        for name, tip, (u, v) in zip(VIEWS, tips[step], cones[step]):
            cone = RefConeResult(ok=True, point_uv=(u, v + (front_cone_error if name == 'front' else 0)),
                                 axis_direction=(0., -1.), gap_resolvable=True)
            gaps[name] = ConeGap(None, cone=cone, tip_uv=tip)
            views[name] = {'uv': tip}
        clearance = ConeClearance(**gaps).reproject(search.mm_per_px, search.guard_jacobians)
        return Sample(positions[step], views, clearance)

    search = AutoSearch(AutoBaselineConfig(), TRAVEL, LEGACY_STATION_MM_PER_PX)
    search.set_guard_jacobians(matrices)
    s0 = search.update_guard_jacobians(sample(0))
    search.current = s0
    before = search.cone_gap()
    # T111: 扫 Y 落点模型误差不拦截，先在线更新雅可比再算保守间隙
    s1 = search.update_guard_jacobians(sample(1))
    search.current = s1
    after = search.cone_gap()
    assert after > 3.0
    assert abs(after - before) < 0.2
    assert search.current.clearance.joint_residual_rms_px < 15.0

    # 明显识别错误（40px 跳变）-> 疑似识别错误拦截
    search.current = sample(1, front_cone_error=40)
    with pytest.raises(AutoBaselineFailed, match='疑似识别错误'):
        search.cone_gap()


def test_dual_gap_tolerance_defaults_and_legacy_config():
    assert AutoBaselineConfig.parse({}).dual_gap_tolerance_mm == .15
    assert AutoBaselineConfig.parse({}).scale_mode_relative_tol == .03
    assert AutoBaselineConfig.parse({'dual_gap_tolerance_mm': .12}).dual_gap_tolerance_mm == .12
    assert AutoBaselineConfig.parse({'cone_agreement_mm': .05}).dual_gap_tolerance_mm == .05
    assert AutoBaselineConfig.parse({'joint_residual_tolerance_px': 2}).joint_residual_tolerance_px == 2


def test_xy_guard_uses_stable_plc_pose_as_search_origin(plc_loop):
    request, registers, _, batch, _, _ = plc_loop
    x, y, z = START
    registers.actual_reads = [(x - 3.1, y, z), (x + .05, y, z), (x - .05, y, z)]
    assert request(100, START) == 100
    search = batch.blackboard.read('auto_baseline_session').search
    assert search.initial == pytest.approx(START)


def test_xy_hard_guard_is_per_axis_and_runs_after_search_offset():
    search = AutoSearch(SIM_CONFIG, TRAVEL)
    search.initial = (1., 1., 0.)
    search.origin = (2.9, 1., 0.)
    search.current = FocusPlanes().sample(search.origin)
    search.check_hard_xy((4., 4., 0.))
    with pytest.raises(AutoBaselineFailed, match='目标超出起点 ±3mm 安全范围'):
        next(search.move((4.1, 1., 0.)))


def test_upper_clip_uses_more_restrictive_camera_and_never_writes_beyond_it():
    search = AutoSearch(SIM_CONFIG, TRAVEL)
    search.initial = (0., 0., 0.)
    search.current = GuardFocusPlanes().sample(search.initial)
    search.current.views['front']['uv'][1] = 80
    search.current.views['side']['uv'][1] = 50
    search.vertical_slopes = {'front': -60, 'side': -100}
    pending = search.move((0., 0., .2), center=True)
    target = next(pending)
    assert target[2] <= .10
    assert 50 - 100 * target[2] >= 40
    assert search.z_constraints[-1]['reason'] == '两路相机图像上边缘'
    search.check_target(target)


@pytest.mark.parametrize('plc_loop', ['required'], indirect=True)
def test_scale_mode_extra_margin_blocks_lateral_probe(plc_loop):
    request, registers, camera, batch, events, _ = plc_loop
    camera.model = GuardFocusPlanes(15)
    camera.cone_rows = physical_cone_rows(497)
    start = (*START[:2], 1.)
    # T171: 比例尺模式保守间隙不足安全下限时，先保持 XY 只抬 Z 至 align_clearance_mm 再识别，而非直接报 131
    assert request(100, start) == 100
    lifted = registers.read_real32_block(40948, 3)
    assert lifted[:2] == pytest.approx(start[:2], abs=1e-4)
    assert lifted[2] > start[2] + 0.5
    state = events.status.data['auto_baseline']
    assert '抬升 Z' in state['message']
    assert .5 < state['cone_clearance']['front']['mm'] + .2 < .65


@pytest.mark.parametrize('plc_loop', ['required'], indirect=True)
def test_missing_needle_with_valid_cones_blocks(plc_loop):
    request, registers, camera, _, events, _ = plc_loop
    camera.model = GuardFocusPlanes(15)
    camera.cone_rows = {name: 950 for name in VIEWS}
    camera.missing_tip = 'side'
    assert request(100, (*START[:2], 2.)) == 131
    assert registers.writes == [40935, 40934, 40933]
    state = events.status.data['auto_baseline']
    assert state['cone_clearance']['side']['cone']['ok']
    assert '侧面：未识别到可靠针尖' in state['message']


@pytest.mark.parametrize('plc_loop', ['required'], indirect=True)
def test_saved_measured_jacobian_is_available_before_probe(plc_loop):
    from nest_clear.tooltip import ToolTipBaseline, ViewCalib
    from nest_clear.tooltip.schema import save_baseline

    request, registers, camera, batch, events, config = plc_loop
    camera.model = GuardFocusPlanes(15)
    camera.cone_rows = physical_cone_rows(950)
    matrices = {name: np.array([J[name][0], [0, 0, -1 / (.0127 if name == 'front' else .0135)]])
                for name in VIEWS}
    baseline = ToolTipBaseline('tool1', START, tuple(ViewCalib(name, (960, 540), matrices[name])
                                                  for name in VIEWS), jacobian_measured_at='simulation')
    save_baseline(baseline, Path(config.tool_calibration.directory) / 'tool1_baseline.yaml')
    assert request(100, (*START[:2], 2.)) == 100
    assert events.status.data['auto_baseline']['cone_clearance']['mode'] == '雅可比模式'
    target = registers.read_real32_block(40948, 3)
    assert request(100, target) == 100
    assert registers.read_real32_block(40948, 3)[:2] == target[:2]


def _render_trident_with_cone(model, name, xyz, *, size=(720, 960), missing_tip=False, cone_y=560):
    frame = model.render(name, xyz, size=size, missing=missing_tip)
    if cone_y is not None:
        h, w = size
        u = w // 2
        half = round(8 + (h - 1 - cone_y) * .57)
        cv2.fillConvexPoly(frame, np.array([(u - 8, cone_y), (u + 8, cone_y), (u + half, h - 1), (u - half, h - 1)]), 35)
    return frame


@pytest.mark.usefixtures('legacy_station_scales')
@pytest.mark.parametrize('failed_indices,expected_reply', [((4,), 100), ((2,), 100), ((2, 3, 4), 131)])
def test_real_capture_last_or_middle_dropout_continues_while_2_of_5_fails_with_count(
        tmp_path, failed_indices, expected_reply):
    """使用真实 FocusCapture + RefConeDetector：4/5（含末帧或中间帧失败）继续，2/5 拦 131 且写明成功帧数。"""
    raw = load_config('config/nest_clear.yaml')
    automatic = replace(raw.tool_calibration.auto_baseline, arrival_window_s=.0001, arrival_timeout_s=.25,
                        max_rounds=3, ref_cone_guard='required')
    config = replace(raw, travel=TRAVEL, tool_calibration=replace(raw.tool_calibration, auto_baseline=automatic,
                                                                 station_z_max_mm=10.0))
    registers = MemoryRegisters()
    board = WorldBoard()
    clock = BTClock(board)
    events = EventRecorder(tmp_path, run=True)
    plc = PlcWorker(Handshake(registers, load_contract('config/plc_contract.yaml'), events=events))
    model = GuardFocusPlanes(15)

    start = (*START[:2], 1.5)
    camera = CalibCameraWorker({name: {'backend': 'mock', 'warmup': True} for name in VIEWS}, events=events)
    for name in VIEWS:
        cone_y = physical_cone_rows(560, center=360)[name]
        valid = _render_trident_with_cone(model, name, start, cone_y=cone_y)
        missing = _render_trident_with_cone(model, name, start, cone_y=cone_y, missing_tip=True)
        sequence = iter([valid] * 3 + [missing if name == 'front' and index in failed_indices else valid
                                       for index in range(5)])
        camera.cameras[name].capture = sequence.__next__

    clock.attach_worker(plc)
    clock.attach_worker(camera)
    batch = build_batch(board, config, [(0., 0., 0.)], RequestTracker(0), events)
    handle = clock.submit(batch)
    try:
        registers.write_real32_block(40911, start)
        registers.writes.clear()
        registers.words.update({40903: 1, 40904: 100, 40905: 3})
        deadline = time.monotonic() + 8
        reply = None
        while time.monotonic() < deadline:
            clock.tick_once()
            if registers.read_u16(40933) == 1 and not events.request_pending:
                reply = registers.read_u16(40934)
                break
            assert handle.result is None
            time.sleep(.001)
        assert reply == expected_reply
        directory, = (events.run_directory / 'baseline').iterdir()
        for view_name in VIEWS:
            for idx in range(1, 6):
                assert (directory / f'prepare_{view_name}_{idx:02}.png').is_file()
        with (directory / 'auto_trace.csv').open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 1 and rows[0]['stage'] == 'prepare'
        front_frames = json.loads(rows[0]['front_frames'])
        assert len(front_frames) == 5
        assert sum(1 for item in front_frames if item['ok']) == 5 - len(failed_indices)
        assert all(not front_frames[i]['ok'] and front_frames[i]['reason'] for i in failed_indices)
        session_events = [json.loads(line) for line in (directory / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        timing_event, = (row for row in session_events if row['event'] == 'prepare_timing')
        timings = json.loads(rows[0]['prepare_timings'])
        for key in ('close_preview_s', 'arrival_s', 'recognition_s', 'guard_s', 'archive_s', 'first_pair_s'):
            assert timings[key] >= 0
            assert timing_event[key] == timings[key]
        assert timing_event['reply_code'] == expected_reply
        assert timing_event['reply_ready_s'] >= timings['first_pair_s']
        for name, captured in timings['cameras'].items():
            assert captured == timing_event['cameras'][name]
            assert captured['warmup_discarded'] == 3
            assert captured['open_s'] >= 0 and captured['warmup_s'] > 0
            assert len(captured['frame_s']) == 5 and min(captured['frame_s']) > 0
            assert captured['first_image_s'] <= timings['first_pair_s']
        tip_events = [row for row in session_events if row['event'] == 'tip_frames']
        assert len(tip_events) == 1 and len(tip_events[0]['views']['front']['frames']) == 5
        if expected_reply == 100:
            assert rows[0]['guard_decision'] == '通过'
            assert events.status.data['mode'] == Mode.AUTO_BASELINE.value
            clearance = [row for row in session_events if row['event'] == 'ref_cone_clearance'][0]
            assert clearance['gap']['front']['tip_uv'] is not None
        else:
            result = json.loads((directory / 'auto_result.json').read_text(encoding='utf-8'))
            assert '正面：未识别到可靠针尖' in result['failure_reason']
            assert '2/5' in result['failure_reason']
            assert events.status.data['auto_baseline']['message'] == result['failure_reason']
            from nest_clear.paths import live_image_file
            for view_name in VIEWS:
                assert live_image_file(events.directory, f'auto_baseline_{view_name}').is_file()
    finally:
        clock.shutdown()


def test_non_prepare_failure_archives_failed_step_frames(plc_loop):
    request, _, camera, batch, events, _ = plc_loop
    assert request(100, START) == 100
    session = batch.blackboard.read('auto_baseline_session')
    target = session.search.target
    camera.model = FocusPlanes(15)
    # 触发 Z 居中探测失败（超出视野），验证保存 failed_z_center_*.png
    camera.error = None
    orig_execute = camera.execute
    def fail_tip(payload):
        images = orig_execute(payload)
        for n in VIEWS:
            images.sample.views[n]['uv'] = None
            images.sample.views[n]['identified_frames'] = 2
            images.sample.views[n]['total_frames'] = 5
        return images
    camera.execute = fail_tip
    assert request(100, target) == 131
    assert any(session.directory.glob('failed_*_front_01.png'))
    assert any(session.directory.glob('failed_*_side_05.png'))
    result = json.loads((session.directory / 'auto_result.json').read_text(encoding='utf-8'))
    assert '2/5' in result['failure_reason']


def test_focus_axis_config_and_cross_axis_isolation():
    default = AutoBaselineConfig.parse({})
    assert default.focus_axis == {'front': 'y', 'side': 'x'}
    assert default.first_step_mm == 0.2
    assert default.next_half_mm == 0.4
    assert default.scan_frames_per_view == 3
    assert AutoBaselineConfig.parse({'focus_axis': {'front': 'X', 'side': 'Y'}}).focus_axis == {'front': 'x', 'side': 'y'}
    for bad in ({'front': 'z'}, {'front': 'y', 'side': 'y'}, {'top': 'x'}, 'y'):
        with pytest.raises(ValueError, match='focus_axis'):
            AutoBaselineConfig.parse({'focus_axis': bad})

    model = FocusPlanes(15)
    def sample_with_spurious_cross_peak(search, xyz):
        s = model.sample(xyz)
        if search.stage == 'scan_x':
            s.views['front']['focus'] = 999.0
        elif search.stage == 'scan_y':
            s.views['side']['focus'] = 999.0
        return s

    search = drive_search(model, config=SIM_CONFIG, sample=sample_with_spurious_cross_peak)
    assert search.grade == 'pass'
    assert search.peaks['front']['stage'] == 'scan_y' and search.peaks['front']['axis'] == 'y'
    assert search.peaks['side']['stage'] == 'scan_x' and search.peaks['side']['axis'] == 'x'
    assert search.peaks['front']['value'] < 5.0 and search.peaks['side']['value'] < 5.0
    assert search.scans[0]['samples'] == 16
    r2_scan = search.scans[2]
    assert r2_scan['samples'] >= 17
    r2_half = (r2_scan['range'][1] - r2_scan['range'][0]) / 2
    assert r2_half >= 0.75 * search.dof_widths['front'] - 1e-6
    with pytest.raises(ValueError, match='景深方向'):
        next(search.scan((0.0, 0.0, 0.0), 0, 'front'))


def test_synthetic_background_texture_does_not_inflate_reference_peak():
    model = FocusPlanes(15)
    cfg = replace(SIM_CONFIG, max_rounds=2)
    capture = FocusCapture({n: {'method': 'trident'} for n in VIEWS}, cfg)

    def render_with_bg_texture(search, xyz):
        images = CaptureImages()
        for name in VIEWS:
            frame = model.render(name, xyz, size=(520, 520))
            if name == 'front' and (search.stage == 'scan_x' or abs(xyz[1]) > 0.35):
                # Strong backlight LED texture in ROI and 4px outside the shaft should not inflate front focus.
                u = round(model.point(name, xyz, (260, 260))[0])
                frame[120:420, max(0, u - 70):max(0, u - 40)] = 30
                frame[120:420, min(520, u + 40):min(520, u + 70)] = 30
                frame[120:420, max(0, u - 26):max(0, u - 21)] = 160
                frame[120:420, max(0, u - 21):max(0, u - 19)] = 255
                frame[120:420, min(520, u + 19):min(520, u + 21)] = 255
                frame[120:420, min(520, u + 21):min(520, u + 26)] = 160
            count = cfg.scan_frames_per_view if search.stage in ('scan_x', 'scan_y') else cfg.frames_per_view
            images.frames[name] = [frame] * count
        return capture.measure(images, xyz)

    search = drive_search(model, start=(*START[:2], 1.5), config=cfg, sample=render_with_bg_texture)
    assert math.dist(search.best.xyz, (0, 0, 0)) < .05
    assert search.peaks['front']['stage'] == 'scan_y'
    assert search.peaks['side']['stage'] == 'scan_x'
    # The front peak must match the true focus around Y=0, not the off-focus textured region.
    assert abs(search.peaks['front']['position']) < .05
    assert search.grade == 'pass'


def test_replay_autobase5_trace_picks_focus_axis_and_passes_round3_verify():
    trace_path = Path('/home/shuow/nest-clear-field/20261130_autobase5/auto_trace.csv')
    if not trace_path.is_file():
        pytest.skip(f'现场回放日志不存在：{trace_path}')
    with trace_path.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))

    def to_sample(row):
        xyz = (float(row['actual_x']), float(row['actual_y']), float(row['actual_z']))
        return Sample(xyz, {
            'front': {
                'uv': [float(row['front_u']), float(row['front_v'])],
                'edge': float(row['front_edge']),
                'focus': float(row['front_focus']),
                'size': [1920, 1080],
                'identified_frames': int(row['front_identified_frames']),
                'measured_frames': int(row['front_measured_frames']),
                'reasons': [],
            },
            'side': {
                'uv': [float(row['side_u']), float(row['side_v'])],
                'edge': float(row['side_edge']),
                'focus': float(row['side_focus']),
                'size': [1920, 1080],
                'identified_frames': int(row['side_identified_frames']),
                'measured_frames': int(row['side_measured_frames']),
                'reasons': [],
            },
        })

    def fit_stage(stage, rnd, view_name, axis_col, metric_fn):
        pts = [(float(r[axis_col]), metric_fn(r)) for r in rows if r['stage'] == stage and r['round'] == str(rnd)]
        peak, direction = fit_peak(pts, 5)
        assert peak is not None and direction == 0
        return {**peak, 'round': rnd, 'stage': stage, 'axis': 'y' if stage == 'scan_y' else 'x', 'attempt': 1}

    # Verify edge-inverse at scan_x start does not exceed scan_y peak.
    r1_edge_peak = fit_stage('scan_y', 1, 'front', 'actual_y', lambda r: 1.0 / float(r['front_edge']))
    scan_x_start_inv_edges = [
        1.0 / float(r['front_edge'])
        for r in rows if r['stage'] == 'scan_x' and r['round'] == '1' and float(r['actual_x']) < -12.05
    ]
    assert max(scan_x_start_inv_edges) < r1_edge_peak['value']

    # Replay round 1 & round 2 peaks (each camera strictly from its focus_axis scan) + round 3 verify row (step 122).
    cfg = AutoBaselineConfig(ref_cone_guard='off')
    search = AutoSearch(cfg, ((-30, 30), (200, 250), (-50, 0)), LEGACY_STATION_MM_PER_PX)
    search.round = 1
    search.peaks['front'] = fit_stage('scan_y', 1, 'front', 'actual_y', lambda r: float(r['front_focus']))
    search.peaks['side'] = fit_stage('scan_x', 1, 'side', 'actual_x', lambda r: float(r['side_focus']))
    # Front scan_x spurious peak (~184) must never affect front reference peak.
    assert search.peaks['front']['value'] < 150.0

    search.round = 2
    search.peaks['front'] = fit_stage('scan_y', 2, 'front', 'actual_y', lambda r: float(r['front_focus']))
    search.peaks['side'] = fit_stage('scan_x', 2, 'side', 'actual_x', lambda r: float(r['side_focus']))
    assert search.peaks['front']['value'] < 160.0

    # Field trace row 122 (round=3, stage=verify in CSV) had front=164.12, side=155.50.
    verify_step_122 = to_sample(next(r for r in rows if r['step'] == '122'))
    verify_r2 = search.evaluate_verify(verify_step_122, 'verify', cfg.pass_ratio)
    assert verify_r2['accepted'] is True
    assert verify_r2['views']['front']['scan']['stage'] == 'scan_y'
    assert verify_r2['views']['side']['scan']['stage'] == 'scan_x'
    assert verify_r2['views']['front']['ratio'] >= cfg.pass_ratio
    assert verify_r2['views']['side']['ratio'] >= cfg.pass_ratio

    # Also verify against round 3 scan_y peak (~164.6): 164.12 / 164.60 ≈ 0.997 >= 0.90.
    search.round = 3
    search.peaks['front'] = fit_stage('scan_y', 3, 'front', 'actual_y', lambda r: float(r['front_focus']))
    verify_r3 = search.evaluate_verify(verify_step_122, 'verify', cfg.pass_ratio)
    assert verify_r3['accepted'] is True
    assert verify_r3['views']['front']['ratio'] == pytest.approx(164.12 / 164.60, abs=0.005)
    assert verify_r3['views']['side']['ratio'] >= cfg.pass_ratio


def test_replay_autobase8_passes_at_round1_verify():
    """T115 现场回放：20261130_autobase8 第 1 轮验证（step 40）两路 ≥ 90% 立即判合格结束，不进第 2 轮。"""
    trace_path = Path('/home/shuow/nest-clear-field/20261130_autobase8/auto_trace.csv')
    if not trace_path.is_file():
        pytest.skip(f'现场回放日志不存在：{trace_path}')
    with trace_path.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))

    def to_sample(row):
        xyz = (float(row['actual_x']), float(row['actual_y']), float(row['actual_z']))
        return Sample(xyz, {
            'front': {
                'uv': [float(row['front_u']), float(row['front_v'])],
                'edge': float(row['front_edge']),
                'focus': float(row['front_focus']),
                'size': [1920, 1080],
                'identified_frames': int(row['front_identified_frames']),
                'measured_frames': int(row['front_measured_frames']),
                'reasons': [],
            },
            'side': {
                'uv': [float(row['side_u']), float(row['side_v'])],
                'edge': float(row['side_edge']),
                'focus': float(row['side_focus']),
                'size': [1920, 1080],
                'identified_frames': int(row['side_identified_frames']),
                'measured_frames': int(row['side_measured_frames']),
                'reasons': [],
            },
        })

    # 跳过仅在 ref_cone_guard='required' 模式下执行的标准尖雅可比横向探测（step 3/4/5）。
    replay_rows = [r for r in rows if int(r['step']) in (1, 2) or 6 <= int(r['step']) <= 40]
    cfg = AutoBaselineConfig(ref_cone_guard='off')
    search = AutoSearch(cfg, ((-30, 30), (200, 250), (-50, 0)), LEGACY_STATION_MM_PER_PX)
    target = None
    for row in replay_rows:
        target = search.step(to_sample(row))
        if row['step'] == '40':
            break

    # 第 1 轮验证（step 40）两路比值均 ≥ 0.90 且边缘宽度合格，立即进入三轴雅可比探测。
    assert search.stage == 'jacobian'
    assert len(search.rounds) == 1
    r1 = search.rounds[0]
    assert r1['passed'] is True
    assert r1['verify_reason'] == '合格→结束'
    assert r1['ratios']['front'] >= cfg.pass_ratio
    assert r1['ratios']['side'] >= cfg.pass_ratio
    assert search.last_verify['passed'] is True
    assert search.last_verify['reason'] == '合格→结束'
    # 实测景深宽度（FWHM）已从第 1 轮拟合抛物线估计，后续轮细扫半宽满足 ≥ 0.75×FWHM。
    assert search.dof_widths['front'] > 1.0
    assert search.dof_widths['side'] > 1.0
    assert search.fine_scan_half_mm('side') >= 0.75 * search.dof_widths['side'] - 1e-9

    # 从现场验证点续跑，仿真补全三轴采样与回位。
    best_sample = to_sample(replay_rows[-1])
    matrices = {'front': np.array([[-79, 3, 0], [0, 0, search.vertical_slopes['front']]]),
                'side': np.array([[2, -74, 0], [0, 0, search.vertical_slopes['side']]])}
    while target is not None:
        delta = np.subtract(target, best_sample.xyz)
        views = {name: {**view, 'uv': (view['uv'] + matrices[name] @ delta).tolist()}
                 for name, view in best_sample.views.items()}
        target = search.step(Sample(target, views))
    assert search.stage == 'wait_confirm'
    assert search.grade == 'pass'
    assert set(search.jacobian) == set(VIEWS)


def test_round2_flat_top_reuses_previous_peak_and_logs(caplog):
    """T115 合成：第 2 轮细扫处于平顶区找不到峰时不判失败，沿用上一轮峰继续验证，且细扫半宽 ≥ 0.75×FWHM。"""
    caplog.set_level('INFO', logger='nest_clear.baseline.auto_search')
    model = FocusPlanes(15)
    # 强制第 1 轮验证不通过（angle=15），且第 2 轮 scan_x 返回平顶噪声曲线（无明显峰）
    flat_values = [154.45, 159.0, 163.82, 159.82, 164.45, 165.64, 171.36, 169.54,
                   167.09, 160.43, 174.91, 169.82, 175.45, 167.54, 164.18, 151.91, 155.91]
    flat_idx = {'n': 0}

    def sample(search, xyz):
        s = model.sample(xyz)
        if search.round == 2 and search.stage == 'scan_x':
            val = flat_values[flat_idx['n'] % len(flat_values)]
            flat_idx['n'] += 1
            # 交替振荡/平顶：fit_peak 返回 (None, 0)
            s.views['side']['focus'] = 1.0 + (0.002 if flat_idx['n'] % 2 == 0 else -0.002)
        return s

    search = drive_search(model, config=SIM_CONFIG, sample=sample)
    assert search.grade == 'pass'
    assert len(search.rounds) == 2
    assert '不合格→下一轮' in search.rounds[0]['verify_reason']
    assert search.rounds[1]['passed'] is True
    assert search.rounds[1]['verify_reason'] == '合格→结束'
    r2_side_scans = [sc for sc in search.scans if sc['round'] == 2 and sc['view'] == 'side']
    assert r2_side_scans
    r2_side = r2_side_scans[-1]
    assert r2_side.get('flat_top') is True
    assert '平顶，沿用上一轮峰' in r2_side.get('note', '')
    assert search.peaks['side']['round'] == 1
    # 细扫半宽不得小于 0.75×第 1 轮拟合半高宽
    assert search.fine_scan_half_mm('side') >= 0.75 * search.dof_widths['side'] - 1e-9
    # 日志包含“平顶，沿用上一轮峰”
    assert any('平顶，沿用上一轮峰' in rec.getMessage() for rec in caplog.records)

    # 无法估计景深宽度时，细扫半宽兜底 1.0mm
    fresh = AutoSearch(SIM_CONFIG, TRAVEL)
    assert fresh.fine_scan_half_mm('front') == pytest.approx(1.0)
    assert fresh.fine_scan_half_mm('side') == pytest.approx(1.0)


def test_round1_no_peak_still_fails_with_131():
    """T115 合成：只有第 1 轮（大范围扫描）找不到可拟合峰时仍报 AutoBaselineFailed（PLC 回 131）。"""
    model = FocusPlanes(0)
    idx = {'n': 0}

    def sample(search, xyz):
        s = model.sample(xyz)
        if search.round == 1 and search.stage == 'scan_x':
            idx['n'] += 1
            s.views['side']['focus'] = 1.0 + (0.002 if idx['n'] % 2 == 0 else -0.002)
        return s

    with pytest.raises(AutoBaselineFailed, match='侧面找不到可拟合的清晰度峰'):
        drive_search(model, start=(0, 0, 0), config=SIM_CONFIG, sample=sample)
