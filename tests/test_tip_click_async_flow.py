"""真实行为树、内存 PLC 与监督器心跳共同验证点击等待不阻塞。"""
from dataclasses import replace
import time
import multiprocessing
from functools import partial
from types import SimpleNamespace

import numpy as np
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker.clock import BTClock
from autoweaver.worker import AsyncRequestWorker

from calibration_fixtures import seed_offset, with_chain, write_camera
from nest_clear.config import load_config
from nest_clear.flow.batch import build_batch
from nest_clear.flow.context import RequestTracker
from nest_clear.record.events import EventRecorder
from nest_clear.supervisor.runner import Supervisor
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.click import ClickResult
from nest_clear.tooltip.store import save_baseline
from nest_clear.vision.geometry import Calibration
from nest_clear.workers.calib_camera import CaptureImages


def delayed_click(connection, images, points, tool, *, click_started, click_release):
    """子进程模拟打开窗口后操作员两秒才点击。"""
    click_started.set()
    if not click_release.wait(10):
        return
    connection.send({name: ClickResult((0., 0.), 'manual', 8., 2.) for name in ('front', 'side')})
    connection.close()


class MemoryPLC(AsyncRequestWorker):
    name = 'plc'
    def __init__(self):
        super().__init__()
        self.request = (1, 100, 2)
        self.replies = {}
        self.heartbeats = []
    def execute(self, payload):
        op = payload['operation']
        if op == 'request': return (*self.request, None)
        if op == 'actual': return (0., 0., 0.)
        if op == 'reply':
            self.replies[payload['task_id']] = payload['func']
            return None
        raise AssertionError(op)
    def read(self, key):
        return 0
    def write(self, key, value):
        if key == 'heartbeat': self.heartbeats.append((time.monotonic(), value))


class Camera(AsyncRequestWorker):
    name = 'calib_camera'
    def execute(self, payload):
        images = CaptureImages()
        for name in ('front', 'side'):
            images.frames[name] = [np.zeros((20, 20), np.uint8) for _ in range(payload['frames_per_view'])]
            images[name] = images.frames[name][0]
        return images


class PreciseDetector:
    max_edge_width_px = 6
    def __init__(self, missing):
        self.missing = missing

    def detect(self, image):
        return SimpleNamespace(point_uv=None if self.missing else (5., 0.),
                               focused=not self.missing, edge_width_px=1., width_px=10.,
                               coarse=False, axis_rms_px=.1, diagnostic='')


def test_delayed_click_does_not_block_ticks_or_heartbeat(tmp_path, monkeypatch, caplog):
    context = multiprocessing.get_context("spawn")
    click_started = context.Event()
    click_release = context.Event()
    import nest_clear.flow.calibration as flow
    from nest_clear.tooloffset.commands import send
    monkeypatch.setattr(flow, '_click_process', partial(delayed_click, click_started=click_started, click_release=click_release))
    monkeypatch.setattr('nest_clear.baseline.runout.make_tip_detector', lambda cfg: PreciseDetector(False))
    monkeypatch.setattr(
        'nest_clear.tooloffset.ref_tip_side.measure_ref_tip_frames',
        lambda frames, cfg, **kwargs: ({}, {'views': {'front': {'median_uv': [0., 500.]}, 'side': {'median_uv': [0., 500.]}}, 'rejected': False, 'reason': ''}),
    )
    publish = flow.ConfirmCalibration.publish
    def auto_confirm(node, phase, message, **fields):
        publish(node, phase, message, **fields)
        if phase == 'in_range': send(node.ctx.events.directory, 'tooltip_confirm_result')
    monkeypatch.setattr(flow.ConfirmCalibration, 'publish', auto_confirm)
    observe = flow.DetectTips.perform
    def request_click(node):
        observe(node)
        send(node.ctx.events.directory, 'tooltip_click')
    monkeypatch.setattr(flow.DetectTips, 'perform', request_click)
    views = [ViewCalib('front', (0, 0), ((74, 0, 0), (0, 0, 74)), width_px=20.),
             ViewCalib('side', (0, 0), ((0, 74, 0), (0, 0, 74)))]
    save_baseline(with_chain(ToolTipBaseline('tool1', (0, 0, 0), views), 1), tmp_path / 'tool1_baseline.yaml', tool=1, source='test')
    cfg = load_config('config/nest_clear.yaml')
    for settings in cfg.tool_calibration.detection.values(): settings['method'] = 'silhouette'
    camera_path = write_camera(tmp_path / 'camera.yaml')
    seed_offset(tmp_path, camera_path, 1, cfg.tools[0])
    cfg = replace(cfg, record_directory=str(tmp_path / 'runs'),
                  vision=replace(cfg.vision, calibration=str(camera_path)),
                  tool_calibration=replace(cfg.tool_calibration, enabled=True, directory=str(tmp_path), unreliable_action='click', click_timeout_s=10))
    events = EventRecorder(tmp_path / 'runs', 'main')
    board, plc = WorldBoard(), MemoryPLC()
    clock = BTClock(board)
    for worker in (plc, Camera()): clock.attach_worker(worker)
    batch = build_batch(board, cfg, [(0., 0., 0.)], RequestTracker(0), events,
                        calibration=Calibration(np.eye(3), np.zeros(5), np.eye(3), np.zeros(3), 1))
    handle = clock.submit(batch)
    supervisor = Supervisor(cfg, plc)
    durations = []
    started = time.monotonic()
    try:
        while 1 not in plc.replies and time.monotonic() - started < 8:
            begin = time.monotonic()
            clock.tick_once()
            durations.append(time.monotonic() - begin)
            supervisor.tick()
            if click_started.is_set() and len(plc.heartbeats) >= 2 and len(durations) > 100:
                click_release.set()
            time.sleep(.005)
        assert plc.replies.get(1) == 111
        assert click_started.is_set() and click_release.is_set()
        assert len(plc.heartbeats) >= 2
        assert len(durations) > 100
        assert max(durations) < .3, f'最长 tick {max(durations):.3f}s'
        assert not [record for record in caplog.records if 'slow tick' in record.getMessage().lower() and '300' in record.getMessage()]
        assert handle.result is None
    finally:
        click_release.set()
        clock.shutdown()
