"""标定关键帧的通道、批次、结论筛选和图像所有权。"""

from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from statistics import median
from threading import current_thread
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.camcal.session import Step
from nest_clear.config import load_config
from nest_clear.flow.calibration import ConfirmCalibration, DetectTips
from nest_clear.flow.camera_calibration import finish as finish_camcal
from nest_clear.flow.modes import Mode
from nest_clear.flow.tool_offset import ToolOffset
from nest_clear.pickaccuracy.layout import v6_paper_targets
from nest_clear.record.events import EventRecorder
from nest_clear.record.images import ImageArchive
from nest_clear.tooloffset.cone_depth import ConeFocusScanSession
from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsResult
from nest_clear.tooloffset.triangulation import TriangulationResult, project_point
from nest_clear.tooloffset.triangulation_card import render_triangulation_card
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.click import ClickResult
from nest_clear.vision.geometry import Calibration
from nest_clear.workers.calib_camera import CaptureImages
from nest_clear.workers.camcal import CamcalWorker
from nest_clear.workers.tooloffset import ToolOffsetWorker

import test_auto_baseline as auto
from test_auto_baseline import plc_loop
from test_baseline_ui_session import cmd, rig as baseline_rig, wait
from test_t124_cone_depth_mode import _synth_cone_roi_image
from test_t148_pickacc_sheet_ids import render_targets
from test_tip_click_async_flow import PreciseDetector
from test_tooltip_change import Board
import test_tooloffset_triangulation as tri
from test_tooloffset_triangulation import run_90


@dataclass
class Frame:
    camera: str
    image: np.ndarray
    title: str
    batch: str
    digest: bytes
    thread: str
    final: bool


class Recorder:
    def __init__(self):
        self.frames = []

    def publish(self, camera, image, *, title, batch_id=None, position=None, final=False):
        image = image() if callable(image) else image
        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
        assert batch_id and title
        self.frames.append(Frame(camera, image, title, batch_id, sha256(image.tobytes()).digest(),
                                 current_thread().name, final))

    def verify_unchanged(self):
        assert all(sha256(frame.image.tobytes()).digest() == frame.digest for frame in self.frames)


@pytest.fixture
def publisher():
    out = Recorder()
    yield out
    out.verify_unchanged()


@pytest.fixture
def worker():
    tooloffset = ToolOffsetWorker()
    yield tooloffset
    assert tooloffset.close()['failed'] == 0


@pytest.fixture
def ctx(tmp_path, publisher):
    return SimpleNamespace(events=EventRecorder(tmp_path), config=load_config('config/nest_clear.yaml'),
                           publisher=publisher)


def check_pair(frames, text, *, views=True):
    assert [frame.camera for frame in frames] == ['cam1', 'cam2']
    assert frames[0].batch == frames[1].batch
    assert all(text in frame.title for frame in frames)
    if views:
        assert '正面' in frames[0].title and '侧面' in frames[1].title
    return frames[0].batch


def wire_batch_publisher(monkeypatch, module, publisher):
    original = module.build_batch

    def build(*args, **kwargs):
        return original(*args, publisher=publisher, **kwargs)

    monkeypatch.setattr(module, 'build_batch', build)


@pytest.mark.parametrize('failed', [False, True])
def test_triangulation_rings_and_terminal_card(run_90, monkeypatch, publisher, failed):
    wire_batch_publisher(monkeypatch, tri, publisher)
    cal, _ = tri._oblique_calibration()
    cal = type(cal)(np.array([[1162.5, 0, 505.], [0, 1163.75, 377.5], [0, 0, 1.]]),
                    cal.distortion, cal.rotation, cal.translation, 0.)
    plc = tri._SimPLC()
    plc.actual = (162., 70., 122.)
    tip = (92., 30., 12.)
    cam = tri._SimMainCamera(plc, cal, tip, (1006, 759))

    def detect(_):
        return RefTipTopRingsResult(
            point_uv=None if failed else project_point(tip, plc.actual, cal),
            focused=not failed, quality=.82, extrap_rms_px=.12, diagnostic='同心纹不足' if failed else '',
        )

    monkeypatch.setattr(ToolOffsetWorker, '_make_ref_tip_top_detector',
                        staticmethod(lambda config: SimpleNamespace(detect=detect)))
    with run_90(plc, cam, cal, backend='rings', approx_tip_z_mm=12.) as (request, board):
        for task in range(1, 9):
            func, coords = request(task, 90)
            if func in (91, 99):
                break
            assert func == 90
            assert all(frame.camera == 'cam1' for frame in publisher.frames)
            plc.actual = tuple(coords['scan_xyz'])
        assert func == (99 if failed else 91)
        wait(lambda: any(frame.camera == 'cam2' for frame in publisher.frames))
        *views, card = publisher.frames
        assert len(views) > 1
        assert all(view.camera == 'cam1' and '三角法 视角' in view.title for view in views)
        if failed:
            assert any('重拍' in view.title for view in views)
        assert card.camera == 'cam2'
        assert ('失败' if failed else '成功') in card.title
        assert {frame.batch for frame in publisher.frames} == {card.batch}
        assert all(frame.thread.startswith('tooloffset-io') for frame in views)
        assert card.final is failed
        if not failed:
            assert card.thread.startswith('tooloffset-io')
        assert card.image.shape == (960, 1280, 3)


def capture_pair(frame):
    images = CaptureImages()
    for view in ('front', 'side'):
        images.frames[view] = [frame]
        images[view] = frame
    return images


def test_tool_alignment_rounds_and_hold(ctx, worker, publisher, monkeypatch):
    from nest_clear.tooloffset import ref_tip_side

    tool_points = {'front': (100., 94.), 'side': (98., 95.)}
    ref_points = {'front': (99., 180.), 'side': (100., 180.)}
    measured = dict(ok=True, reason='', tool_points=tool_points, ref_points=ref_points, ref_reps={},
                    tool_measurement={}, ref_measurement={})
    monkeypatch.setattr(ref_tip_side, 'measure_dual_tips', lambda *args, **kwargs: measured)
    keep = dict(values=dict(tip_uv=(99., 94.), delta_mm=0., gap_mm=1.), until=1.e10)
    monkeypatch.setattr('nest_clear.baseline.tip_display.TipDisplay.observe', lambda *a, **k: keep)

    decisions = iter([dict(status='move', phase='probing', probe_step=1),
                      dict(status='move', phase='probing', kind='lift', probe_step=4),
                      dict(status='move', phase='aligning', align_iteration=3),
                      dict(status='converged', align_iteration=3), dict(status='failed')])
    align = SimpleNamespace(jacobians={}, probe_index=1, align_iteration=3, scales_um_per_px=None,
                            step=lambda *a: next(decisions))
    frame = np.full((240, 320), 160, np.uint8)
    batches = []
    for shot, title in enumerate(('测姿 第1轮', '抬 Z 再识别', '对准 第3轮', '收敛', '失败'), 1):
        result = worker.execute(dict(operation='align_step', images=capture_pair(frame), actual=(0., 0., -3.),
                                     context=ctx, session={'directory': 'align', 'tool': 1}, step_index=shot,
                                     align_session=align, task_id=shot))
        assert result['ok']
        batches.append(check_pair(publisher.frames[-2:], title))
    assert len(set(batches)) == 5
    assert len(publisher.frames) == 10
    assert np.all(frame == 160)


@pytest.mark.parametrize('failure', [False, True])
def test_cone_depth_focus_only_final_peak_pair(ctx, worker, publisher, monkeypatch, failure):
    if not failure:
        ctx.events = EventRecorder(ctx.events.directory, run=True)
    from nest_clear.tooloffset import cone_depth

    uv = (180., 180.)
    detected = RefTipTopRingsResult(point_uv=uv, focused=True, quality=.9, extrap_rms_px=.10)
    monkeypatch.setattr(worker, '_make_ref_tip_top_detector',
                        lambda cfg: SimpleNamespace(detect=lambda image: detected))
    monkeypatch.setattr(worker, '_track_cone_tip', lambda *a, **k: uv)
    scale = ConeFocusScanSession(ctx.config.tool_offset['cone_depth'])
    session = {'directory': 'cone', 'tool': 2, 'cone_focus_session': scale}
    node = ToolOffset(ctx)
    image = _synth_cone_roi_image(-18., -18., size=360, center=uv)
    worker.execute(dict(operation='triangulate_shot', subdir='conedepth', frames=[image]*5, shot_index=1,
                        attempt=1, context=ctx, session=session, task_id=1))
    worker.flush_io()
    initial, = publisher.frames
    assert initial.camera == 'cam1' and '首轮找锥' in initial.title

    z_steps = [-18.2, -18., -17.8]
    measure = cone_depth.measure_cone_focus_frames
    for index, z in enumerate(z_steps, 1):
        # For the failure case, the measured maximum differs from the last shot.
        monkeypatch.setattr(cone_depth, 'measure_cone_focus_frames',
                            lambda *a, **k: {**measure(*a, **k), 'tenengrad': 2. - abs(z + 18.)})
        frame = _synth_cone_roi_image(z, -18., size=360, center=uv)
        worker.execute(dict(operation='cone_focus_shot', frames=[frame], center_uv=uv, z_actual=z,
                            step_index=index, context=ctx, session=session, task_id=index+1))
        node._publish_cone_curve(session)
        assert worker.flush_io()['failed'] == 0
        assert publisher.frames == [initial]

    session['z_cone_cam'] = None if failure else -17.96
    node._publish_cone_curve(session, filename='focus_curve.png', focus_failure='拟合失败' if failure else None)
    assert worker.flush_io()['failed'] == 0 and publisher.frames == [initial]
    node._push_cone_focus_result(session)
    worker.flush_io()
    focus = publisher.frames[1:]
    assert check_pair(focus, '清晰度扫描' + ('失败' if failure else '完成'), views=False) != initial.batch
    assert ('最高实测帧' if failure else '峰位帧') in focus[0].title
    assert 'Z=-18.000' in focus[0].title and '曲线' in focus[1].title
    assert 'focus_push_frames' not in session
    node._publish_cone_curve(session, filename='focus_curve.png', focus_failure='曝光恢复失败')
    node._push_cone_focus_result(session)
    worker.flush_io()
    assert len(publisher.frames) == 3


def test_cone_depth_approach_pairs_and_main_curve(ctx, worker, publisher, monkeypatch):
    def reports(point):
        return {}, {'views': {view: {'median_uv': point} for view in ('front', 'side')}}

    monkeypatch.setattr('nest_clear.baseline.runout.measure_station_tip_frames',
                        lambda *a, **k: reports((100., 85.)))
    monkeypatch.setattr('nest_clear.tooloffset.ref_tip_side.measure_ref_tip_frames',
                        lambda *a, **k: reports((100., 160.)))

    def step(*args, **kwargs):
        approach.steps.append({})
        return {'status': 'move' if len(approach.steps) == 1 else 'done'}

    approach = SimpleNamespace(jacobians={}, scales_um_per_px=None, stops=[], steps=[], step=step)
    session = {'directory': 'cone', 'tool': 1, 'cone_approach_session': approach}
    frame = np.full((220, 280), 150, np.uint8)
    for index in (1, 2):
        worker.execute(dict(operation='cone_approach_step', images=capture_pair(frame), actual=(0., 0., -3.),
                            context=ctx, session=session, step_index=index, approach_session=approach, task_id=index))
    first = check_pair(publisher.frames[:2], '逼近第1步')
    second = check_pair(publisher.frames[2:4], '逼近第2步 完成')
    assert first != second
    node = ToolOffset(ctx)
    node._publish_cone_curve(session)
    assert len(publisher.frames) == 4
    node._publish_cone_curve(session, filename='approach_fit.png')
    node._publish_cone_curve({**session, 'directory': 'failed-cone'}, filename='approach_fit.png',
                             approach_failure='间隙不足')
    assert [frame.camera for frame in publisher.frames[4:]] == ['main', 'main']
    assert ['逼近外推完成', '逼近外推失败'] == [frame.title.split()[-1] for frame in publisher.frames[4:]]


def test_manual_baseline_preview_and_operator_outcomes(baseline_rig, publisher, worker):
    session, camera, *_ = baseline_rig
    session.publisher = publisher
    session.events.submit_tooloffset_image = worker.submit_display
    # Observe the live loop before issuing an operation.
    initial = session.events.directory / 'live' / 'baseline_front.jpg'
    wait(initial.is_file)
    modified = initial.stat().st_mtime_ns
    wait(lambda: initial.stat().st_mtime_ns > modified)
    assert publisher.frames == []

    cmd(session, 'baseline_measure', 'success')
    wait(lambda: len(publisher.frames) == 2)
    first = check_pair(publisher.frames[:2], '测量成功')
    session.click = lambda image, point, title: ClickResult((320., 238.), 'manual', 8., .01)
    session.submit('baseline_manual', {}, 20)
    wait(lambda: len(publisher.frames) == 4)
    second = check_pair(publisher.frames[2:4], '人工点选成功')
    camera.blur = True
    cmd(session, 'baseline_measure', 'fail')
    wait(lambda: len(publisher.frames) == 6)
    third = check_pair(publisher.frames[4:], '测量失败')
    assert len({first, second, third}) == 3


@pytest.mark.parametrize('passed', [True, False])
def test_auto_baseline_only_stage_results(request, monkeypatch, publisher, passed):
    wire_batch_publisher(monkeypatch, auto, publisher)
    loop = request.getfixturevalue('plc_loop')
    send, _, camera, _, _, _ = loop
    point = auto.run_plc_search(loop, 1)
    prepare = check_pair(publisher.frames[:2], '准备完成')
    best = check_pair(publisher.frames[2:], '最佳点确定')
    assert prepare != best
    assert len(camera.frame_counts) > 3
    camera.shift = 0. if passed else 2.1
    assert send(130, point) == (130 if passed else 131)
    final = check_pair(publisher.frames[4:], '130 最终复测' + ('通过' if passed else '不通过'))
    assert final not in (prepare, best)


def test_auto_baseline_failed_prepare_has_pair(request, monkeypatch, publisher):
    wire_batch_publisher(monkeypatch, auto, publisher)
    loop = request.getfixturevalue('plc_loop')
    send, _, camera, _, _, _ = loop
    monkeypatch.setattr(camera.model, 'sample', partial(camera.model.sample, missing=True))
    assert send(100, auto.START) == 131
    check_pair(publisher.frames, '建立失败')
    assert all(np.any(frame.image[..., 2] != frame.image[..., 0]) for frame in publisher.frames)


def test_tooltip_detection_and_manual_revision(ctx, publisher, monkeypatch):
    from nest_clear.tooltip import overlay

    originals = []
    render = overlay.render_tooltip

    def track_render(*args, **kwargs):
        result = render(*args, **kwargs)
        originals.append(result)
        return result

    monkeypatch.setattr(overlay, 'render_tooltip', track_render)
    monkeypatch.setattr('nest_clear.baseline.runout.make_tip_detector', lambda cfg: PreciseDetector(False))
    monkeypatch.setattr(
        'nest_clear.tooloffset.ref_tip_side.measure_ref_tip_frames',
        lambda *args, **kwargs: ({}, {'views': {v: {'median_uv': [20., 74.]} for v in ('front', 'side')},
                                      'rejected': False, 'reason': ''}),
    )
    archive = ctx.events.archive = ImageArchive(ctx.events, False, 'jpg', 95, 30)
    image = np.full((100, 120), 180, np.uint8)
    images = capture_pair(image)
    for frames in images.frames.values():
        frames.extend([image] * 4)
    views = [ViewCalib('front', (5., 5.), ((74, 0, 0), (0, 0, 74))),
             ViewCalib('side', (5., 5.), ((0, 74, 0), (0, 0, 74)))]
    session = dict(tool=1, images=[dict(raw={}, overlay={}, iteration=1)], rounds=[], task_ids=[3],
                   start_time=ctx.events.clock().isoformat(), probing=True)
    bb = Board(task_id=3, request_func=100, plc_tool_id=2, tooltip_session=session,
               tooltip_images=images, tooltip_baseline=ToolTipBaseline('tool1', (0, 0, 0), views))
    try:
        for view in ('front', 'side'):
            archive.calibration(image, 1, 3, 1, view)
        assert publisher.frames == []
        detect = DetectTips(ctx)
        detect._blackboard = bb
        detect.perform()
        first = check_pair(publisher.frames, '第1轮 测姿通过')
        confirm = ConfirmCalibration(ctx)
        confirm._blackboard = bb
        confirm.process = SimpleNamespace(join=lambda **kw: None)
        clicks = {v: ClickResult((7., 8.), 'manual', 8., .5) for v in ('front', 'side')}
        confirm.connection = SimpleNamespace(poll=lambda: True, recv=lambda: clicks, close=lambda: None)
        monkeypatch.setattr(confirm, 'prepare', lambda: None)
        confirm.on_running()
        revised = check_pair(publisher.frames[2:], '第1轮 人工修订')
        assert revised != first
        assert all(a is b.image for a, b in zip(originals, publisher.frames, strict=True))
    finally:
        archive.close()


@pytest.mark.parametrize('terminal', ['done', 'fail', 'reject'])
def test_camcal_overlay_titles_and_timeout(ctx, publisher, terminal):
    class Engine:
        plan = [(1., 2., 3.)] * (2 if terminal == 'reject' else 1)
        calls = 0

        def add(self, image, xyz):
            self.calls += 1
            annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cv2.circle(annotated, (10, 10), 4, (0, 255, 0), 1)
            return Step('move' if self.calls == 1 else 'fail' if terminal == 'reject' else terminal,
                        overlay=annotated, detail={})

    session = {'directory': 'corners', 'target': (1., 2., 3.), 'engine': Engine(), 'shots': 0,
               'start_time': 'now'}
    image = np.full((48, 64), 190, np.uint8)
    worker = CamcalWorker()
    for shot in (1, 2, 3):
        session['timed_out'] = shot == 3
        result = worker.execute(dict(context=ctx, session=session, captured=image, actual=session['target'], task_id=shot))
        assert (result['step'].overlay is None) == (shot != 3)
    assert len(publisher.frames) == 1
    board = Board(camcal_session=session, mode=Mode.CAMERA_CALIBRATING, task_id=2)
    finish_camcal(ctx, board, "done" if terminal == "done" else "failed")
    first, final = publisher.frames
    assert not first.final and final.final
    assert first.camera == final.camera == 'main'
    assert first.batch != final.batch and '第1张 通过' in first.title
    expected = {'done': '求解完成', 'fail': '求解失败', 'reject': '剔除'}
    assert f'第2张 {expected[terminal]}' in final.title


def test_pickacc_overview_current_and_missing_pair(ctx, worker, publisher):
    targets = v6_paper_targets()
    image = render_targets({32: targets[32]}, cv2.aruco.DICT_4X4_50)
    h, w = image.shape
    K = np.array([[2000., 0., w/2], [0., 2000., h/2], [0., 0., 1.]])
    ctx.calibration = Calibration(K, np.zeros(5), np.eye(3), np.zeros(3), 100.)
    session = dict(kind='pickacc', sheet='v6', shots=0, tool=2, engine=SimpleNamespace(current=None),
                   directory='pick')
    session['engine'].cal = ctx.calibration
    session['engine'].fine_half = 4.
    batches = []
    for shot, current in enumerate((None, 32, 41), 1):
        session['engine'].current = current
        worker.execute(dict(context=ctx, session=session, captured=image, task_id=shot, pose=(0., 0., 0.)))
        worker.flush_io()
        pair = publisher.frames[-2:]
        batches.append(check_pair(pair, f'工具2 挑取精度 第{shot}拍', views=False))
        assert pair[0].image.shape == (h, w, 3) and pair[1].image.shape[1] == 480
        assert np.any(np.all(pair[0].image == (255, 150, 0), axis=2))
    assert len(set(batches)) == 3
    assert '总览' in publisher.frames[1].title and 'T32' in publisher.frames[3].title
    assert '未识别靶标' in publisher.frames[5].title


def card_examples():
    views = [dict(index=1, pose=(162., 70., 122.), ok=True, quality=.942,
                  frames=[{'outlier': False}] * 5 + [{'outlier': True}]),
             dict(index=2, pose=(172., 70., 122.), ok=True, quality=.883,
                  attempts=[{'reason': '同心纹识别不足'}, {}]),
             dict(index=3, pose=(162., 80., 122.), ok=False, quality=.240, reason='标定尖在画面中央范围外'),
             dict(index=4, pose=(162., 60., 122.), ok=True, quality=.821)]
    result = TriangulationResult(
        tip_xyz_mm=(92.013, 30.211, 12.147), target_xy_mm=(92.013, 30.211),
        ray_residuals_mm=[.018, .026, .021], max_residual_mm=.026, rms_residual_mm=.022,
        reproj_errors_px=[.16, .21, .18], max_angle_rad=.21, max_baseline_ratio=.31,
        depths_mm=[110., 111., 110.], ok=True, xy_loo_max_mm=.031,
    )
    return views, result


@pytest.mark.parametrize('failed', [False, True])
def test_card_dimensions_and_render_time(failed, capsys):
    views, result = card_examples()
    args = (1, views[:3], None) if failed else (1, views, result)
    kwargs = {'failure': '有效视角不足，无法求出锥尖三维坐标'} if failed else {}
    image = render_triangulation_card(*args, **kwargs)
    assert image.shape == (960, 1280, 3) and image.dtype == np.uint8
    assert np.unique(image.reshape(-1, 3)[::97], axis=0).shape[0] > 10
    durations = []
    for _ in range(15):
        start = perf_counter()
        render_triangulation_card(*args, **kwargs)
        durations.append((perf_counter() - start) * 1000)
    with capsys.disabled():
        print(f'\n三角法结果卡 {"失败" if failed else "成功"} 热渲染 p50 {median(durations):.2f} ms，最大 {max(durations):.2f} ms')
