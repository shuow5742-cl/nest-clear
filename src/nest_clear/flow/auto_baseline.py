"""PLC 100/110/130 + 40905=3, with one sampled position per request."""

from collections import deque
from contextlib import contextmanager
import csv
from dataclasses import asdict, replace
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
from autoweaver.motion_policy.nodes.node import Status

from nest_clear.display.calibration import calibration_publisher, publish_pair, publish_result
from nest_clear.baseline.auto_capture import FocusCapture, archive_images, publish_images, publish_raw_images
from nest_clear.baseline.auto_search import AutoBaselineFailed, AutoSearch, Sample, VIEWS, _missing_tip_details, fit_peak
from nest_clear.baseline import ref_cone_guard
from nest_clear.tooloffset.ref_tip_side import station_ref_config
from nest_clear.baseline.tip_display import TipDisplay, display_frames, publish_hold_deadline
from nest_clear.baseline.session import (
    baseline_cone_uv, measure_baseline_cone_frames, persist_baseline, refresh_existing, station_scales_um_per_px,
)
from nest_clear.comm.position import DEFAULT_FINAL_CHECK_TOL_MM, check_final_position, format_settle_diagnostic
from nest_clear.guard import GuardError, diagnostic
from nest_clear.paths import live_image_file
from nest_clear.preview.control import close_previews_for
from nest_clear.tooltip import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.factory import detector_identity
from nest_clear.tooltip.jacobian_quality import check_station_jacobians
from nest_clear.tooltip.schema import ref_cone_fields
from nest_clear.tooltip.store import load_baseline
from nest_clear import calibration_chain
from .calibration import change_mode, view_settings
from .modes import Mode
from .sampling import DeviceSampling

logger = logging.getLogger(__name__)

CODES = (100, 110, 130)
STAGES = {'prepare': '准备', 'z_center': 'Z 居中', 'scan_y': '扫Y', 'scan_x': '扫X',
          'verify': '验证', 'jacobian': '测雅可比', 'wait_confirm': '等待 PLC 130 确认',
          'confirm': '130 原地复测', 'saved': '已保存', 'failed': '失败'}
TRACE_COLUMNS = ['task_id', 'stage', 'round', 'step', 'target_x', 'target_y', 'target_z',
                 'actual_x', 'actual_y', 'actual_z', 'wait_s', 'arrival', 'window', *(
                     f'{name}_{key}' for name in VIEWS for key in ('focus', 'edge', 'u', 'v', 'detected',
                                                                    'identified_frames', 'measured_frames', 'reason', 'frames')),
                 'front_gap_z_mm', 'side_gap_z_mm', 'front_axis_gap_mm', 'side_axis_gap_mm',
                 'front_gap_mode', 'side_gap_mode', 'gap_difference_mm', 'guard_decision',
                 'guard_target_z_mm', 'guard_predicted_mm', 'guard_reason', 'prepare_timings',
                 'joint_gap_mm', 'joint_residual_rms_px',
                 'guard_raw_min_mm', 'guard_margin_mm', 'guard_conservative_mm', 'guard_error_kind',
                 *(f'{name}_{key}' for name in VIEWS for key in ('peak', 'ratio', 'peak_scan')),
                 'verify_passed', 'verify_reason']


@contextmanager
def timed(timings, key):
    start = time.monotonic()
    try:
        yield
    finally:
        if timings is not None:
            timings[key] = timings.get(key, 0.) + time.monotonic() - start


def handles_auto(bb):
    mode = bb.read('mode')
    return mode == Mode.AUTO_BASELINE or (mode in (Mode.IDLE, Mode.BASELINE)
           and bb.read('request_func') in CODES and bb.read('plc_tool_id') == 3)


class AutoSession:
    def __init__(self, ctx, tool, task):
        self.ctx = ctx
        self.tool = tool
        self.started = time.monotonic()
        stamp = ctx.events.clock()
        self.key = f'{stamp:%H%M%S_%f}_tool{tool or 0}_task{task}'
        run = getattr(ctx.events, 'run_directory', None) or ctx.events.directory
        self.directory = Path(run) / 'baseline' / self.key
        tc = ctx.config.tool_calibration
        self.cfg = tc.auto_baseline
        self.cone_config = station_ref_config(ctx.config)
        visual = view_settings()
        self.mm_per_px = {name: scale / 1000 for name, scale in station_scales_um_per_px(visual).items()}
        align_cfg = ctx.config.tool_offset.get('align', {}) if isinstance(ctx.config.tool_offset, dict) else {}
        self.search = AutoSearch(
            self.cfg,
            None,
            self.mm_per_px,
            station_xy_half_mm=tc.station_xy_half_mm,
            station_z_max_mm=tc.station_z_max_mm,
            align_clearance_mm=float(align_cfg.get('align_clearance_mm', 2.0)),
        )
        self.capture = None
        self.abort_requested = False
        self.confirmation = None
        self.saved_path = None
        self.latest = None
        self.display = {name: TipDisplay(ctx.config.tool_calibration.tip_display) for name in VIEWS}
        self.holds = {}
        self.prepare_timings = {}

    def update_tip_display(self, sample, images):
        ratios = self.search.ratios(sample)
        for name in VIEWS:
            view = sample.views[name]
            values = {'tip_uv': view['uv'], 'edge': view['edge'], 'ratio': ratios[name]}
            frames = display_frames(view.get('frame_uvs', ()), getattr(images, 'capture_times', {}).get(name))
            self.holds[name] = self.display[name].observe(values, frames=frames or None)

    def event(self, event, **fields):
        self.directory.mkdir(parents=True, exist_ok=True)
        row = {'event': event, 'wall': self.ctx.events.clock().isoformat(), **fields}
        with (self.directory / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

    def load_guard_calibration(self):
        path = Path(self.ctx.config.tool_calibration.directory) / f'tool{self.tool}_baseline.yaml'
        if not path.is_file():
            return
        try:
            baseline = load_baseline(path)
            matrices = {v.name: v.jacobian for v in baseline.views if v.jacobian is not None}
            if (baseline.tool_name == f'tool{self.tool}' and not baseline.jacobian_pending
                    and baseline.jacobian_measured_at and set(matrices) == set(VIEWS)):
                quality = check_station_jacobians(matrices, self.mm_per_px)
                if not quality['passed']:
                    self.event('ref_cone_calibration', source=str(path), reason=quality['reason'])
                    return
                self.search.set_guard_jacobians(matrices)
                self.event('ref_cone_calibration', source=str(path))
        except (GuardError, ValueError) as exc:
            self.event('ref_cone_calibration', source=str(path), reason=str(exc))

    def timing_snapshot(self):
        timings = dict(self.prepare_timings)
        cameras = {}
        for name, values in timings.get('cameras', {}).items():
            camera = dict(values)
            first = camera.pop('first_image_mono', None)
            if first is not None:
                camera['first_image_s'] = first - self.started
            cameras[name] = camera
        timings['cameras'] = cameras
        if len(cameras) == len(VIEWS) and all('first_image_s' in camera for camera in cameras.values()):
            timings['first_pair_s'] = max(camera['first_image_s'] for camera in cameras.values())
        return timings

    def trace(self, task, stage, target, sample, arrival, *, decision='', reason='', round_no=None, verify_info=None):
        s = self.search
        row = [task, stage, s.round if round_no is None else round_no, s.moves, *(target or (None,) * 3), *sample.xyz,
               arrival['wait_s'], arrival['status'], json.dumps(arrival['window'])]
        for name in VIEWS:
            v = sample.views[name]
            row.extend([v['focus'], v['edge'], *(v['uv'] or (None, None)), v['uv'] is not None,
                        v['identified_frames'], v['measured_frames'], '；'.join(v['reasons']),
                        json.dumps(v.get('frames', []), ensure_ascii=False)])
        gap = sample.clearance
        if gap is not None:
            row.extend([gap.front.mm, gap.side.mm, gap.front.axis_gap_mm, gap.side.axis_gap_mm,
                        gap.front.mode, gap.side.mode, gap.difference_mm])
        else:
            row.extend([None] * 7)
        row.extend([decision, s.guard_target_z, s.guard_predicted_mm, reason,
                    json.dumps(self.timing_snapshot()) if stage == 'prepare' else None])
        row.extend([gap.joint_gap_mm, gap.joint_residual_rms_px] if gap else [None, None])
        ev = (gap.evaluation if gap is not None and gap.evaluation is not None else s.guard_evaluation)
        row.extend([
            ev.raw_min_gap_mm if ev is not None else None,
            ev.uncertainty_margin_mm if ev is not None else None,
            ev.conservative_gap_mm if ev is not None else None,
            s.guard_error_kind or ('疑似识别错误' if (ev is not None and ev.gross_error) else ''),
        ])
        if verify_info is not None:
            for name in VIEWS:
                vinfo = verify_info['views'][name]
                row.extend([vinfo['peak'], vinfo['ratio'], vinfo['scan_label']])
            row.extend([verify_info['passed'], verify_info['reason']])
        elif stage in ('verify', 'confirm'):
            ratios = s.ratios(sample)
            for name in VIEWS:
                peak = s.peaks.get(name)
                scan_label = f"{peak['stage']}#{peak['round']}" if peak is not None else None
                row.extend([peak['value'] if peak is not None else None, ratios[name], scan_label])
            row.extend([None, None])
        else:
            row.extend([None] * 8)
        path = self.directory / 'auto_trace.csv'
        new = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(TRACE_COLUMNS)
            writer.writerow(row)

    def state(self, phase=None, message='', *, active=True, **details):
        s = self.search
        phase = phase or s.stage
        stage = STAGES[phase]
        if phase in ('scan_x', 'scan_y', 'verify') and s.round:
            stage = f'第 {s.round} 轮 {stage}'
        best = s.best
        if not message and s.z_constraints:
            bound = s.z_constraints[-1]
            message = f'Z 受{bound["reason"]}限制，允许 Z {bound["allowed_z"]:.3f} mm'
        pending = s.jacobian_quality is not None and not s.jacobian_quality['passed']
        if pending and phase in ('wait_confirm', 'saved'):
            warning = f'雅可比待定（{s.jacobian_quality["reason"]}），换针时自动探测'
            message = '；'.join(filter(None, (warning, message)))
        current = self.latest if phase == 'failed' else best or self.latest
        scans = s.scans
        curves = {name: sorted(points) for name, points in s.curves.items()}
        active_axis = (scans[-1].get('axis') or ('y' if scans[-1]['view'] == 'front' else 'x')) if scans else None
        curve_peaks = {}
        for name, points in curves.items():
            if active_axis != s.focus_axis_name(name):
                continue
            fit, _ = fit_peak(points, self.cfg.fit_points)
            if fit and fit['value'] > 0:
                curve_peaks[name] = fit['position']
        peaks = {name: {'value': p['value'], 'position': p['position'], 'round': p['round'],
                        'stage': p['stage'], 'axis': p['axis']} for name, p in s.peaks.items()}
        outcome = 'failed' if phase == 'failed' else s.grade
        self.ctx.events.emit('auto_baseline_state', session=self.key, tool=self.tool, phase=phase, stage=stage,
                             message=message, active=active, outcome=outcome, saved=bool(self.saved_path),
                             abort_requested=self.abort_requested, steps=s.moves, rounds=s.round,
                             max_moves=self.cfg.max_moves, elapsed_s=round(time.monotonic()-self.started, 2),
                             p0=best.xyz if best else None, jacobian=bool(s.jacobian),
                             jacobian_pending=pending, jacobian_quality=s.jacobian_quality,
                             views=current.views if current else {}, ratios=s.ratios(current) if current else {},
                             peaks=peaks, curves=curves, scan_axis=active_axis.upper() if active_axis else None,
                             curve_peaks=curve_peaks, tip_holds=self.holds,
                             cone_clearance=self.latest.clearance.status()
                             if self.latest and self.latest.clearance else None, **details)

    def result(self, conclusion, reason=None):
        s = self.search
        best = s.best
        data = {'session': self.key, 'tool': self.tool, 'parameters': asdict(self.cfg),
                'initial_xyz': s.initial, 'z_probe': getattr(s, 'z_probe', None),
                'z_travel_mm': s.z_travel_mm, 'z_constraints': s.z_constraints, 'xy_origin': s.origin,
                'scans': s.scans, 'rounds': s.rounds, 'steps': s.moves, 'conclusion': conclusion,
                'failure_reason': reason, 'grade': s.grade, 'jacobian': s.jacobian,
                'jacobian_pending': s.jacobian_quality is not None and not s.jacobian_quality['passed'],
                'jacobian_quality': s.jacobian_quality,
                'elapsed_s': round(time.monotonic()-self.started, 2), 'confirmation': self.confirmation,
                'best': {'p0': best.xyz, 'views': best.views, 'ratios': s.ratios(best)} if best else None,
                'saved_path': self.saved_path}
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / 'auto_result.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(path)

    def request_abort(self):
        self.abort_requested = True
        self.state(message='已点击放弃，下一次 PLC 请求将回 131')


class AutoBaseline(DeviceSampling):
    def __init__(self, ctx):
        super().__init__('对刀基准自动建立')
        self.ctx = ctx
        self.call = None

    def reply(self, code, target=None, *, failure=False):
        bb = self._blackboard
        if target is not None:
            self.session.search.check_target(target)
        if self.preparing:
            try:
                self.session.event('prepare_timing', task_id=bb.read('task_id'),
                                   reply_code=code, reply_ready_s=time.monotonic() - self.session.started,
                                   **self.session.timing_snapshot())
            except OSError:
                logger.exception('记录准备阶段计时失败，继续应答 PLC')
        bb.write('reply_func', code, self.name)
        bb.write('reply_failure', bool(failure), self.name)
        bb.write('reply_coordinates', {f'calibration{self.session.tool}_xyz': target} if target is not None else {}, self.name)
        bb.write('reply_tool', self.session.tool, self.name)
        return Status.SUCCESS

    def finish(self):
        if self._blackboard.read('mode') == Mode.AUTO_BASELINE:
            change_mode(self._blackboard, self.ctx, Mode.IDLE, self.name)
        self._blackboard.write('auto_baseline_session', None, self.name)
        self.ctx.events.abort_auto_baseline = None

    def interrupted(self, reason):
        if self.session.saved_path:
            return
        try:
            self.session.result('interrupted', reason)
            self.session.state('failed', reason, active=False)
        finally:
            publish_result(self.ctx, f'工具{self.session.tool} 自动基准 中断：{reason}',
                           f'auto-baseline-{self.session.key}-interrupted', passed=False)
            self.finish()

    def fail(self, exc, *, preserve=False, blocked_manual=False):
        business = isinstance(exc, AutoBaselineFailed)
        code = 131 if business else 999
        reason = str(exc) if business or isinstance(exc, GuardError) else f'自动建立程序异常：{exc}，请检查设备连接和主程序日志后重试'
        details = diagnostic(exc if isinstance(exc, GuardError) else reason,
                             code='AUTO-BASELINE' if business else 'AUTO-BASELINE-ERROR',
                             where=self.name, hint='查看对刀基准页和自动建立记录。')
        self._blackboard.write('error', reason, self.name)
        self._blackboard.write('reply_diagnostic', details, self.name)
        if not business:
            logger.error('自动建立 Task_ID=%s：%s', self._blackboard.read('task_id'), exc,
                         exc_info=(type(exc), exc, exc.__traceback__))
        try:
            if not preserve:
                self.session.result('failed' if business else 'error', reason)
                self.session.state('failed', reason, active=False, blocked_manual=blocked_manual, reply_code=code)
            else:
                self.session.event('protocol_error', reason=reason)
        except Exception:
            logger.exception('记录自动建立失败')
            code = 999
        if not preserve:
            if not getattr(self, '_failure_pushed', False):
                task = self._blackboard.read('task_id')
                publish_result(self.ctx, f'工具{self.session.tool} 自动基准 建立失败：{reason}',
                               f'auto-baseline-{self.session.key}-{task}', passed=False)
            self.finish()
        return self.reply(code, failure=not blocked_manual)

    def on_start(self):
        self._failure_pushed = False
        bb = self._blackboard
        mode, func, tool_id, task = (bb.read(k) for k in ('mode', 'request_func', 'plc_tool_id', 'task_id'))
        session = bb.read('auto_baseline_session', None)
        starting = session is None
        self.preparing = starting and func in (100, 110) and mode != Mode.BASELINE
        self.session = session or AutoSession(self.ctx, {100: 1, 110: 2}.get(func), task)
        bb.write('auto_baseline_record', self.session, self.name)
        self.call = None
        try:
            self.session.event('request', task_id=task, func=func, pc_tool_id=tool_id)
            if mode == Mode.BASELINE:
                return self.fail(AutoBaselineFailed('手动对刀基准进行中，请先结束手动会话后重试'), blocked_manual=True)
            if tool_id != 3 or (func not in (130, 100 if self.session.tool == 1 else 110)):
                reason = f'流程中 40905 从 3 变为 {tool_id}' if tool_id is not None and tool_id != 3 else f'当前自动建立会话不允许功能码 {func}'
                return self.fail(ValueError(reason), preserve=True)
            self.confirming = func == 130
            if self.session.abort_requested:
                raise AutoBaselineFailed('用户放弃，请重新发起自动对刀基准建立')
            if self.confirming and self.session.search.best is None:
                raise AutoBaselineFailed('收到 130 时自动建立尚未完成，请先发起 100/110 并等待 111/121')
            if starting:
                cfg = self.ctx.config.tool_calibration
                if not cfg.enabled:
                    raise AutoBaselineFailed('对刀功能未启用，请检查 tool_calibration.enabled')
                for name in VIEWS:
                    path = live_image_file(self.ctx.events.directory, f'auto_baseline_{name}')
                    path.unlink(missing_ok=True)
                    publish_hold_deadline(path, None)
                self.session.capture = FocusCapture(cfg.detection, self.session.cfg)
                if self.session.cfg.ref_cone_guard == 'required':
                    self.session.load_guard_calibration()
                bb.write('auto_baseline_session', self.session, self.name)
                self.ctx.events.abort_auto_baseline = self.interrupted
                self.session.state('prepare', '准备中：关闭预览、打开相机、采图识别…')
                with timed(self.session.prepare_timings, 'close_preview_s'):
                    close_previews_for(self.ctx.events, VIEWS, 'plc_request', task, func, mode=mode.value,
                                       retain_for_auto=True)
                    change_mode(bb, self.ctx, Mode.AUTO_BASELINE, self.name)
            search = self.session.search
            self.expected = search.best.xyz if search.best is not None else search.target
            if self.confirming:
                self.session.state('confirm', '130 原地复测：采图识别…')
            elif not starting:
                self.session.state()
            acfg = self.session.cfg
            self.arrival = None
            self.begin_settle(
                interval_s=acfg.arrival_window_s / max(1, acfg.arrival_samples - 1),
                samples=acfg.arrival_samples,
                jitter_mm=acfg.arrival_jitter_mm,
                timeout_s=acfg.arrival_timeout_s,
                target=self.expected,
                tol_mm=(acfg.final_check_tol_mm if self.confirming else acfg.arrival_tol_mm)
                if self.expected is not None else None,
                timeout_statistic='median' if self.confirming else 'mean',
            )
            self.start_call('plc', {'operation': 'actual'}, 'auto_actual')
            return Status.RUNNING
        except Exception as exc:
            return self.fail(exc)

    def expected_frames(self):
        cfg = self.session.cfg
        if not self.confirming and self.session.search.best is None and self.session.search.stage in ('scan_x', 'scan_y'):
            return cfg.scan_frames_per_view
        return cfg.frames_per_view

    def record_verify(self, task, verify_info):
        if verify_info is None:
            return
        self._step_verify = verify_info
        self._step_verify_emitted = True
        self.session.event('verify', task_id=task, step=self.session.search.moves, **verify_info)
        front = verify_info['views']['front']
        side = verify_info['views']['side']
        logger.info(
            '自动对刀验证 stage=%s round=%s passed=%s front=%.2f/%.2f(%s,%s) side=%.2f/%.2f(%s,%s) reason=%s',
            verify_info['stage'], verify_info['round'], verify_info['passed'],
            front['current'] or 0.0, front['peak'] or 0.0,
            f"{front['ratio']:.1%}" if front['ratio'] is not None else '—', front['scan_label'],
            side['current'] or 0.0, side['peak'] or 0.0,
            f"{side['ratio']:.1%}" if side['ratio'] is not None else '—', side['scan_label'],
            verify_info['reason'],
        )

    def wait_for_position(self):
        res = self.step_settle('auto_actual')
        if res is None:
            return
        xyz = res.xyz
        window = [[round(t, 4), *p] for t, p in res.samples]
        self.arrival = {
            'status': 'timeout' if res.timed_out else 'ok',
            'window': window,
            'target': self.expected,
            'actual': xyz,
            **res.to_record(),
        }
        task = self._blackboard.read('task_id')
        self.ctx.events.emit('auto_baseline_arrival', task_id=task, **self.arrival)
        if not res.stable:
            raise AutoBaselineFailed(f'PLC 实时坐标未稳定（{format_settle_diagnostic(res)}）')
        if self.session.search.initial is None:
            self.session.search.set_initial(xyz)
        self.session.search.check_position(xyz)
        if self.preparing:
            self.session.prepare_timings['arrival_s'] = res.wait_s
        self.start_call('calib_camera', {'stage': 'baseline_auto', 'task_id': task, 'actual': xyz,
            'target': self.expected, 'frames_per_view': self.expected_frames(), 'capture_after': time.monotonic(),
            'camera_settings': self.confirming,
            'prepare_timings': self.session.prepare_timings if self.preparing else None}, 'auto_images')

    def confirm(self, sample, images, *, publisher=None, overlays=None):
        session, search = self.session, self.session.search
        tolerance = session.cfg.confirm_tol_px
        pixels = {name: (math.dist(sample.views[name]['uv'], search.best.views[name]['uv'])
                         if sample.views[name]['uv'] is not None else None) for name in VIEWS}
        threshold = session.cfg.pass_ratio if search.grade == 'pass' else session.cfg.fallback_ratio
        final_tol = float(getattr(session.cfg, 'final_check_tol_mm', DEFAULT_FINAL_CHECK_TOL_MM))
        pos_ok, pos_diffs = check_final_position(sample.xyz, search.best.xyz, final_tol)
        px_ok = all(d is not None and d <= tolerance for d in pixels.values())
        focus_ok = search.accepted(sample, threshold)
        pos_detail = (
            f"实测 {[round(v, 4) for v in sample.xyz]}，"
            f"记录 {[round(v, 4) for v in search.best.xyz]}，"
            f"各轴差 {[round(d, 4) for d in pos_diffs]} mm，"
            f"允差 {final_tol:g} mm（{format_settle_diagnostic(self.arrival)}）"
        )
        verify_reason = '合格→结束'
        if not pos_ok:
            verify_reason = f'130 复测时工具已偏离最佳点：{pos_detail}'
        elif not px_ok:
            missing = _missing_tip_details(sample)
            verify_reason = f'130 复测针尖未识别（{missing}）' if missing else f'130 复测针尖像素偏差超过 {tolerance:g}px'
        elif not focus_ok:
            verify_reason = search.focus_failure(sample, threshold)
        verify_info = search.evaluate_verify(
            sample, 'confirm', threshold, target=search.best.xyz,
            passed=pos_ok and px_ok and focus_ok, reason=verify_reason,
        )
        self.record_verify(self._blackboard.read('task_id'), verify_info)
        session.confirmation = {'actual': sample.xyz, 'views': sample.views, 'pixel_delta': pixels,
                                'ratios': search.ratios(sample), 'threshold': threshold, 'verify': verify_info,
                                'final_check_tol_mm': final_tol, 'position_diffs_mm': list(pos_diffs),
                                'arrival': self.arrival}
        archive_images(session.directory, images, 'confirm')
        self._step_archived = True
        if not pos_ok:
            raise AutoBaselineFailed(f'130 复测时工具已偏离最佳点（{pos_detail}），请检查 PLC 是否保持原位后重新建立')
        if not px_ok:
            missing = _missing_tip_details(sample)
            if missing:
                raise AutoBaselineFailed(f'130 复测针尖未识别（{missing}），请保持在最佳点并重新建立')
            raise AutoBaselineFailed(f'130 复测针尖未识别或像素偏差超过 {tolerance:g}px，请保持在最佳点并重新建立')
        if not focus_ok:
            raise AutoBaselineFailed('130 复测清晰度未达标，请检查两路镜头和工具是否稳定后重新建立')
        cfg = self.ctx.config
        tool = session.tool
        directory = Path(cfg.tool_calibration.directory)
        calibration = Path(self.ctx.calibration_path or cfg.vision.calibration)
        offset, lineage, chain = calibration_chain.prepare_baseline(cfg, calibration, tool, search.best.xyz)
        ratios = search.ratios(search.best)
        pending = not search.jacobian
        cone_frames = {}
        # The saved target pixels come from the best-point capture. Reuse its guard measurements.
        if search.best.clearance is not None:
            for name in VIEWS:
                cone = getattr(search.best.clearance, name).cone
                if cone is not None and cone.ok and cone.gap_resolvable:
                    cone_frames[name] = {
                        'median_uv': list(cone.point_uv),
                        'std_uv': list(cone.point_std_uv) if cone.point_std_uv is not None else None,
                        'identified_frames': cone.identified_frames,
                    }
        if baseline_cone_uv(cone_frames) is None:
            cone_frames = measure_baseline_cone_frames(
                images.frames, session.cone_config, cfg.tool_calibration.frame_std_max_px)
        views = [ViewCalib(n, search.best.views[n]['uv'], search.jacobian.get(n, {}).get('matrix'),
                           edge_width_px=float(search.best.views[n]['edge']), focus_percent=100*ratios[n],
                           focus_peak=search.peaks[n]['value'], peak_confirmed=True) for n in VIEWS]
        stamp = self.ctx.events.clock().isoformat()
        baseline = ToolTipBaseline(f'tool{tool}', search.best.xyz, views, offset, stamp,
                                   'PLC 自动建立（双路焦点交会）', jacobian_pending=pending,
                                   jacobian_measured_at='' if pending else stamp,
                                   jacobian_session='' if pending else session.key,
                                   jacobian_quality=search.jacobian_quality,
                                   detector={n: detector_identity(cfg.tool_calibration.detection[n])
                                                                         for n in VIEWS},
                                   baseline_rule='auto_focus_intersection_v1', focus_criteria=asdict(session.cfg),
                                   ref_cone_uv=baseline_cone_uv(cone_frames), ref_cone_frames=cone_frames or None,
                                   tool_offset_lineage_id=lineage, baseline_chain_id=chain)
        cone_fields = ref_cone_fields(baseline)
        session.confirmation.update(cone_fields)
        path, _ = persist_baseline(baseline, tool, directory, getattr(images, 'camera_settings', None))
        from .pick_accuracy import refresh_existing as refresh_pickacc
        refresh_pickacc(self.ctx)
        session.saved_path = str(path)
        session.result('saved')
        self.ctx.events.emit('baseline_saved', tool=tool, path=str(path), p0=baseline.p0, offset_xyz=list(offset),
                             detector=baseline.detector, task_id=self._blackboard.read('task_id'), **cone_fields)
        refresh_existing(self.ctx)
        task = self._blackboard.read('task_id')
        if overlays:
            self._push_capture(publisher, overlays, task, '130 最终复测通过', final=True)
        else:
            publish_result(self.ctx, f'工具{tool} 自动基准 130 最终复测通过',
                           f'auto-baseline-{session.key}-{task}', passed=True)
        session.state('saved', active=False)
        self.finish()
        return self.reply(130)

    def _push_capture(self, publisher, overlays, task, result, *, final=False):
        session = self.session
        publish_pair(publisher, overlays, f'工具{session.tool} 自动基准 {result}',
                     f'auto-baseline-{session.key}-{task}', final=final)

    def process_capture(self):
        bb = self._blackboard
        session, search = self.session, self.session.search
        images = bb.read('auto_images')
        bb.write('auto_images', None, self.name)
        stage = 'confirm' if self.confirming else search.stage
        publisher = calibration_publisher(self.ctx)
        round_no = search.round
        task = bb.read('task_id')
        guarded = session.cfg.ref_cone_guard == 'required'
        search.guard_target_z = search.guard_predicted_mm = None
        expected_frames = self.expected_frames()
        missing = [name for name in VIEWS if len(images.frames.get(name, ())) != expected_frames]
        if guarded and missing:
            self.fail_capture('缺少完整双路对刀图像（' + '、'.join(missing) + '）')
        timings = session.prepare_timings if stage == 'prepare' else None
        camera_timings = (timings or {}).get('cameras', {})
        if not all(camera_timings.get(name, {}).get('first_image_mono') for name in VIEWS):
            publish_raw_images(self.ctx.events.directory, images)
        self._step_archived = False
        self._step_verify = None
        self._step_verify_emitted = False
        if stage == 'prepare':
            with timed(timings, 'archive_s'):
                archive_images(session.directory, images, 'prepare')
            self._step_archived = True
        sample = None
        limits = len(search.z_constraints)
        decision = '通过' if guarded else '已关闭'
        reason = ''
        try:
            with timed(timings, 'recognition_s'):
                sample = session.capture.measure(images, self.arrival['actual'])
                session.latest = sample
                session.update_tip_display(sample, images)
            if guarded:
                with timed(timings, 'guard_s'):
                    search.update_guard_jacobians(sample)
                    clearance = ref_cone_guard.measure_ref_cone(
                        images.frames, sample.views, session.mm_per_px, search.guard_jacobians,
                        cone_config=session.cone_config)
                    sample = session.latest = replace(sample, clearance=clearance)
                    if not self.arrival['stable']:
                        raise AutoBaselineFailed('模组实际位置仍不稳定，无法确认标准尖间隙')
            if self.confirming or search.best is not None:
                search.guard_evaluation = None
                search.guard_error_kind = ''
                search.current = sample
                search.constrain_z(sample.xyz)
                sample = session.latest = search.current
                overlays = {} if publisher is not None and self.confirming else None
                publish_images(self.ctx.events.directory, images, sample, search, mark_baseline=True, holds=session.holds,
                               result_images=overlays)
                if self.confirming:
                    return self.confirm(sample, images, publisher=publisher, overlays=overlays)
                if not search.at_position(sample, search.best.xyz):
                    raise AutoBaselineFailed('工具已偏离最佳点，请重新建立对刀基准')
                session.state()
                return self.reply(111 if session.tool == 1 else 121)
            with timed(timings, 'guard_s' if guarded else 'search_s'):
                target = search.step(sample)
            if search.last_scan_event is not None:
                session.event('scan_flat_top', task_id=task, step=search.moves, **search.last_scan_event)
            if search.last_verify is not None:
                self.record_verify(task, search.last_verify)
            sample = search.current
            if guarded and len(search.z_constraints) > limits:
                decision = '通过（限幅）'
        except Exception as exc:
            if not self._step_verify_emitted and search.last_verify is not None:
                self.record_verify(task, search.last_verify)
            if not self._step_archived:
                archive_images(session.directory, images, f'failed_{stage}')
                self._step_archived = True
            if sample is not None and search.current is not None and search.current.views is sample.views:
                sample = search.current
            if sample is not None:
                session.latest = sample
                overlays = {} if publisher is not None else None
                publish_images(self.ctx.events.directory, images, sample, search, holds=session.holds,
                               result_images=overlays)
                if overlays:
                    title = '130 最终复测不通过' if self.confirming else '建立失败'
                    self._push_capture(publisher, overlays, task, title, final=True)
                    self._failure_pushed = True
            decision = '拦截' if (guarded and isinstance(exc, AutoBaselineFailed)) else '已关闭' if isinstance(exc, AutoBaselineFailed) else '异常'
            reason = str(exc)
            raise
        finally:
            if sample is not None:
                session.latest = sample
                session.trace(task, stage, self.expected, sample, self.arrival, decision=decision, reason=reason,
                              round_no=round_no, verify_info=self._step_verify)
                session.event('tip_frames', task_id=task, stage=stage, round=round_no, step=search.moves,
                              views={name: {
                                  'uv': sample.views[name]['uv'],
                                  'edge': sample.views[name]['edge'],
                                  'identified_frames': sample.views[name]['identified_frames'],
                                  'measured_frames': sample.views[name]['measured_frames'],
                                  'frames': sample.views[name].get('frames', []),
                              } for name in VIEWS})
                if sample.clearance is not None:
                    ev = sample.clearance.evaluation or search.guard_evaluation
                    session.event('ref_cone_clearance', task_id=task, actual=sample.xyz,
                                  gap=sample.clearance.status(), difference_mm=sample.clearance.difference_mm,
                                  evaluation=ev.to_dict() if ev is not None else None,
                                  error_kind=search.guard_error_kind,
                                  decision=decision, reason=reason)
        conclusion = '最佳点确定' if target is None else '准备完成' if stage == 'prepare' else None
        overlays = {} if publisher is not None and conclusion else None
        publish_images(self.ctx.events.directory, images, sample, search, mark_baseline=target is None, holds=session.holds,
                       result_images=overlays)
        if overlays:
            self._push_capture(publisher, overlays, task, conclusion)
        session.state()
        if target is not None:
            return self.reply(100 if session.tool == 1 else 110, target)
        archive_images(session.directory, images, 'best')
        session.result('wait_confirm')
        return self.reply(111 if session.tool == 1 else 121)

    def fail_capture(self, reason):
        session, search = self.session, self.session.search
        view = dict(uv=None, edge=None, focus=None, identified_frames=0, measured_frames=0, reasons=[reason])
        sample = Sample(self.arrival['actual'], {name: view for name in VIEWS})
        stage = 'confirm' if self.confirming else search.stage
        guarded = session.cfg.ref_cone_guard == 'required'
        search.guard_target_z = search.guard_predicted_mm = None
        if guarded:
            clearance = ref_cone_guard.measure_ref_cone({}, {}, session.mm_per_px, search.guard_jacobians)
            sample = replace(sample, clearance=clearance)
        session.latest = sample
        session.trace(self._blackboard.read('task_id'), stage, self.expected, sample, self.arrival,
                      decision='拦截' if guarded else '已关闭', reason=reason)
        for name in VIEWS:
            live_image_file(self.ctx.events.directory, f'auto_baseline_{name}').unlink(missing_ok=True)
        if guarded:
            raise AutoBaselineFailed(reason)
        raise RuntimeError(reason)

    def on_running(self):
        try:
            if self.arrival is None:
                self.wait_for_position()
                return Status.RUNNING
            status = self.tick_call()
            if status == Status.RUNNING:
                return status
            if status == Status.FAILURE:
                self.fail_capture('双路采图失败：' + str(self._blackboard.read('error')))
            return self.process_capture()
        except Exception as exc:
            return self.fail(exc)
