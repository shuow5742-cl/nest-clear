"""新协议工具偏移标定：主相机三角定位标定尖（90→91）+ 对刀相机对准（100/110→111/121）+ 核对保存（130）。"""
from dataclasses import replace
import hashlib
import json
import logging
import math
from pathlib import Path
import subprocess
import time

import cv2
import yaml
from autoweaver.motion_policy.nodes.node import Status

from nest_clear.comm.codec import decode_real32, encode_real32
from nest_clear.comm.position import DEFAULT_FINAL_CHECK_TOL_MM, check_final_position, format_settle_diagnostic
from nest_clear.cone_depth_mode import end_session as end_cone_depth_session, start_session as start_cone_depth_session
from nest_clear.display.calibration import calibration_publisher, publish_pair, publish_result
from nest_clear.guard import GuardError, diagnostic
from nest_clear.preview.control import REQUEST_CAMERAS, close_previews_for
from nest_clear.record.live import write_live
from nest_clear.tooloffset.commands import CommandReader
from nest_clear.tooloffset.cone_depth import (
    ConeApproachSession,
    ConeFocusScanSession,
    compute_pick_z_summary,
    cone_saturation_mask,
    extract_cone_roi,
    write_cone_depth_curve_csv,
    write_cone_depth_json,
)
from nest_clear.tooloffset.cone_depth_plot import render_cone_depth_plot
from nest_clear.tooloffset.store import save_confirmed
from nest_clear import calibration_chain
from .calibration import change_mode, view_settings
from .sampling import DeviceSampling
from .modes import Mode


CONE_FOCUS_PHASE_NAMES = {'search': '搜峰', 'medium': '中扫', 'fine': '细扫'}


def reader(ctx):
    """获取或初始化界面命令读取器。"""
    if not hasattr(ctx.events, 'command_reader'):
        ctx.events.command_reader = CommandReader(ctx.events.directory, ctx.events)
    return ctx.events.command_reader


def _write_session_record(ctx, session, outcome, reason=None):
    is_cone = bool(session.get('cone_depth_mode'))
    record = {
        'tool': session.get('tool'),
        'plc_tool_id': session.get('plc_tool_id', 1),
        'cone_depth_mode': is_cone,
        'start_time': session['start_time'],
        'end_time': ctx.events.clock().isoformat() if outcome != 'in_progress' else None,
        'outcome': outcome,
        'reason': reason,
        'camera_calibration_sha256': session.get('hash'),
        'requests': session.get('requests', []),
        'replies': session.get('replies', []),
        'commands': session.get('commands', []),
        'triangulation': session.get('triangulation_record'),
        'prefocus': session.get('prefocus_record'),
        'alignment': session.get('alignment_record'),
        'p0_xyz_mm': session.get('p0'),
        'p_final_xyz_mm': session.get('p_final'),
        'plc_final_xyz_mm': session.get('plc_final'),
        'offset_xy_mm': session.get('offset_xy'),
        'arrivals': session.get('arrivals', []),
        'shots': session.get('shots', 0),
    }
    if is_cone:
        record['cone_depth'] = {
            'z_cone_cam_mm': session.get('z_cone_cam'),
            'focus_state': session.get('cone_focus_state'),
            'approach_fit': session.get('cone_approach_fit'),
            'approach_stops': session.get('cone_approach_stops'),
            'summary': session.get('cone_summary'),
            'warnings': session.get('cone_warnings', []),
            'production_written': False,
        }
    if ctx.events.run_directory is not None:
        subdir = 'conedepth' if is_cone else 'tooloffset'
        path = ctx.events.run_directory / subdir / session['directory'] / 'session_record.json'
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            tmp.replace(path)
        except (OSError, TypeError, ValueError) as exc:
            ctx.events.emit('error', operation='tooloffset_record', reason=str(exc))
    return record


def _restore_exposure_sync(ctx, session):
    """在中断或兜底退出路径同步恢复主相机曝光与自动曝光状态。"""
    if (not session or not session.get('exposure_changed')
            or session.get('exposure_restored') or session.get('exposure_restore_error')):
        return None
    camera = getattr(ctx.events, 'main_camera', None)
    if camera is None:
        return None
    target_exp = session.get('initial_exposure_us')
    target_auto = session.get('initial_exposure_auto')
    if target_exp is None and target_auto is None:
        return None
    try:
        camera.execute({
            'stage': 'tooloffset',
            'operation': 'restore_exposure_state',
            'exposure_us': target_exp,
            'exposure_auto': target_auto,
        })
        session['exposure_restored'] = True
        return None
    except Exception as exc:
        err = str(exc) or type(exc).__name__
        session['exposure_restore_error'] = err
        ctx.events.emit(
            'error',
            operation='tooloffset_restore_exposure',
            reason=f'主相机曝光恢复失败，请重启程序：{err}',
        )
        return err


def finish(ctx, bb, outcome, reason=None, *, result_queued=False, result_message=None):
    """结束工具偏移会话、等待后台图像落盘、写 session_record.json 并恢复空闲模式。"""
    session = bb.read('tooloffset_session', None)
    publisher = calibration_publisher(ctx)
    if publisher is not None and not result_queued:
        tool = session.get('tool') if session else None
        prefix = f'工具{tool} 工具偏移' if tool else '工具偏移'
        result = result_message or ('完成' if outcome == 'done' else f'失败：{reason}')
        batch = f"tooloffset-{session['directory'] if session else bb.read('task_id')}-result"
        views = (session or {}).get('push_result_views', {})
        if views.keys() >= {'front', 'side'}:
            publish_pair(publisher, views, f'{prefix} {result}', batch, final=True)
        else:
            publish_result(ctx, f'{prefix} {result}', batch, passed=outcome == 'done')
    flush_io = getattr(ctx.events, 'flush_tooloffset_io', None)
    io_stats = None
    if callable(flush_io):
        try:
            io_stats = flush_io()
        except Exception:
            logging.getLogger(__name__).exception('等待工具偏移后台图像落盘出错')
    if session:
        if isinstance(io_stats, dict) and (io_stats.get('dropped') or io_stats.get('failed') or io_stats.get('pending')):
            logging.getLogger(__name__).warning('工具偏移异步写盘统计：%s', io_stats)
            ctx.events.emit('tooloffset_io_warning', outcome=outcome, **io_stats)
        _restore_exposure_sync(ctx, session)
        record = _write_session_record(ctx, session, outcome, reason)
        ctx.events.emit('tooloffset_' + outcome, **record)
        try:
            end_cone_depth_session(ctx.config.record_directory)
        except OSError:
            pass
    if bb.read('mode') == Mode.TOOL_OFFSET:
        change_mode(bb, ctx, Mode.IDLE, '结束工具偏移标定')
    bb.write('tooloffset_session', None, '结束工具偏移标定')
    ctx.events.abort_tooloffset = None


def _existing(ctx, states=None):
    """汇总现有两把工具偏移与标定链状态。"""
    states = states or calibration_chain.inspect(ctx.config, getattr(ctx, 'calibration_path', None))
    return {
        f'tool{tool}': {**(state.offset_result or {}),
                      'chain_reason': state.camera_reason or state.tools_reason or state.offset_reason,
                      'baseline_stale': bool(state.baseline_reason),
                      'current_tools_xy': list((state.offset_xyz or ctx.config.tools[tool - 1])[:2])}
        for tool, state in states.items()
    }


def _failure_fields(reason, code='TOOLOFFSET-FAILED', where='工具偏移标定', hint='检查标定尖、相机视野与 PLC 坐标。'):
    """拆分结构化失败诊断，供状态与界面直接展示现象/位置/建议。"""
    diag = diagnostic(reason, code=code, where=where, hint=hint)
    return {'failure_code': diag['reason_code'], 'failure_what': diag['what'],
            'failure_where': diag['where'], 'failure_hint': diag['hint']}


class ToolOffset(DeviceSampling):
    """工具偏移标定行为树节点；同时为 PickAccuracy 提供共享的采图/稳定采样基类方法。"""

    def __init__(self, ctx):
        super().__init__('工具偏移标定')
        self.ctx = ctx
        self.call = None
        self.restore_stage = None
        self.pending_exit = None
        self.current_view_exposure_us = None
        self.settle_config = ctx.config.tool_offset

    def publish(self, phase, message='', **extra):
        """向事件总线与主状态发布工具偏移实时进度。"""
        s = self._blackboard.read('tooloffset_session', None)
        fields = {
            'phase': phase,
            'message': message,
            'tool': s.get('tool') if s else None,
            'plc_tool_id': self._blackboard.read('plc_tool_id'),
            'command_seq': reader(self.ctx).last_seq,
        }
        if s:
            fields['existing'] = _existing(self.ctx)
            fields['abort_requested'] = bool(s.get('abort_requested'))
            fields['cone_depth_mode'] = bool(s.get('cone_depth_mode'))
            if s.get('cone_depth_mode'):
                fields['cone_depth'] = {
                    'focus': s.get('cone_focus_state'),
                    'z_cone_cam_mm': s.get('z_cone_cam'),
                    'approach': s.get('cone_approach_state'),
                    'approach_fit': s.get('cone_approach_fit'),
                    'stops': s.get('cone_approach_stops'),
                    'summary': s.get('cone_summary'),
                    'warnings': s.get('cone_warnings', []),
                }
            if s.get('triangulation_state') is not None:
                fields['triangulation'] = s['triangulation_state']
            if s.get('prefocus_state') is not None:
                fields['prefocus'] = s['prefocus_state']
            if s.get('alignment_state') is not None:
                fields['alignment'] = s['alignment_state']
            if s.get('p0') is not None:
                fields['p0'] = s['p0']
            if s.get('p_final') is not None:
                fields['p_final'] = s['p_final']
            if s.get('plc_final') is not None:
                fields['plc_final'] = s['plc_final']
            if s.get('offset_xy') is not None:
                fields['offset_xy'] = s['offset_xy']
            if s.get('old_offset_xy') is not None:
                fields['old_offset_xy'] = s['old_offset_xy']
        fields.update(extra)
        self.ctx.events.emit('tooloffset_state', **fields)

    def set_reply(self, code, coords=None, reason=None, *, code_id='TOOLOFFSET-FAILED', where='工具偏移标定', hint='检查标定尖、相机视野与 PLC 坐标。', failure=False):
        """设置应答功能码与数据区；40935 由统一应答出口自动写入。"""
        bb = self._blackboard
        s = bb.read('tooloffset_session', None)
        if s is not None:
            s.setdefault('replies', []).append({
                'task_id': bb.read('task_id'),
                'reply_func': code,
                'coordinates': dict(coords or {}),
                'reason': reason,
            })
        bb.write('reply_func', code, self.name)
        bb.write('reply_failure', bool(failure), self.name)
        bb.write('reply_coordinates', coords or {}, self.name)
        bb.write('reply_tool', None, self.name)
        if reason:
            bb.write('reply_diagnostic', diagnostic(reason, code=code_id, where=where, hint=hint), self.name)
        return Status.SUCCESS

    def _begin_restore(self, exit_kind, exit_payload):
        bb = self._blackboard
        s = bb.read('tooloffset_session', None)
        if (s is None or not s.get('exposure_changed')
                or s.get('exposure_restored') or s.get('exposure_restore_error')):
            return None
        target_exp = s.get('initial_exposure_us')
        target_auto = s.get('initial_exposure_auto')
        if target_exp is None and target_auto is None:
            return None
        self.pending_exit = (exit_kind, exit_payload)
        self.restore_stage = 'restoring'
        self.start_call(
            'camera',
            {
                'stage': 'tooloffset',
                'operation': 'restore_exposure_state',
                'exposure_us': target_exp,
                'exposure_auto': target_auto,
                'task_id': bb.read('task_id'),
            },
            'tooloffset_restore_exposure',
        )
        return Status.RUNNING

    def _finish_fail(self, reason, *, code='TOOLOFFSET-FAILED', where='工具偏移标定', hint='检查标定尖、相机视野与 PLC 坐标。', reply_code=99, failure=True):
        s = self._blackboard.read('tooloffset_session', None)
        self._publish_cone_failure(s, reason)
        diag_fields = _failure_fields(reason, code=code, where=where, hint=hint)
        queued = bool(s and s.get('phase') == 'triangulate' and not s.get('cone_depth_mode')
                      and self._push_triangulation_card(s, failure=reason))
        self.publish('failed', reason, **diag_fields)
        status = self.set_reply(reply_code, reason=reason, code_id=code, where=where, hint=hint, failure=failure)
        finish(self.ctx, self._blackboard, 'failed', reason, result_queued=queued)
        if s and s.get('cone_depth_mode'):
            self._push_cone_focus_result(s)
        return status

    def fail_cone_tool(self, reason, *, code='CONEDEPTH-TOOL-FAILED', where='标定尖下针逼近', hint='检查 Z 范围、防撞间隙与对刀相机识别。'):
        """标定尖下针模式 100/110 致命错误统一回 131 并结束会话。"""
        return self._finish_fail(reason, code=code, where=where, hint=hint, reply_code=131)

    def _finish_triangulation_91(self):
        bb, ctx = self._blackboard, self.ctx
        flush_io = getattr(ctx.events, 'flush_tooloffset_io', None)
        if callable(flush_io):
            try:
                io_stats = flush_io()
                if isinstance(io_stats, dict) and (io_stats.get('dropped') or io_stats.get('failed') or io_stats.get('pending')):
                    logging.getLogger(__name__).warning('工具偏移 90 阶段异步写盘统计：%s', io_stats)
                    ctx.events.emit('tooloffset_io_warning', outcome='triangulation_91', **io_stats)
            except Exception:
                logging.getLogger(__name__).exception('等待 90 阶段后台图像落盘出错')
        s = bb.read('tooloffset_session')
        if s.get('cone_depth_mode'):
            z_cam = s.get('z_cone_cam')
            s['phase'] = 'wait_tool_start'
            ctx.events.emit('conedepth_focus_done', task_id=bb.read('task_id'), **{**(s.get('cone_focus_state') or {}), 'z_cone_cam_mm': z_cam})
            self.publish('wait_tool_start', f"标定尖清晰度扫描完成（Z_cone_cam={z_cam:.4f} mm），等待 PLC 100/110")
            status = self.set_reply(91)
            _write_session_record(ctx, s, 'in_progress')
            self._push_cone_focus_result(s)
            return status
        tri = s['tri_session']
        state = s['triangulation_state']
        result = tri.result
        s['phase'] = 'wait_tool_start'
        ctx.events.emit('tooloffset_triangulation_done', task_id=bb.read('task_id'), **state)
        self.publish('wait_tool_start', f"三角定位完成（{len(tri.views)} 个有效视角，留一法 XY 变化 {result.xy_loo_max_mm:.4f} mm），等待 PLC 100/110")
        status = self.set_reply(91)
        _write_session_record(ctx, s, 'in_progress')
        self._push_triangulation_card(s)
        return status

    def _push_triangulation_card(self, s, *, failure=None):
        publisher = calibration_publisher(self.ctx)
        submit = getattr(self.ctx.events, 'submit_tooloffset_image', None)
        if publisher is None or not (failure or submit):
            return
        tri = s.get('tri_session')
        result = tri.result if tri else None
        views = tuple(dict(view, retry_pending=not view['ok'] and len(view['attempts']) == 1
                           and (tri is None or view['index'] > tri.shots))
                      for view in s['triangulation_state']['views'])
        tool = s.get('tool')
        batch = f"tooloffset-{s['directory']}-tri"
        label = f'工具{tool}' if tool else '工具偏移'
        title = f'{label} 三角法 {"失败" if failure else "成功"}'

        def render():
            from nest_clear.tooloffset.triangulation_card import render_triangulation_card

            return render_triangulation_card(tool, views, result, failure=failure)

        if failure:
            publisher.publish('cam2', render, title=title, batch_id=batch, final=True)
            return True

        def push():
            publisher.publish('cam2', render(), title=title, batch_id=batch)

        submit(push, label='三角法结果卡')
        return False

    def interrupt(self, reason):
        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session', None)
        restore_err = _restore_exposure_sync(ctx, s) if s else None
        full_reason = f"{reason}；主相机曝光恢复失败，请重启程序（{restore_err}）" if restore_err else reason
        self._publish_cone_failure(s, full_reason)
        queued = bool(s and s.get('phase') == 'triangulate' and not s.get('cone_depth_mode')
                      and self._push_triangulation_card(s, failure=full_reason))
        finish(ctx, bb, 'aborted', full_reason, result_queued=queued)
        if s and s.get('cone_depth_mode'):
            self._push_cone_focus_result(s)

    def fail(self, reason, *, code='TOOLOFFSET-FAILED', where='工具偏移标定', hint='检查标定尖、相机视野与 PLC 坐标。', failure=True):
        """新协议业务失败统一恢复曝光、结束会话、发布失败诊断并回 99；忙碌应答传 failure=False 不锁存。"""
        if self.restore_stage is None:
            restoring = self._begin_restore('fail_99', (reason, code, where, hint, failure))
            if restoring is not None:
                return restoring
        return self._finish_fail(reason, code=code, where=where, hint=hint, failure=failure)

    def on_start(self):
        """校验会话与请求顺序，准备稳定采样或 130 核对。"""
        self.call = None
        self.stage = None
        self.restore_stage = None
        self.pending_exit = None
        self.current_view_exposure_us = None
        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session', None)
        func = bb.read('request_func')
        task_id = bb.read('task_id')
        mode = bb.read('mode')
        starting = func == 90 and s is None
        try:
            if starting:
                if mode != Mode.IDLE:
                    return self.fail(f'当前模式 {mode.value} 无法开始工具偏移标定',
                                     code='TOOLOFFSET-BUSY', where='90 会话启动',
                                     hint='请先结束当前流程，再从 90 发起标定。',
                                     failure=False)
                now = ctx.events.clock()
                cone_depth = start_cone_depth_session(ctx.config.record_directory)
                ctx.events.emit('cone_depth_mode_session', enabled=cone_depth, task_id=task_id)
                s = {
                    'phase': 'cone_focus' if cone_depth else 'triangulate',
                    'cone_depth_mode': cone_depth,
                    'tool': None,
                    'plc_tool_id': bb.read('plc_tool_id'),
                    'path': Path(ctx.config.tool_calibration.directory) / 'tool_offset.yaml',
                    'hash': None,
                    'shots': 0,
                    'commands': [],
                    'abort_requested': False,
                    'start_time': now.isoformat(),
                    'directory': now.strftime('%Y%m%d_%H%M%S_%f'),
                    'requests': [],
                    'replies': [],
                    'tri_session': None,
                    'triangulation_state': {
                        'views': [], 'view_index': 1,
                        'view_total': ctx.config.tool_offset['triangulation']['max_views'],
                        'xy_loo_tol_mm': ctx.config.tool_offset['triangulation']['xy_loo_tol_mm'],
                    },
                    'cone_focus_session': None,
                    'cone_focus_state': {
                        'subphase': 'detect',
                        'search_count': 0,
                        'medium_count': 0,
                        'fine_count': 0,
                        'z_cone_cam_mm': None,
                        'erf_z_peak': None,
                        'tenengrad_z_peak': None,
                    } if cone_depth else None,
                    'cone_approach_session': None,
                    'cone_approach_state': None,
                    'cone_approach_fit': None,
                    'cone_approach_stops': None,
                    'cone_summary': None,
                    'cone_warnings': [],
                    'z_cone_cam': None,
                    'target_exposure_us': float(ctx.config.tool_offset['ref_tip_top']['exposure_us']),
                    'initial_exposure_us': None,
                    'initial_exposure_auto': None,
                    'exposure_changed': False,
                    'exposure_restored': False,
                    'exposure_restore_error': None,
                    'current_exposure_us': None,
                    'align_session': None,
                    'alignment_state': None,
                    'prefocus_enabled': bool(ctx.config.tool_offset.get('prefocus', {}).get('enabled', True)) and not cone_depth,
                    'prefocus_session': None,
                    'prefocus_state': None,
                    'prefocus_record': None,
                    'prefocus_done': False,
                    'triangulation_record': None,
                    'alignment_record': None,
                    'p0': None,
                    'p_final': None,
                    'plc_final': None,
                    'offset_xy': None,
                    'old_offset_xy': None,
                }
                bb.write('tooloffset_session', s, self.name)
                if cone_depth:
                    self._publish_cone_curve(s)

            if s is None:
                raise GuardError('TOOLOFFSET-NO-SESSION', f'无工具偏移会话时收到 {func}', '工具偏移标定', '请先从功能码 90 发起工具偏移标定。')

            s['requests'].append({'task_id': task_id, 'func': func, 'plc_tool_id': bb.read('plc_tool_id')})
            if s.get('abort_requested'):
                return self.fail('用户放弃标定', code='TOOLOFFSET-ABORTED', where='工具偏移标定', hint='重新从 90 发起标定。')

            close_previews_for(ctx.events, REQUEST_CAMERAS.get(func, ()), 'plc_request', task_id, func, mode=mode.value)
            if func == 90:
                if s.get('cone_depth_mode'):
                    if s['phase'] != 'cone_focus':
                        return self.fail(f"当前处于 {s['phase']} 阶段，却收到功能码 90", code='TOOLOFFSET-ORDER', where='请求顺序检查')
                    if starting:
                        path = Path(ctx.calibration_path or ctx.config.vision.calibration)
                        if ctx.calibration is None or not path.is_file():
                            raise GuardError('CALIBRATION-MISSING', '相机标定文件不存在', '标定尖下针标定', '请先完成主相机标定。')
                        if getattr(ctx.calibration, 'placeholder', False) and not ctx.config.vision.allow_placeholder_calibration:
                            raise GuardError('CALIBRATION-PLACEHOLDER', '相机标定为占位值，不能执行标定尖下针标定', '标定尖下针标定', '请先完成主相机标定。')
                        s['hash'] = hashlib.sha256(path.read_bytes()).hexdigest()
                        s['cone_focus_session'] = ConeFocusScanSession(ctx.config.tool_offset.get('cone_depth'))
                        s['target_exposure_us'] = max(s['target_exposure_us'], s['cone_focus_session'].cfg.exposure_min_us)
                        change_mode(bb, ctx, Mode.TOOL_OFFSET, self.name)
                        ctx.events.abort_tooloffset = self.interrupt
                    self.tri_attempts = []
                    self.stage = 'settle_triangulate'
                    self._settler = None
                    self.samples, self.round, self.next_read = [], 0, 0.0
                    focus_sess = s['cone_focus_session']
                    sub = focus_sess.phase
                    if starting:
                        self.start_call(
                            'camera',
                            {'stage': 'tooloffset', 'operation': 'get_exposure_state', 'task_id': bb.read('task_id')},
                            'tooloffset_init_exposure',
                        )
                        self.stage = 'save_triangulate_exposure'
                    label_map = {
                        'detect': '识别锥尖并确定清晰度扫描 ROI',
                        'search': f'标定尖清晰度搜峰（已采 {len(focus_sess.search_rows)} 点）',
                        'medium': f'标定尖清晰度中扫（已采 {len(focus_sess.medium_rows)} 点）',
                        'fine': f'标定尖清晰度细扫（已采 {len(focus_sess.fine_rows)} 点）',
                    }
                    self.publish('cone_focus', f"标定尖下针模式 · {label_map.get(sub, sub)}")
                    return Status.RUNNING
                if s['phase'] != 'triangulate':
                    return self.fail(f"当前处于 {s['phase']} 阶段，却收到功能码 90", code='TOOLOFFSET-ORDER', where='请求顺序检查')
                if starting:
                    path = Path(ctx.calibration_path or ctx.config.vision.calibration)
                    if ctx.calibration is None or not path.is_file():
                        raise GuardError('CALIBRATION-MISSING', '相机标定文件不存在', '工具偏移标定', '请先完成主相机标定。')
                    if getattr(ctx.calibration, 'placeholder', False) and not ctx.config.vision.allow_placeholder_calibration:
                        raise GuardError('CALIBRATION-PLACEHOLDER', '相机标定为占位值，不能执行工具偏移标定', '工具偏移标定', '请先完成主相机标定。')
                    s['hash'] = calibration_chain.camera_digest(path)
                    calibration_chain.require_loaded_camera(ctx.events, s['hash'], '工具偏移标定')
                    change_mode(bb, ctx, Mode.TOOL_OFFSET, self.name)
                    ctx.events.abort_tooloffset = self.interrupt
                self.tri_attempts = []
                self.stage = 'settle_triangulate'
                self._settler = None
                self.samples, self.round, self.next_read = [], 0, 0.0
                state = s['triangulation_state']
                state['view_index'] = len(state['views']) + 1
                action = '读取实时坐标' if starting else '检查相机到位'
                if starting:
                    self.start_call(
                        'camera',
                        {'stage': 'tooloffset', 'operation': 'get_exposure_state', 'task_id': bb.read('task_id')},
                        'tooloffset_init_exposure',
                    )
                    self.stage = 'save_triangulate_exposure'
                self.publish('triangulate', f"三角定位 第 {state['view_index']}/{state['view_total']} 视角：{action}")
                return Status.RUNNING

            if func in (100, 110):
                tool = 1 if func == 100 else 2
                if s['phase'] == 'wait_tool_start':
                    s['tool'] = tool
                    s['old_offset_xy'] = list(ctx.config.tools[tool - 1][:2])
                    s['phase'] = 'prefocus' if s.get('prefocus_enabled') else 'probing'
                elif s['phase'] in ('prefocus', 'z_center', 'probing', 'aligning', 'approaching'):
                    if s['tool'] != tool:
                        return self.fail(f"标定工具 {s['tool']} 过程中收到另一把工具功能码 {func}", code='TOOLOFFSET-TOOL-MISMATCH', where='工具功能码检查')
                else:
                    return self.fail(f"当前处于 {s['phase']} 阶段，却收到功能码 {func}", code='TOOLOFFSET-ORDER', where='请求顺序检查')
                self.stage = 'settle_tool'
                self._settler = None
                self.samples, self.round, self.next_read = [], 0, 0.0
                if s['phase'] in ('prefocus', 'z_center'):
                    label = (
                        '读取初始坐标 P0'
                        if s.get('prefocus_session') is None
                        else ('检查 Z 居中到位' if s['phase'] == 'z_center' else '检查预对焦到位')
                    )
                else:
                    label = '读取初始坐标 P0' if s['align_session'] is None else ('检查 Z 逼近到位' if s['phase'] == 'approaching' else '检查工具到位')
                self.publish(s['phase'], label)
                return Status.RUNNING

            if func == 130:
                if s['phase'] != 'wait_130':
                    return self.fail(f"未完成工具对准（当前阶段 {s['phase']}）却收到 130", code='TOOLOFFSET-ORDER', where='130 完成核对')
                tol = float(ctx.config.tool_offset['align'].get('final_check_tol_mm', DEFAULT_FINAL_CHECK_TOL_MM))
                self.begin_settle(
                    target=s['p_final'],
                    tol_mm=tol,
                    timeout_statistic='median',
                )
                self.stage = 'verify_130'
                self.publish('wait_130', '等待 PLC 实时坐标稳定并核对')
                return Status.RUNNING

            return self.fail(f'工具偏移会话收到不支持的功能码 {func}', code='TOOLOFFSET-ORDER')
        except GuardError as exc:
            return self.fail(exc.what, code=exc.code, where=exc.where, hint=exc.hint)
        except Exception as exc:
            logging.getLogger(__name__).exception('工具偏移标定请求初始化异常')
            return self.fail(str(exc))

    def on_running(self):
        """逐拍推进稳定采样、采图检测、三角定位/对准计算及 130 保存。"""
        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session', None)
        if s is None:
            return self.set_reply(99, reason='工具偏移会话已结束', failure=True)
        try:
            if self.restore_stage == 'restoring':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return status
                exit_kind, exit_payload = self.pending_exit
                self.restore_stage = None
                self.pending_exit = None
                if status == Status.FAILURE:
                    err = str(bb.read('error') or '未知错误')
                    s['exposure_restore_error'] = err
                    ctx.events.emit(
                        'error',
                        task_id=bb.read('task_id'),
                        operation='tooloffset_restore_exposure',
                        reason=f'主相机曝光恢复失败，请重启程序：{err}',
                    )
                    if exit_kind == 'done_91':
                        return self._finish_fail(
                            f'主相机曝光恢复失败，请重启程序（{err}）',
                            code='TOOLOFFSET-EXPOSURE-RESTORE',
                            where='90 结束恢复曝光',
                            hint='请重启主程序与父程序，避免后续流程采图曝光异常。',
                        )
                    reason, code, where, hint, is_fail = exit_payload
                    return self._finish_fail(
                        f'{reason}；主相机曝光恢复失败，请重启程序（{err}）',
                        code=code,
                        where=where,
                        hint=f'{hint} 主相机曝光恢复失败，请重启程序。'.strip(),
                        failure=True,
                    )
                s['exposure_restored'] = True
                if exit_kind == 'done_91':
                    return self._finish_triangulation_91()
                reason, code, where, hint, is_fail = exit_payload
                return self._finish_fail(reason, code=code, where=where, hint=hint, failure=is_fail)

            cmd = reader(ctx).poll({'tooloffset_abort', 'abort'})
            if cmd:
                s['commands'].append({'seq': reader(ctx).last_seq, 'command': cmd[0], 'params': cmd[1]})
                s['abort_requested'] = True
                return self.fail('用户放弃标定', code='TOOLOFFSET-ABORTED', where='工具偏移标定', hint='重新从 90 发起标定。')

            if self.stage == 'save_triangulate_exposure':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return status
                if status == Status.FAILURE:
                    return self.fail(
                        '读取主相机初始曝光失败：' + str(bb.read('error')),
                        code='TOOLOFFSET-EXPOSURE',
                        where='90 保存主相机初始曝光',
                        hint='检查主相机连接与曝光参数。',
                    )
                img, meta = bb.read('tooloffset_init_exposure')
                if isinstance(meta, dict) and 'exposure_us' in meta:
                    exp = meta.get('exposure_us')
                    auto = meta.get('exposure_auto')
                    if s.get('cone_depth_mode') and (exp is None or not math.isfinite(exp) or exp <= 0):
                        return self.fail('主相机原曝光回读无效', code='TOOLOFFSET-EXPOSURE',
                                         where='90 保存主相机初始曝光')
                    s['initial_exposure_us'] = float(exp) if exp is not None else None
                    s['initial_exposure_auto'] = auto
                    s['exposure_changed'] = True
                    self.start_call(
                        'camera',
                        {
                            'stage': 'tooloffset',
                            'operation': 'set_exposure',
                            'exposure_us': s['target_exposure_us'],
                            'task_id': bb.read('task_id'),
                        },
                        'tooloffset_set_exposure',
                    )
                    self.stage = 'set_triangulate_exposure'
                    return Status.RUNNING
                if img is None:
                    raise ValueError('读取主相机初始曝光返回无效')
                self.stage = 'settle_triangulate'
                return Status.RUNNING

            if self.stage == 'set_triangulate_exposure':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return status
                if status == Status.FAILURE:
                    return self.fail(
                        '主相机设置标定曝光失败：' + str(bb.read('error')),
                        code='TOOLOFFSET-EXPOSURE',
                        where='90 设置主相机曝光',
                        hint='检查主相机连接与曝光范围。',
                    )
                _, meta = bb.read('tooloffset_set_exposure')
                actual_exp = meta.get('exposure_us') if isinstance(meta, dict) else None
                target_exp = s['target_exposure_us']
                if actual_exp is None or not math.isfinite(actual_exp) or abs(actual_exp - target_exp) > max(0.01, abs(target_exp) * 0.001):
                    return self.fail(
                        f'主相机曝光回读不一致：期望 {target_exp} µs，实际 {actual_exp} µs',
                        code='TOOLOFFSET-EXPOSURE',
                        where='90 曝光回读确认',
                        hint='检查主相机自动曝光是否已关闭及曝光写入权限。',
                    )
                s['current_exposure_us'] = float(actual_exp)
                self.current_view_exposure_us = float(actual_exp)
                self.stage = 'settle_triangulate'
                return Status.RUNNING

            if self.stage == 'settle_triangulate':
                is_cone = bool(s.get('cone_depth_mode'))
                focus_sess = s.get('cone_focus_session') if is_cone else None
                tri = s['tri_session']
                tol = ctx.config.tool_offset['triangulation']['position_tolerance_mm']
                if is_cone:
                    expected = focus_sess.target_pose
                    if expected is None and focus_sess.initial_xy is not None:
                        expected = (*focus_sess.initial_xy, focus_sess.initial_z)
                else:
                    expected = tri.target_pose if tri is not None else s['triangulation_state'].get('first_pose')
                actual = self.settle(target=expected, tol_mm=tol)
                if actual is None:
                    return Status.RUNNING
                res = self.last_settle
                if res is not None:
                    entry = {'task_id': bb.read('task_id'), 'request_func': bb.read('request_func'),
                             'stage': 'cone_focus' if is_cone else 'triangulate', 'actual': list(res.xyz), 'target': list(expected) if expected is not None else None,
                             **res.to_record()}
                    s.setdefault('arrivals', []).append(entry)
                    ctx.events.emit('tooloffset_arrival', **entry)
                if actual is False and (res is None or not res.stable):
                    reason = '90 拍照前模组坐标未停稳' if is_cone else '三角定位拍照前模组坐标未停稳'
                    return self.fail(reason, code='TOOLOFFSET-SETTLE', where='90 坐标稳定检查', hint='检查模组振动、PLC 到位时序与 jitter_tol_mm。')
                actual = res.xyz if res is not None else actual
                self.actual = actual
                if is_cone and not focus_sess.cfg.z_min_mm <= actual[2] <= focus_sess.cfg.z_max_mm:
                    return self.fail(f'90 实测 Z={actual[2]:.6f} mm 超出允许范围',
                                     code='CONEDEPTH-Z-LIMIT', where='90 坐标稳定检查')
                if expected is None:
                    if not is_cone:
                        s['triangulation_state']['first_pose'] = actual
                    expected = actual
                if any(abs(a - b) > tol for a, b in zip(actual, expected)):
                    if is_cone and abs(actual[2] - expected[2]) <= tol:
                        s['cone_warnings'].append(f'90 到位超差：期望 {expected}，实际 {actual}，公差 {tol} mm')
                    else:
                        return self.fail(f'相机到位超差：期望 {expected}，实际 {actual}，公差 {tol} mm', code='TOOLOFFSET-ARRIVAL', where='90 相机到位核对', hint='检查 PLC 运动控制与到位公差。')
                if s.get('exposure_changed'):
                    self.start_call(
                        'camera',
                        {'stage': 'tooloffset', 'operation': 'get_exposure_state', 'task_id': bb.read('task_id')},
                        'tooloffset_view_exposure',
                    )
                    self.stage = 'readback_triangulate_exposure'
                    return Status.RUNNING
                return self._capture_90_frames(focus_sess)

            if self.stage == 'readback_triangulate_exposure':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return status
                if status == Status.FAILURE:
                    return self.fail(
                        '主相机采图前曝光回读失败：' + str(bb.read('error')),
                        code='TOOLOFFSET-EXPOSURE',
                        where='90 视角曝光回读',
                        hint='检查主相机连接与曝光参数。',
                    )
                _, meta = bb.read('tooloffset_view_exposure')
                if isinstance(meta, dict) and 'exposure_us' in meta:
                    actual_exp = meta.get('exposure_us')
                    target_exp = s['target_exposure_us']
                    if actual_exp is None or not math.isfinite(actual_exp) or abs(actual_exp - target_exp) > max(0.01, abs(target_exp) * 0.001):
                        return self.fail(
                            f'主相机曝光回读异常：期望 {target_exp} µs，实际 {actual_exp} µs',
                            code='TOOLOFFSET-EXPOSURE',
                            where='90 视角曝光回读',
                            hint='检查是否被外部预览或自动曝光修改了主相机曝光。',
                        )
                    self.current_view_exposure_us = float(actual_exp)
                    s['current_exposure_us'] = float(actual_exp)
                focus_sess = s.get('cone_focus_session') if s.get('cone_depth_mode') else None
                if focus_sess is not None and (
                    not isinstance(meta, dict) or 'exposure_us' not in meta or meta.get('exposure_auto') not in (None, 0, 'Off')
                ):
                    return self.fail('90 扫描无法确认主相机固定曝光', code='TOOLOFFSET-EXPOSURE',
                                     where='90 视角曝光回读')
                return self._capture_90_frames(focus_sess)

            if self.stage == 'capture_triangulate':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    return self.fail('主相机采图失败：' + str(bb.read('error')), code='CAMERA-CAPTURE', where='90 主相机采图', hint='检查主相机连接与触发。')
                frame = bb.read('tooloffset_image')
                if s.get('cone_depth_mode'):
                    actual_exp = frame[1].get('exposure_us')
                    target_exp = s['target_exposure_us']
                    if actual_exp is None or not math.isfinite(actual_exp) or abs(actual_exp - target_exp) > max(0.01, target_exp * 0.001):
                        return self.fail(f'90 采图曝光变化：期望 {target_exp:g} µs，实测 {actual_exp} µs',
                                         code='TOOLOFFSET-EXPOSURE', where='90 帧曝光回读')
                self.tri_frames.append(frame)
                if len(self.tri_frames) < self.tri_target_frames:
                    self.start_call('camera', {'stage': 'tooloffset', 'task_id': bb.read('task_id')}, 'tooloffset_image')
                    return Status.RUNNING
                if s.get('cone_depth_mode'):
                    focus_sess = s['cone_focus_session']
                    if focus_sess.phase == 'detect':
                        self.start_call('tooloffset', {
                            'operation': 'triangulate_shot',
                            'subdir': 'conedepth',
                            'frames': self.tri_frames,
                            'shot_index': 1,
                            'attempt': 1,
                            'context': ctx,
                            'session': s,
                            'task_id': bb.read('task_id'),
                        }, 'tooloffset_tri_detect')
                        self.stage = 'detect_triangulate'
                        return Status.RUNNING
                    if focus_sess.exposure_us is None:
                        return self._check_cone_exposure(s, focus_sess)
                    return self._start_cone_focus_measurement(s, focus_sess)
                shot_idx = s['triangulation_state']['view_index']
                tri = s.get('tri_session')
                predicted_uv = None
                if tri is not None and tri.tip_est is not None:
                    from nest_clear.tooloffset.triangulation import project_point
                    predicted_uv = project_point(tri.tip_est, self.actual, ctx.calibration)
                self.start_call('tooloffset', {
                    'operation': 'triangulate_shot',
                    'frames': self.tri_frames,
                    'shot_index': shot_idx,
                    'attempt': len(self.tri_attempts) + 1,
                    'predicted_uv': predicted_uv,
                    'context': ctx,
                    'session': s,
                    'task_id': bb.read('task_id'),
                }, 'tooloffset_tri_detect')
                self.stage = 'detect_triangulate'
                return Status.RUNNING

            if self.stage == 'detect_triangulate':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    code = 'CONEDEPTH-CONE-DETECT' if s.get('cone_depth_mode') else 'TOOLOFFSET-DETECT'
                    return self.fail('主相机标定尖检测失败：' + str(bb.read('error')), code=code, where='90 标定尖检测', hint='检查标定尖照明、对焦与相机视野。')
                if s.get('cone_depth_mode'):
                    return self._handle_cone_detect()
                return self._handle_triangulate()

            if self.stage == 'detect_cone_focus':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    return self.fail('标定尖清晰度计算失败：' + str(bb.read('error')), code='CONEDEPTH-FOCUS', where='90 标定尖清晰度扫描', hint='检查主相机照明与锥尖 ROI。')
                return self._handle_cone_focus()

            if self.stage == 'settle_tool':
                is_cone = bool(s.get('cone_depth_mode'))
                in_prefocus = bool(s.get('prefocus_enabled') and not s.get('prefocus_done'))
                prefocus_sess = s.get('prefocus_session') if in_prefocus else None
                align_sess = s.get('align_session')
                approach_sess = s.get('cone_approach_session')
                if is_cone and s['phase'] == 'approaching' and approach_sess is not None:
                    expected = approach_sess.last_target
                elif in_prefocus:
                    expected = prefocus_sess.target if prefocus_sess is not None else None
                else:
                    expected = align_sess.last_target if align_sess is not None else None
                tol = ctx.config.tool_offset['align']['position_tolerance_mm']
                actual = self.settle(target=expected, tol_mm=tol)
                if actual is None:
                    return Status.RUNNING
                res = self.last_settle
                if res is not None:
                    arrival_stage = (
                        'approach' if (is_cone and s['phase'] == 'approaching')
                        else (s['phase'] if in_prefocus else 'tool')
                    )
                    entry = {'task_id': bb.read('task_id'), 'request_func': bb.read('request_func'),
                             'stage': arrival_stage,
                             'actual': list(res.xyz), 'target': list(expected) if expected is not None else None,
                             **res.to_record()}
                    s.setdefault('arrivals', []).append(entry)
                    ctx.events.emit('tooloffset_arrival', **entry)
                if actual is False and (res is None or not res.stable):
                    if is_cone:
                        return self.fail_cone_tool('对刀拍照前模组坐标未停稳', code='TOOLOFFSET-SETTLE', where='100/110 坐标稳定检查')
                    else:
                        where_settle = f"100/110 {'Z 居中' if s['phase'] == 'z_center' else '预对焦'}坐标稳定检查" if in_prefocus else '100/110 坐标稳定检查'
                        return self.fail('对刀拍照前模组坐标未停稳', code='TOOLOFFSET-SETTLE', where=where_settle, hint='检查模组振动、PLC 到位时序与 jitter_tol_mm。')
                actual = res.xyz if res is not None else actual
                self.actual = actual
                if is_cone:
                    cd_cfg = ctx.config.tool_offset.get('cone_depth', {})
                    z_min = float(cd_cfg.get('z_min_mm', -42.0))
                    z_max = float(cd_cfg.get('z_max_mm', 0.0))
                    if not (z_min <= actual[2] <= z_max):
                        return self.fail_cone_tool(
                            f'当前 Z={actual[2]:.3f} mm 超出允许范围 [{z_min:g}, {z_max:g}] mm',
                            code='CONEDEPTH-Z-LIMIT', where='100/110 Z 范围检查',
                        )
                    if expected is not None and any(abs(a - b) > tol for a, b in zip(actual, expected)):
                        s['cone_warnings'].append(f'工具到位超差：期望 {expected}，实际 {actual}，公差 {tol} mm')
                elif in_prefocus and expected is not None:
                    if any(abs(a - b) > tol for a, b in zip(actual, expected)):
                        stage_cn = 'Z 居中' if s['phase'] == 'z_center' else '预对焦'
                        return self.fail(f'{stage_cn}到位超差：期望 {expected}，实际 {actual}，公差 {tol} mm', code='TOOLOFFSET-ARRIVAL', where=f'100/110 {stage_cn}到位核对', hint='检查 PLC 运动控制与到位公差。')
                elif align_sess is not None and align_sess.last_target is not None:
                    if any(abs(a - b) > tol for a, b in zip(actual, align_sess.last_target)):
                        return self.fail(f'工具到位超差：期望 {align_sess.last_target}，实际 {actual}，公差 {tol} mm', code='TOOLOFFSET-ARRIVAL', where='100/110 工具到位核对', hint='检查 PLC 运动控制与到位公差。')
                from nest_clear.baseline.runout import FRAME_COUNT
                self.align_std_recaptures = 0
                self.align_expected_target = expected if expected is not None else actual
                frames_per_view = (
                    prefocus_sess.cfg.scan_frames_per_view
                    if (in_prefocus and prefocus_sess is not None and prefocus_sess.stage in ('scan_x', 'scan_y'))
                    else FRAME_COUNT
                )
                self.start_call('calib_camera', {
                    'task_id': bb.read('task_id'),
                    'request_func': bb.read('request_func'),
                    'actual': actual,
                    'target': self.align_expected_target,
                    'iteration': s['shots'] + 1,
                    'frames_per_view': frames_per_view,
                    'capture_after': time.monotonic(),
                }, 'tooloffset_calib_images')
                self.stage = 'capture_tool'
                return Status.RUNNING

            if self.stage == 'capture_tool':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    if s.get('cone_depth_mode'):
                        return self.fail_cone_tool('对刀相机采图失败：' + str(bb.read('error')), code='CALIB-CAMERA-CAPTURE', where='100/110 对刀相机采图')
                    return self.fail('对刀相机采图失败：' + str(bb.read('error')), code='CALIB-CAMERA-CAPTURE', where='100/110 对刀相机采图', hint='检查正面/侧面相机连接与触发。')
                if s.get('cone_depth_mode') and s['phase'] == 'approaching':
                    self.start_call('tooloffset', {
                        'operation': 'cone_approach_step',
                        'images': bb.read('tooloffset_calib_images'),
                        'actual': self.actual,
                        'step_index': s['shots'] + 1,
                        'context': ctx,
                        'session': s,
                        'approach_session': s['cone_approach_session'],
                        'task_id': bb.read('task_id'),
                    }, 'tooloffset_cone_approach')
                    self.stage = 'detect_cone_approach'
                    return Status.RUNNING
                from nest_clear.tooloffset.alignment import ToolAlignmentSession

                if s['align_session'] is None:
                    from nest_clear.baseline.session import station_scales_um_per_px
                    tc = ctx.config.tool_calibration
                    target_xy = (0.0, 0.0) if s.get('cone_depth_mode') else s['triangulation_state']['target_xy']
                    s['align_session'] = ToolAlignmentSession(
                        s['tool'],
                        target_xy,
                        None,
                        ctx.config.tool_offset['align'],
                        station_xy_half_mm=tc.station_xy_half_mm,
                        station_z_max_mm=tc.station_z_max_mm,
                        scales_um_per_px=station_scales_um_per_px(view_settings()),
                    )
                if s.get('prefocus_enabled') and not s.get('prefocus_done'):
                    if s['prefocus_session'] is None:
                        from nest_clear.baseline.session import station_scales_um_per_px
                        from nest_clear.tooloffset.prefocus import ToolPrefocusSearch
                        tc = ctx.config.tool_calibration
                        scales = station_scales_um_per_px(view_settings())
                        mm_per_px = {name: scale / 1000.0 for name, scale in scales.items()}
                        pf_cfg = ctx.config.tool_offset.get('prefocus', {})
                        s['prefocus_session'] = ToolPrefocusSearch(
                            tc.auto_baseline,
                            align_clearance_mm=float(ctx.config.tool_offset['align']['align_clearance_mm']),
                            focus_ratio=float(pf_cfg.get('focus_ratio', 0.7)),
                            skip_edge_px=float(pf_cfg.get('skip_edge_px', 3.0)),
                            mm_per_px=mm_per_px,
                            station_xy_half_mm=tc.station_xy_half_mm,
                            station_z_max_mm=tc.station_z_max_mm,
                        )
                    self.start_call('tooloffset', {
                        'operation': 'prefocus_step',
                        'subdir': 'tooloffset',
                        'cone_depth_mode': False,
                        'images': bb.read('tooloffset_calib_images'),
                        'actual': self.actual,
                        'step_index': s['shots'] + 1,
                        'context': ctx,
                        'session': s,
                        'prefocus_session': s['prefocus_session'],
                        'align_session': s['align_session'],
                        'task_id': bb.read('task_id'),
                    }, 'tooloffset_prefocus_step')
                    self.stage = 'detect_prefocus'
                    return Status.RUNNING
                self.start_call('tooloffset', {
                    'operation': 'align_step',
                    'subdir': 'conedepth' if s.get('cone_depth_mode') else 'tooloffset',
                    'cone_depth_mode': bool(s.get('cone_depth_mode')),
                    'images': bb.read('tooloffset_calib_images'),
                    'actual': self.actual,
                    'step_index': s['shots'] + 1,
                    'context': ctx,
                    'session': s,
                    'align_session': s['align_session'],
                    'task_id': bb.read('task_id'),
                }, 'tooloffset_align_step')
                self.stage = 'detect_tool'
                return Status.RUNNING

            if self.stage == 'detect_prefocus':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    stage_cn = 'Z 居中' if s['phase'] == 'z_center' else '预对焦'
                    return self.fail(f'{stage_cn}检测或计算失败：' + str(bb.read('error')), code='TOOLOFFSET-PREFOCUS', where=f'100/110 {stage_cn}', hint='检查对刀相机背光、对焦与工具位置。')
                return self._handle_tool_prefocus()

            if self.stage == 'detect_tool':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    if s.get('cone_depth_mode'):
                        return self.fail_cone_tool('对刀相机检测或计算失败：' + str(bb.read('error')), code='CONEDEPTH-ALIGN-DETECT', where='100/110 图像检测')
                    return self.fail('对刀相机检测或计算失败：' + str(bb.read('error')), code='TOOLOFFSET-ALIGN-DETECT', where='100/110 图像检测', hint='检查对刀相机背光与工具位置。')
                return self._handle_tool_align()

            if self.stage == 'detect_cone_approach':
                status = self.tick_call()
                if status == Status.RUNNING:
                    return Status.RUNNING
                if status == Status.FAILURE:
                    return self.fail_cone_tool('Z 逼近检测或计算失败：' + str(bb.read('error')), code='CONEDEPTH-APPROACH-DETECT', where='100/110 Z 逼近')
                return self._handle_cone_approach()

            if self.stage == 'verify_130':
                try:
                    res = self.step_settle('tooloffset_130_actual')
                except ValueError as exc:
                    return self.fail('读取 PLC 130 实时坐标失败：' + str(exc), code='COMM-READ', where='130 实时坐标读取', hint='检查 PLC 连接与寄存器 40911–40915。')
                if res is None:
                    return Status.RUNNING
                entry = {
                    'task_id': bb.read('task_id'),
                    'request_func': bb.read('request_func'),
                    'stage': 'verify_130',
                    'actual': list(res.xyz),
                    'target': list(s['p_final']),
                    **res.to_record(),
                }
                s.setdefault('arrivals', []).append(entry)
                ctx.events.emit('tooloffset_arrival', **entry)
                if not res.stable:
                    return self.fail(
                        f'130 实时坐标未稳定（{format_settle_diagnostic(res)}）',
                        code='TOOLOFFSET-SETTLE', where='130 最终坐标核对',
                    )
                return self._handle_verify_130(res)

            raise ValueError(f'未知工具偏移阶段 {self.stage}')
        except GuardError as exc:
            return self.fail(exc.what, code=exc.code, where=exc.where, hint=exc.hint)
        except Exception as exc:
            logging.getLogger(__name__).exception('工具偏移标定异常')
            return self.fail(str(exc))

    def _handle_triangulate(self):
        from nest_clear.tooloffset.triangulation import TriangulationSession

        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session')
        det = bb.read('tooloffset_tri_detect')
        bb.write('raw_path', det.get('raw_path'), self.name)
        s['shots'] += 1
        state = s['triangulation_state']
        shot_idx = state['view_index']
        attempt = {
            'attempt': len(self.tri_attempts) + 1,
            'pose': self.actual,
            'exposure_us': self.current_view_exposure_us,
            **det,
        }
        self.tri_attempts.append(attempt)
        logging.getLogger(__name__).info(
            '三角定位第 %d 视角（第 %d 次）：回读曝光=%s µs，画面均值=%s，成功=%d/%d',
            shot_idx,
            attempt['attempt'],
            attempt['exposure_us'],
            f"{det.get('image_mean'):.2f}" if det.get('image_mean') is not None else '—',
            det.get('success_count', 0),
            det.get('frame_count', 0),
        )
        reason = det['reason']
        tri = s['tri_session']
        if det['ok']:
            if tri is None:
                tri = s['tri_session'] = TriangulationSession(
                    ctx.calibration, state['first_pose'], det['size'], ctx.config.tool_offset['triangulation'],
                )
            reason = tri.exclusion_reason(det['uv'], det['std_uv'])
        view = {
            **attempt,
            'index': shot_idx,
            'attempts': self.tri_attempts,
            'ok': not reason,
            'reason': reason,
        }
        if shot_idx == len(state['views']):
            state['views'][-1] = view
        else:
            state['views'].append(view)
        s['triangulation_record'] = {'views': state['views'], 'result': state}
        if not det['ok']:
            if len(self.tri_attempts) == 1:
                self.samples, self.round, self.next_read = [], 0, 0.0
                self.stage = 'settle_triangulate'
                self.publish('triangulate', f'视角 {shot_idx} 识别仅成功 {det["success_count"]}/{det["frame_count"]} 帧，原位重拍')
                return Status.RUNNING
            reason = f'原位重拍后仍识别不足：{reason}'
            view['reason'] = reason
            view['ok'] = False
            if tri is None:
                tri = s['tri_session'] = TriangulationSession(
                    ctx.calibration, state['first_pose'], det['size'], ctx.config.tool_offset['triangulation'],
                )
            step = tri.add_failed_observation(self.actual, reason)
        else:
            step = tri.add_observation(
                self.actual,
                det['uv'],
                frame_std_uv=det['std_uv'],
                quality=det['quality'],
                raw_path=det['raw_path'],
                overlay_path=det['overlay_path'],
            )
        state['effective_views'] = len(tri.views)
        state['skipped_poses'] = tri.skipped_poses
        state['used_view_indices'] = [v.index for v in tri.views]
        result = tri.result
        if result is not None:
            state.update({
                'xyz': result.tip_xyz_mm,
                'target_xy': result.target_xy_mm,
                'max_residual_mm': result.max_residual_mm,
                'rms_residual_mm': result.rms_residual_mm,
                'max_baseline_ratio': result.max_baseline_ratio,
                'max_angle_deg': math.degrees(result.max_angle_rad),
                'ray_residuals_mm': result.ray_residuals_mm,
                'reproj_errors_px': [v if math.isfinite(v) else None for v in result.reproj_errors_px],
                'xy_loo_max_mm': result.xy_loo_max_mm,
                'xy_loo_deltas_mm': result.xy_loo_deltas_mm,
                'xy_stable': result.xy_stable,
                'accepted': result.ok,
                'reason': result.reason,
            })
        if step == 'failed':
            return self.fail(
                tri.failure or '三角定位失败',
                code='TOOLOFFSET-TRIANGULATION',
                where='主相机三角定位',
                hint='检查 camera.yaml 标定精度、标定尖视野和模组实际拍照坐标。',
            )
        if step == 'move':
            target = tri.target_pose
            detail = reason or (result.reason if result else '') or '采图完成'
            self.publish('triangulate', f'视角 {shot_idx}：{detail}，等待移至下一视角', next_camera_xyz=target)
            return self.set_reply(90, {'scan_xyz': target})
        restoring = self._begin_restore('done_91', None)
        if restoring is not None:
            return restoring
        return self._finish_triangulation_91()

    def _conedepth_dir(self, s):
        if self.ctx.events.run_directory is None:
            return None
        return self.ctx.events.run_directory / 'conedepth' / s['directory']

    def _publish_cone_failure(self, s, reason):
        if not s or not s.get('cone_depth_mode'):
            return
        if s['phase'] == 'cone_focus':
            focus = s.get('cone_focus_session')
            if focus is not None:
                try:
                    self._save_cone_focus_artifacts(s, focus, failure=reason)
                except (OSError, TypeError, ValueError):
                    logging.getLogger(__name__).exception('保存标定尖清晰度失败记录出错')
            self._publish_cone_curve(s, filename='focus_curve.png', focus_failure=reason)
        elif s['phase'] == 'approaching':
            self._publish_cone_curve(s, filename='approach_fit.png', approach_failure=reason)

    def _publish_cone_curve(self, s, *, filename=None, focus_failure=None, approach_failure=None):
        try:
            focus = s.get('cone_focus_session')
            approach = s.get('cone_approach_session')
            image = render_cone_depth_plot(
                search_rows=focus.search_rows if focus else (),
                medium_rows=focus.medium_rows if focus else (),
                fine_rows=focus.fine_rows if focus else (),
                config=focus.cfg if focus else self.ctx.config.tool_offset.get('cone_depth'),
                focus_z=s.get('z_cone_cam'),
                tenengrad_fit=((focus.fine_fit or {}).get('tenengrad') or focus.medium_fit) if focus else None,
                focus_uncertainty=(focus.fine_fit or {}).get('z_uncertainty_mm') if focus else None,
                focus_failure=focus_failure,
                approach_stops=approach.stops if approach else (),
                approach_fit=s.get('cone_approach_fit'),
                approach_failure=approach_failure,
            )
        except Exception:
            logging.getLogger(__name__).exception('生成标定尖下针曲线图失败')
            return

        try:
            write_live(self.ctx.events.directory, 'tooloffset_cone_curve', image)
        except Exception:
            logging.getLogger(__name__).exception('写标定尖下针实时曲线失败')

        if filename is None:
            return
        try:
            directory = self._conedepth_dir(s)
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / filename
                if not cv2.imwrite(str(path), image):
                    raise OSError(f'保存曲线图失败：{path}')
        except Exception:
            logging.getLogger(__name__).exception('保存标定尖下针曲线图失败')

        publisher = calibration_publisher(self.ctx)
        if publisher is None:
            return
        if filename == 'approach_fit.png':
            status = '失败' if approach_failure else '完成'
            publisher.publish('main', image, title=f"工具{s['tool']} 标定尖下针 逼近外推{status}",
                              batch_id=f"conedepth-{s['directory']}-approach-result")
        elif filename == 'focus_curve.png':
            # 选帧读图安排在现有归档 flush 之后，避免复用的 I/O 池拖延 91。
            s['focus_push_curve'] = image, focus_failure

    def _push_cone_focus_result(self, s):
        outcome = s.pop('focus_push_curve', None)
        frames = s.pop('focus_push_frames', [])
        publisher = calibration_publisher(self.ctx)
        if outcome is None or publisher is None or s.get('focus_push_done'):
            return
        s['focus_push_done'] = True
        curve, failure = outcome
        status = '失败' if failure else '完成'
        batch = f"conedepth-{s['directory']}-focus"
        title = f'标定尖下针 清晰度扫描{status}'
        peak = s.get('z_cone_cam')
        if peak is None:
            fit = s['cone_focus_session'].fine_fit if s.get('cone_focus_session') else None
            peak = (fit or {}).get('z_cone_cam')
        def push():
            if peak is not None:
                frames.sort(key=lambda frame: abs(frame[0] - peak))
            else:
                frames.sort(key=lambda frame: frame[1] if frame[1] is not None and math.isfinite(frame[1]) else -math.inf,
                            reverse=True)
            for z, _, rendered in frames:
                stored = rendered.result()
                if stored is None:
                    continue
                if isinstance(stored, Path):
                    image = cv2.imread(str(stored), cv2.IMREAD_COLOR)
                else:
                    image = cv2.imdecode(stored, cv2.IMREAD_COLOR)
                if image is not None:
                    label = '峰位帧' if peak is not None else '最高实测帧'
                    publisher.publish('cam1', image, title=f'{title} {label} Z={z:.3f} mm', batch_id=batch)
                    break
            publisher.publish('cam2', curve, title=f'{title} 曲线', batch_id=batch)

        submit = getattr(self.ctx.events, 'submit_tooloffset_image', None)
        if frames and submit and submit(push, label='标定尖下针清晰度结论') is not None:
            return
        publisher.publish('cam2', curve, title=f'{title} 曲线', batch_id=batch)

    def _capture_90_frames(self, focus):
        self.tri_frames = []
        self.tri_target_frames = self.ctx.config.tool_offset['triangulation']['frames_per_shot']
        if focus is not None:
            self.tri_target_frames = focus.cfg.frames_per_step
            if focus.phase == 'detect':
                self.tri_target_frames = max(
                    5, self.tri_target_frames, self.ctx.config.tool_offset['triangulation']['frames_per_shot'],
                )
        self.start_call('camera', {'stage': 'tooloffset', 'task_id': self._blackboard.read('task_id')}, 'tooloffset_image')
        self.stage = 'capture_triangulate'
        return Status.RUNNING

    def _check_cone_exposure(self, s, focus):
        cfg = focus.cfg
        frames = self.tri_frames[:cfg.frames_per_step]
        saturation = max(
            float(cone_saturation_mask(extract_cone_roi(item[0], focus.roi_center_uv, cfg.roi_radius_px)[0],
                                       cfg.saturation_level).mean())
            for item in frames
        )
        exposure = s['current_exposure_us']
        focus.saturated_fraction = saturation
        state = s['cone_focus_state']
        state.update(exposure_us=exposure, saturated_fraction=saturation, exposure_tries=focus.exposure_tries)
        if saturation > cfg.sat_max_fraction:
            if exposure > cfg.exposure_min_us and focus.exposure_tries < cfg.exposure_max_tries:
                focus.exposure_tries += 1
                factor = min(0.8, max(0.25, cfg.sat_max_fraction / saturation))
                s['target_exposure_us'] = max(cfg.exposure_min_us, round(exposure * factor))
                self.start_call('camera', {
                    'stage': 'tooloffset',
                    'operation': 'set_exposure',
                    'exposure_us': s['target_exposure_us'],
                    'task_id': self._blackboard.read('task_id'),
                }, 'tooloffset_set_exposure')
                self._settler = None
                self.stage = 'set_triangulate_exposure'
                self.publish('cone_focus', f'锥尖 ROI 饱和 {saturation:.2%}，曝光降至 {s["target_exposure_us"]:g} µs 后重拍')
                return Status.RUNNING
            focus.exposure_warning = f'锥尖 ROI 饱和 {saturation:.2%} > {cfg.sat_max_fraction:.2%}（曝光 {exposure:g} µs），继续扫描'
            s['cone_warnings'].append(focus.exposure_warning)
        focus.exposure_us = exposure
        state['exposure_warning'] = focus.exposure_warning
        return self._start_cone_focus_measurement(s, focus)

    def _start_cone_focus_measurement(self, s, focus):
        self.start_call('tooloffset', {
            'operation': 'cone_focus_shot',
            'frames': self.tri_frames[:focus.cfg.frames_per_step],
            'center_uv': focus.roi_center_uv,
            'z_actual': self.actual[2],
            'step_index': len(focus.rows) + 1,
            'pass_name': focus.phase,
            'context': self.ctx,
            'session': s,
            'task_id': self._blackboard.read('task_id'),
        }, 'tooloffset_cone_focus')
        self.stage = 'detect_cone_focus'
        return Status.RUNNING

    def _save_cone_focus_artifacts(self, s, focus_sess, *, failure=None):
        d = self._conedepth_dir(s)
        if d is None:
            return
        if focus_sess.rows:
            write_cone_depth_curve_csv(d, focus_sess.rows)
        write_cone_depth_json(d, 'focus_fit.json', {
            'phase': 'failed' if failure else focus_sess.phase,
            'center_xy_mm': list(focus_sess.initial_xy) if focus_sess.initial_xy else None,
            'initial_z_mm': focus_sess.initial_z,
            'roi_center_uv': list(focus_sess.roi_center_uv) if focus_sess.roi_center_uv else None,
            'z_cone_cam_mm': None if failure else focus_sess.z_cone_cam,
            'z_uncertainty_mm': (focus_sess.fine_fit or {}).get('z_uncertainty_mm'),
            'failure': failure or focus_sess.failure,
            'primary_metric': 'tenengrad',
            'erf_usage': '仅参考',
            'exposure_us': focus_sess.exposure_us,
            'saturated_fraction': focus_sess.saturated_fraction,
            'exposure_tries': focus_sess.exposure_tries,
            'exposure_warning': focus_sess.exposure_warning,
            'medium_fit': focus_sess.medium_fit,
            'fine_fit': focus_sess.fine_fit,
            'search_count': len(focus_sess.search_rows),
            'medium_count': len(focus_sess.medium_rows),
            'fine_count': len(focus_sess.fine_rows),
            'fine_expanded': focus_sess.fine_expanded,
        })

    def _reply_cone_scan_move(self, focus_sess, message):
        target = focus_sess.target_pose
        initial_xy = focus_sess.initial_xy
        cfg = focus_sess.cfg
        # PLC 坐标使用 REAL32，检查目标及其编码后的值。
        if initial_xy is None or not (
            math.dist(target[:2], initial_xy) <= 0.001
            and math.dist(tuple(decode_real32(encode_real32(v)) for v in target[:2]), initial_xy) <= 0.001
        ):
            return self.fail(
                f'90 扫描目标 XY {target[:2]} 超出首个 90 到位 XY {initial_xy} 的 0.001 mm 公差',
                code='CONEDEPTH-XY-GUARD', where='90 标定尖扫描坐标检查',
            )
        z = target[2]
        if not (
            cfg.z_min_mm <= z <= cfg.z_max_mm
            and cfg.z_min_mm <= decode_real32(encode_real32(z)) <= cfg.z_max_mm
        ):
            return self.fail(
                f'90 扫描目标 Z={z} mm 超出允许范围 [{cfg.z_min_mm}, {cfg.z_max_mm}] mm',
                code='CONEDEPTH-Z-LIMIT', where='90 标定尖扫描坐标检查',
            )
        self.publish('cone_focus', message, next_camera_xyz=target)
        return self.set_reply(90, {'scan_xyz': target})

    def _handle_cone_detect(self):
        bb = self._blackboard
        s = bb.read('tooloffset_session')
        det = bb.read('tooloffset_tri_detect')
        bb.write('raw_path', det.get('raw_path'), self.name)
        s['shots'] += 1
        focus_sess = s['cone_focus_session']
        if not det['ok']:
            return self.fail(
                det.get('reason') or '首个 90 未能识别标定锥尖',
                code='CONEDEPTH-CONE-DETECT',
                where='90 标定锥尖识别',
                hint='检查标定锥尖照明、主相机曝光与视野。',
            )
        tip_uv = next((frame['uv'] for frame in det['frames'] if frame['ok']), det['uv'])
        focus_sess.start_search(self.actual, tip_uv, det['size'])
        s['cone_focus_state'].update({
            'subphase': 'search',
            'initial_tip_uv': list(tip_uv),
            'roi_center_uv': list(focus_sess.roi_center_uv),
        })
        return self._check_cone_exposure(s, focus_sess)

    def _handle_cone_focus(self):
        bb = self._blackboard
        s = bb.read('tooloffset_session')
        res = bb.read('tooloffset_cone_focus')
        s['shots'] += 1
        focus_sess = s['cone_focus_session']
        metrics = res['metrics']
        step = focus_sess.add_scan_sample(
            self.actual, metrics, roi_center_uv=res['roi_center_uv'], track_ok=res['track_ok'],
            raw_paths=res.get('raw_paths', ()), overlay_path=res.get('overlay_path'),
        )
        state = s['cone_focus_state']
        fine_fit = focus_sess.fine_fit or {}
        state.update({
            'subphase': focus_sess.phase,
            'search_count': len(focus_sess.search_rows),
            'medium_count': len(focus_sess.medium_rows),
            'fine_count': len(focus_sess.fine_rows),
            'last_z_mm': float(self.actual[2]),
            'last_tenengrad': metrics.get('tenengrad'),
            'last_erf_width_px': metrics.get('erf_width_px'),
            'roi_center_uv': list(focus_sess.roi_center_uv),
            'track_ok': res['track_ok'],
            'medium_fit': focus_sess.medium_fit,
            'fine_fit': focus_sess.fine_fit,
            'z_cone_cam_mm': focus_sess.z_cone_cam,
            'z_uncertainty_mm': fine_fit.get('z_uncertainty_mm'),
            'erf_z_peak': fine_fit.get('erf', {}).get('z_peak'),
            'tenengrad_z_peak': (fine_fit.get('tenengrad') or focus_sess.medium_fit or {}).get('z_peak'),
        })
        if step == 'failed':
            return self.fail(
                focus_sess.failure,
                code='CONEDEPTH-FOCUS-RANGE' if '清晰度峰在 Z 范围外' in focus_sess.failure else 'CONEDEPTH-FOCUS',
                where='90 标定尖清晰度扫描',
                hint=f'检查锥尖高度、镜头工作距离、画面稳定性及 Z 范围 {focus_sess.cfg.z_min_mm:g}~{focus_sess.cfg.z_max_mm:g} mm。',
            )
        if step == 'move':
            self._publish_cone_curve(s)
            target = focus_sess.target_pose
            return self._reply_cone_scan_move(
                focus_sess,
                f"标定尖清晰度{CONE_FOCUS_PHASE_NAMES[focus_sess.phase]}（Z={self.actual[2]:.3f}→{target[2]:.3f} mm）",
            )

        # done -> 写曲线与拟合，恢复曝光后回 91
        s['z_cone_cam'] = focus_sess.z_cone_cam
        self._publish_cone_curve(s, filename='focus_curve.png')
        self._save_cone_focus_artifacts(s, focus_sess)
        restoring = self._begin_restore('done_91', None)
        if restoring is not None:
            return restoring
        return self._finish_triangulation_91()

    def _finish_cone_approach_decision(self, decision):
        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session')
        tool = s['tool']
        approach = s['cone_approach_session']
        if decision['status'] == 'z_out_of_range':
            return self.fail_cone_tool(
                decision['reason'], code='CONEDEPTH-Z-LIMIT', where=f'工具 {tool} Z 逼近范围检查',
            )
        if decision['status'] == 'collision':
            return self.fail_cone_tool(
                decision['reason'], code='CONEDEPTH-COLLISION', where=f'工具 {tool} Z 逼近防撞检查',
            )
        if decision['status'] == 'move':
            target = tuple(float(v) for v in decision['target'])
            previous_stops = (s.get('cone_approach_state') or {}).get('stops_collected', 0)
            if len(approach.stops) > previous_stops:
                self._publish_cone_curve(s)
            s['cone_approach_state'] = {
                'step': len(approach.steps),
                'stops_collected': decision['stops_collected'],
                'stops_total': len(approach.targets),
                'current_gap_mm': decision['current_gap_mm'],
                'predicted_gap_mm': decision['predicted_gap_mm'],
                'target_stop_gap_mm': decision['target_stop_gap_mm'],
            }
            self.publish(
                'approaching',
                f"工具 {tool} Z 逼近（当前保守间隙 {decision['current_gap_mm']:.3f} mm，预测 {decision['predicted_gap_mm']:.3f} mm，已采 {decision['stops_collected']}/{len(approach.targets)} 点）",
            )
            reply_func = 100 if tool == 1 else 110
            return self.set_reply(reply_func, {f'calibration{tool}_xyz': target})

        # done -> 回 111/121，等待 130
        fit = decision['fit']
        s['phase'] = 'wait_130'
        s['p_final'] = list(decision['p_final'])
        s['cone_approach_fit'] = fit
        s['cone_approach_stops'] = decision['stops']
        self._publish_cone_curve(s, filename='approach_fit.png')
        s['cone_warnings'].extend(decision.get('warnings') or [])
        s['cone_approach_state'] = {
            'step': len(approach.steps),
            'stops_collected': len(decision['stops']),
            'stops_total': len(approach.targets),
            'z_touch_mm': fit['z_touch_mm'],
            'z_touch_front_mm': fit['z_touch_front_mm'],
            'z_touch_side_mm': fit['z_touch_side_mm'],
            'view_diff_mm': fit['view_diff_mm'],
            'note': decision.get('note', ''),
        }
        d = self._conedepth_dir(s)
        if d is not None:
            write_cone_depth_json(d, 'approach.json', {
                'tool': tool,
                'p0_xyz_mm': s.get('p0'),
                'p_approach_start_xyz_mm': list(approach.p_start) if approach.p_start else None,
                'p_final_xyz_mm': s['p_final'],
                'fit': fit,
                'stops': decision['stops'],
                'steps': approach.steps,
                'warnings': s['cone_warnings'],
            })
        self.publish(
            'wait_130',
            f"工具 {tool} Z 逼近完成：Z_touch={fit['z_touch_mm']:.4f} mm（正面 {fit['z_touch_front_mm']:.4f} / 侧面 {fit['z_touch_side_mm']:.4f}，差 {fit['view_diff_mm']:+.4f} mm），等待 130 核对",
        )
        return self.set_reply(111 if tool == 1 else 121)

    def _handle_cone_approach(self):
        bb = self._blackboard
        s = bb.read('tooloffset_session')
        res = bb.read('tooloffset_cone_approach')
        s['shots'] += 1
        s['cone_warnings'].extend(res.get('warnings') or [])
        if not res.get('ok'):
            return self.fail_cone_tool(
                res.get('reason') or 'Z 逼近未能同时识别工具尖与标定尖',
                code='CONEDEPTH-SIDE-DETECT',
                where=f"工具 {s['tool']} Z 逼近识别（第 {s['shots']} 步）",
            )
        return self._finish_cone_approach_decision(res['decision'])

    def _handle_tool_prefocus(self):
        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session')
        res = bb.read('tooloffset_prefocus_step')
        pf = s['prefocus_session']
        tool = s['tool']

        record = s.get('prefocus_record') or {'steps': []}
        s['prefocus_record'] = record
        if res.get('step_entry') is not None:
            record['steps'].append(res['step_entry'])
        record.update({
            'initial_xyz': list(pf.initial) if pf.initial is not None else None,
            'initial_focus_ok': pf.initial_focus_ok,
            'skipped_initial_xy': pf.skipped_initial_xy,
            'z_centered': pf.z_centered,
            'refocused_after_z': pf.refocused_after_z,
            'lift_count': pf.lift_count,
            'moves': pf.moves,
        })

        s['prefocus_state'] = {
            'step': len(record['steps']),
            'phase': res.get('phase', 'prefocus'),
            'stage': res.get('stage_label', '预对焦'),
            'substage': res.get('substage'),
            'accepted': bool(res.get('accepted')),
            'views': res.get('views', {}),
            'gap_mm': res.get('gap_mm'),
            'predicted_gap_mm': res.get('predicted_gap_mm'),
            'target_xyz': res.get('target'),
            'lifted': res.get('lift_info') is not None,
            'overlay_paths': res.get('overlay_paths', {}),
        }
        ctx.events.emit(
            'tooloffset_prefocus',
            task_id=bb.read('task_id'),
            tool=tool,
            phase=res.get('phase', 'prefocus'),
            stage=res.get('stage_label', '预对焦'),
            substage=res.get('substage'),
            actual_xyz=list(self.actual),
            target_xyz=res.get('target'),
            accepted=bool(res.get('accepted')),
            views=res.get('views', {}),
            gap_mm=res.get('gap_mm'),
            predicted_gap_mm=res.get('predicted_gap_mm'),
            lifted=res.get('lift_info') is not None,
        )

        if not res.get('ok'):
            stage_label = res.get('stage_label') or '预对焦'
            is_collision = res.get('guard_error_kind') == '间隙不足'
            return self.fail(
                res.get('reason') or f'{stage_label}失败',
                code='TOOLOFFSET-COLLISION' if is_collision else 'TOOLOFFSET-PREFOCUS',
                where=f'工具 {tool} {stage_label}',
                hint='检查工具高度、标定尖间隙、对刀相机背光与镜头对焦。',
            )

        if res.get('done'):
            s['prefocus_done'] = True
            record['final_xyz'] = list(pf.best.xyz) if pf.best is not None else list(self.actual)
            s['prefocus_state']['done'] = True
            bb.write('tooloffset_align_step', res['align_result'], self.name)
            return self._handle_tool_align()

        s['shots'] += 1
        target = tuple(float(v) for v in res['target'])
        s['phase'] = res.get('phase') or 'prefocus'
        stage_label = res.get('stage_label') or '预对焦'
        lift_info = res.get('lift_info')
        views = res.get('views') or {}
        f_val = views.get('front', {}).get('focus')
        s_val = views.get('side', {}).get('focus')
        sharp_txt = f"清晰度 正={f_val:.1f}/侧={s_val:.1f}" if (f_val is not None and s_val is not None) else '清晰度测量中'
        if lift_info is not None:
            msg = (
                f"工具 {tool} {stage_label}{lift_info['reason']}（Z {self.actual[2]:.3f}→{target[2]:.3f} mm，"
                f"预测间隙 {lift_info['predicted_gap_before_lift_mm']:.3f}→{lift_info['predicted_gap_mm']:.3f} mm）"
            )
        else:
            msg = (
                f"工具 {tool} {stage_label} 第 {pf.moves} 步（{sharp_txt}，"
                f"目标 {[round(v, 3) for v in target]}）"
            )
        self.publish(s['phase'], msg)
        reply_func = 100 if tool == 1 else 110
        return self.set_reply(reply_func, {f'calibration{tool}_xyz': target})

    def _handle_tool_align(self):
        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session')
        res = bb.read('tooloffset_align_step')
        s['shots'] += 1
        is_cone = bool(s.get('cone_depth_mode'))
        if is_cone:
            s['cone_warnings'].extend(res.get('warnings') or [])
        align = s['align_session']
        if s['p0'] is None and align.p0 is not None:
            s['p0'] = list(align.p0)

        round_entry = {
            'step': s['shots'],
            'actual_xyz': list(self.actual),
            'tool_points': res.get('tool_points', {}),
            'ref_points': res.get('ref_points', {}),
            'raw_paths': res.get('raw_paths', {}),
            'overlay_paths': res.get('overlay_paths', {}),
            'per_view_delta': res.get('per_view_delta', {}),
            'per_view_gap': res.get('per_view_gap', {}),
            'decision': res.get('decision'),
        }
        record = s.get('alignment_record') or {'rounds': []}
        s['alignment_record'] = record
        record['rounds'].append(round_entry)
        if align.jacobian_fit_info:
            record['jacobians'] = align.jacobian_fit_info
        s['alignment_state'] = {
            'step': s['shots'],
            'probe_step': align.probe_index,
            'align_iteration': align.align_iteration,
            'delta_xy_mm': list(align.last_delta_xy) if align.last_delta_xy else None,
            'gap_mm': align.last_gap_mm,
            'predicted_gap_mm': align.last_predicted_gap_mm,
            'jacobians': align.jacobian_fit_info or None,
            'tool_points': res.get('tool_points', {}),
            'ref_points': res.get('ref_points', {}),
            'overlay_paths': res.get('overlay_paths', {}),
        }

        if not res.get('ok'):
            if is_cone:
                return self.fail_cone_tool(
                    res.get('reason') or '对刀相机未能同时识别工具尖与标定尖',
                    code='CONEDEPTH-SIDE-DETECT',
                    where=f"工具 {s['tool']} 对刀识别（第 {s['shots']} 步）",
                )
            from nest_clear.baseline.runout import (
                FRAME_COUNT,
                STD_EXCEED_MAX_RECAPTURES,
                format_std_recapture_failure,
                is_std_exceed_only,
            )
            measurements = tuple(
                m for m in (res.get('tool_measurement'), res.get('ref_measurement')) if m is not None
            ) or ({'reason': res.get('reason')},)
            reason = res.get('reason') or '对刀相机未能同时识别工具尖与标定尖'
            if is_std_exceed_only(*measurements):
                recaptures = getattr(self, 'align_std_recaptures', 0)
                if recaptures < STD_EXCEED_MAX_RECAPTURES:
                    self.align_std_recaptures = recaptures + 1
                    logging.getLogger(__name__).warning(
                        '工具 %s 对刀识别五帧标准差超限，原位重拍第 %d/%d 次：%s',
                        s['tool'], self.align_std_recaptures, STD_EXCEED_MAX_RECAPTURES, reason,
                    )
                    ctx.events.emit(
                        'tooloffset_std_recapture',
                        task_id=bb.read('task_id'),
                        tool=s['tool'],
                        step=s['shots'],
                        attempt=self.align_std_recaptures,
                        max_recaptures=STD_EXCEED_MAX_RECAPTURES,
                        reason=reason,
                    )
                    self.publish(
                        s['phase'],
                        f"工具 {s['tool']} 五帧标准差超限，原位重拍第 {self.align_std_recaptures}/{STD_EXCEED_MAX_RECAPTURES} 次",
                    )
                    self.start_call('calib_camera', {
                        'task_id': bb.read('task_id'),
                        'request_func': bb.read('request_func'),
                        'actual': self.actual,
                        'target': getattr(self, 'align_expected_target', self.actual),
                        'iteration': s['shots'] + 1,
                        'frames_per_view': FRAME_COUNT,
                        'capture_after': time.monotonic(),
                    }, 'tooloffset_calib_images')
                    self.stage = 'capture_tool'
                    return Status.RUNNING
                reason = format_std_recapture_failure(reason, recaptures)
            return self.fail(
                reason,
                code='TOOLOFFSET-SIDE-DETECT',
                where=f"工具 {s['tool']} 对刀识别（第 {s['shots']} 步）",
                hint='确认工具尖与标定尖均在对刀相机视野内且背光均匀。',
            )

        decision = res['decision']
        if decision['status'] == 'collision':
            if is_cone:
                return self.fail_cone_tool(
                    decision['reason'],
                    code='CONEDEPTH-COLLISION',
                    where=f"工具 {s['tool']} 防撞检查（间隙 {decision.get('predicted_gap_mm', decision.get('current_gap_mm', 0.0)):.3f} mm）",
                )
            return self.fail(
                decision['reason'],
                code='TOOLOFFSET-COLLISION',
                where=f"工具 {s['tool']} 防撞检查（间隙 {decision.get('predicted_gap_mm', decision.get('current_gap_mm', 0.0)):.3f} mm）",
                hint='抬高工具 Z 坐标或调整工具装夹高度后再重新标定。',
            )
        if decision['status'] == 'failed':
            if is_cone:
                return self.fail_cone_tool(
                    decision['reason'],
                    code='CONEDEPTH-ALIGN',
                    where=f"工具 {s['tool']} 对准解算",
                )
            return self.fail(
                decision['reason'],
                code='TOOLOFFSET-ALIGN',
                where=f"工具 {s['tool']} 对准解算",
                hint='检查相机姿态雅可比质量、模组行程及累计偏移上限。',
            )

        tool = s['tool']
        if decision['status'] == 'move':
            target = tuple(float(v) for v in decision['target'])
            if is_cone:
                cd_cfg = ctx.config.tool_offset.get('cone_depth', {})
                z_min = float(cd_cfg.get('z_min_mm', -42.0))
                z_max = float(cd_cfg.get('z_max_mm', 0.0))
                if not (z_min <= target[2] <= z_max):
                    return self.fail_cone_tool(
                        f'目标 Z={target[2]:.3f} mm 超出允许范围 [{z_min:g}, {z_max:g}] mm',
                        code='CONEDEPTH-Z-LIMIT',
                        where=f'工具 {tool} 对准 Z 范围检查',
                    )
            if decision.get('kind') == 'lift':
                s['phase'] = decision['phase']
                msg = (
                    f"工具 {tool} {decision['reason']}（Z {self.actual[2]:.3f}→{target[2]:.3f} mm，"
                    f"预测间隙 {decision['predicted_gap_before_lift_mm']:.3f}→{decision['predicted_gap_mm']:.3f} mm）"
                )
            elif decision['phase'] == 'probing':
                s['phase'] = 'probing'
                msg = f"工具 {tool} 姿态测量 第 {decision['probe_step']}/4 步（间隙 {decision['predicted_gap_mm']:.2f} mm）"
            else:
                s['phase'] = 'aligning'
                dx, dy = decision['delta_xy_mm']
                msg = f"工具 {tool} 对准 第 {decision['align_iteration']} 轮（ΔX={dx:+.3f}, ΔY={dy:+.3f}, 间隙 {decision['predicted_gap_mm']:.2f} mm）"
            self.publish(s['phase'], msg)
            reply_func = 100 if tool == 1 else 110
            return self.set_reply(reply_func, {f'calibration{tool}_xyz': target})

        # converged
        if is_cone:
            approach = ConeApproachSession(
                tool,
                align.jacobians,
                ctx.config.tool_offset.get('cone_depth'),
                scales_um_per_px=align.scales_um_per_px,
                clearance_kwargs=align._clearance_kwargs(),
            )
            s['cone_approach_session'] = approach
            s['phase'] = 'approaching'
            tool_pts = {k: tuple(v) for k, v in res.get('tool_points', {}).items()}
            ref_pts = {k: tuple(v) for k, v in res.get('ref_points', {}).items()}
            app_decision = approach.step(self.actual, tool_pts, ref_pts)
            return self._finish_cone_approach_decision(app_decision)

        # 正常工具偏移模式 -> 计算 offset 并回 111/121，等待 PLC 130
        s['phase'] = 'wait_130'
        s['p_final'] = list(decision['p_final'])
        s['offset_xy'] = list(decision['offset_xy'])
        dx, dy = decision['delta_xy_mm']
        record['residual_xy_mm'] = [dx, dy]
        record['offset_xy_uncorrected_mm'] = list(decision['offset_xy_uncorrected'])
        self.publish('wait_130', f"工具 {tool} 已对准（ΔX={dx:+.3f}, ΔY={dy:+.3f} mm），残差修正后偏移 {s['offset_xy'][0]:+.3f}, {s['offset_xy'][1]:+.3f}，等待 130 核对")
        return self.set_reply(111 if tool == 1 else 121)

    def _handle_verify_130(self, res):
        from nest_clear.baseline.session import refresh_existing as refresh_baseline_existing
        from nest_clear.flow.pick_accuracy import refresh_existing as refresh_pickacc_existing

        bb, ctx = self._blackboard, self.ctx
        s = bb.read('tooloffset_session')
        tol = float(ctx.config.tool_offset['align'].get('final_check_tol_mm', DEFAULT_FINAL_CHECK_TOL_MM))
        p_final = s['p_final']
        actual = [float(v) for v in res.xyz]
        s['plc_final'] = actual
        s['verify_130_settle'] = res.to_record()
        ok, diffs = check_final_position(actual, p_final, tol)
        if s.get('cone_depth_mode'):
            if not ok:
                s['cone_warnings'].append(
                    f"130 最终坐标核对超差：实测 {[round(v, 4) for v in actual]}，记录 {[round(v, 4) for v in p_final]}，各轴差 {[round(d, 4) for d in diffs]} mm"
                )
            tool = s['tool']
            z_cone_cam = s.get('z_cone_cam')
            fit = s.get('cone_approach_fit') or {}
            z_touch = fit.get('z_touch_mm')
            summary = compute_pick_z_summary(
                z_cone_cam,
                z_touch,
                ctx.config.record_directory,
                scan_cfg=ctx.config.scan,
                config=ctx.config.tool_offset.get('cone_depth'),
                default_board_thickness_mm=float(ctx.config.camera_calibration['board_thickness_mm']),
            )
            s['cone_summary'] = summary
            focus_sess = s.get('cone_focus_session')
            approach_sess = s.get('cone_approach_session')
            result_doc = {
                'tool': tool,
                'plc_tool_id': s.get('plc_tool_id', 1),
                'cone_depth_mode': True,
                'production_written': False,
                'z_cone_cam_mm': z_cone_cam,
                'z_touch_mm': z_touch,
                'z_touch_front_mm': fit.get('z_touch_front_mm'),
                'z_touch_side_mm': fit.get('z_touch_side_mm'),
                'view_diff_mm': fit.get('view_diff_mm'),
                'focus_fit': focus_sess.fine_fit if focus_sess else None,
                'approach_fit': fit,
                'stops': s.get('cone_approach_stops') or [],
                'p0_xyz_mm': list(s['p0']) if s.get('p0') else None,
                'p_approach_start_xyz_mm': list(approach_sess.p_start) if (approach_sess and approach_sess.p_start) else None,
                'p_final_xyz_mm': list(p_final),
                'plc_final_xyz_mm': list(actual),
                'verify_130': {'ok': bool(ok), 'diffs_mm': [float(d) for d in diffs], 'tol_mm': tol},
                'summary': summary,
                'warnings': list(s.get('cone_warnings') or []),
                'saved_at': ctx.events.clock().isoformat(),
                'task_id': bb.read('task_id'),
            }
            d = self._conedepth_dir(s)
            if d is not None:
                write_cone_depth_json(d, 'result.json', result_doc)
            ctx.events.emit('conedepth_done', **result_doc)
            sum_note = ''
            if summary.get('available') and summary.get('points'):
                ctr = next((pt for pt in summary['points'] if pt['label'] == '中心'), summary['points'][-1])
                sum_note = f"，推算中心下针 Z={ctr['z_pick_mm']:.4f} mm（仅记录不写生产）"
            else:
                sum_note = '（仅记录不写生产）'
            self.publish(
                'done',
                f"工具 {tool} 标定尖下针标定完成：Z_cone_cam={z_cone_cam:.4f} mm，Z_touch={z_touch:.4f} mm{sum_note}",
            )
            status = self.set_reply(130)
            finish(ctx, bb, 'done')
            return status
        if not ok:
            return self.fail(
                f"130 最终坐标核对不一致：实测 {[round(v, 4) for v in actual]}，"
                f"记录 {[round(v, 4) for v in p_final]}，"
                f"各轴差 {[round(d, 4) for d in diffs]} mm，允差 {tol:g} mm"
                f"（{format_settle_diagnostic(res)}）",
                code='TOOLOFFSET-130-MISMATCH',
                where='130 最终坐标核对',
                hint='确认 PLC 在 111/121 后未再移动工具，检查实时坐标 40911–40915 稳定性与 final_check_tol_mm。',
            )

        tool = s['tool']
        offset_xy = s['offset_xy']
        tools_path = Path(ctx.config.tool_calibration.directory) / 'tools.yaml'
        saved_at = ctx.events.clock().isoformat()
        result_doc = {
            'tool': tool,
            'offset_xy_mm': [float(offset_xy[0]), float(offset_xy[1])],
            'residual_xy_mm': s['alignment_record']['residual_xy_mm'],
            'offset_xy_uncorrected_mm': s['alignment_record']['offset_xy_uncorrected_mm'],
            'target_xy_mm': list(s['triangulation_state']['target_xy']),
            'tip_xyz_mm': list(s['triangulation_state']['xyz']),
            'p0_xyz_mm': list(s['p0']),
            'p_final_xyz_mm': list(p_final),
            'plc_final_xyz_mm': list(s['plc_final']),
            'camera_calibration_sha256': s['hash'],
            'triangulation_max_residual_mm': s['triangulation_state']['max_residual_mm'],
            'align_iterations': s['alignment_state']['align_iteration'] if s.get('alignment_state') else 0,
            'jacobians': s['alignment_state']['jacobians'] if s.get('alignment_state') else None,
            'saved_at': saved_at,
            'task_id': bb.read('task_id'),
        }
        if calibration_chain.camera_digest(ctx.calibration_path or ctx.config.vision.calibration) != s['hash']:
            raise GuardError('CALIBRATION-CHANGED', '相机标定已更新，请重新开始工具偏移标定',
                             '工具偏移标定 130', '请重新执行工具偏移标定。')
        _, tools_backup, xyz = save_confirmed(
            s['path'], tools_path, tool, result_doc, task_id=bb.read('task_id'),
            tool_change_tol_mm=ctx.config.calibration_chain.tool_change_tol_mm,
        )
        tools = list(ctx.config.tools)
        tools[tool - 1] = xyz
        ctx.config = replace(ctx.config, tools=tuple(tools))
        if getattr(ctx, 'tools_updated', None):
            ctx.tools_updated(ctx.config.tools)
        refresh_pickacc_existing(ctx)
        refresh_baseline_existing(ctx)
        if tools_backup is None:
            difference = math.dist(offset_xy, xyz[:2])
            message = f'工具位置未变化（差 {difference:.3f} mm），沿用现有标定'
        else:
            message = f"工具 {tool} 偏移标定完成并已保存：修正后偏移 ({offset_xy[0]:+.4f}, {offset_xy[1]:+.4f}) mm"
        ctx.events.emit('tooloffset_saved', **result_doc, verification_only=tools_backup is None, message=message)
        self.publish('done', message)
        status = self.set_reply(130)
        finish(ctx, bb, 'done', result_message=message)
        return status
