"""由事件生成主程序状态；写入失败不传播到业务流程。"""
import json
import logging
import os
import threading
import time
from nest_clear.depthcal.exposure import load_depthcal_exposure
from nest_clear.paths import main_status_file

log = logging.getLogger(__name__)
class MainStatus:
    def __init__(self, root):
        self.path = main_status_file(root); self.lock = threading.Lock(); self.last = 0; self.timer = None
        exp_state = load_depthcal_exposure(root)
        self.data = {'pid':os.getpid(), 'mode':'空闲', 'task_id':None, 'request_func':None, 'last_reply_func':None, 'last_reply_time':None, 'recent_replies':[], 'tray_id':None, 'tray_start_at':None, 'picking':{}, 'camcal':{}, 'tooltip':{}, 'tooloffset':{}, 'pickacc':{}, 'depthcal':{'exposure_mode': exp_state['mode'], 'manual_exposure_us': exp_state['manual_exposure_us']}, 'baseline':{}, 'command_seq':0}
        self.write()
    def write(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix('.tmp')
            temp.write_text(json.dumps(self.data, ensure_ascii=False, default=str), encoding='utf-8')
            os.replace(temp, self.path)
        except Exception: log.exception('写主程序状态失败')
    def flush(self):
        with self.lock:
            self.write(); self.last = time.monotonic(); self.timer = None
    def observe(self, row):
        with self.lock:
            e = row.get('event',''); d = self.data
            if e == 'calibration_chain_state': d['calibration_chain'] = row['tools']
            if e == 'film_mode_tray': d['film_mode'] = bool(row.get('enabled'))
            if e == 'exposure_gate_tray': d['exposure_gate'] = bool(row.get('enabled'))
            if e == 'cone_depth_mode_session': d['cone_depth_mode'] = bool(row.get('enabled'))
            if e == 'mode_change': d['mode'] = row.get('mode','空闲')
            if e == 'request':
                d.update(task_id=row.get('task_id'), request_func=row.get('func'),
                         plc_tool_id=row.get('plc_tool_id'), pickacc_tool_id=row.get('pickacc_tool_id'))
                if row.get('func') == 80 and d['camcal'].get('event') not in ('camcal_start', 'camcal_goto_start', 'camcal_step', 'camcal_glare_warning'):
                    d['camcal'] = {'event': 'camcal_starting'}
            if e == 'reply':
                reply = row.get('reply_func', row.get('func'))
                if reply is not None:
                    if d['camcal'].get('event') == 'camcal_starting':
                        d['camcal']['event'] = 'camcal_aborted'
                    d.update(last_reply_func=reply, last_reply_time=row.get('wall'), last_reply_task_id=row.get('task_id'), last_reply_request_func=row.get('request_func', d.get('request_func')))
                    d['recent_replies'].insert(0, {'time': row.get('wall'), 'task_id': row.get('task_id'),
                        'request_func': row.get('request_func', d.get('request_func')), 'reply_func': reply})
                    del d['recent_replies'][5:]
            if e == 'tray_start':
                d['tray_id'] = row.get('tray_id')
                d['tray_start_at'] = row.get('tray_start_at')
                keep = {k: v for k, v in d['picking'].items()
                        if k in ('total_views', 'total', 'views', 'grid', 'overlap') and row.get('state') != 'WAIT_LOCATE'}
                d['picking'] = {**keep, **{k: v for k, v in row.items() if k not in ('event', 'pid', 'mono')}}
            if e in ('work_cycle','detection','capture','scan_plan','tray_end'): d['picking'].update({k:v for k,v in row.items() if k not in ('event','pid','mono')})
            if e == 'film_window_plan':
                d['picking'].update({k: row[k] for k in ('total_views', 'fov_mm', 'overlap_mm')})
            if e == 'camcal_start': d['camcal'] = {}
            if e == 'camcal_glare_warning':
                d['camcal']['glare_warning'] = {k: row[k] for k in ('image_index', 'bboxes', 'excluded_corners') if k in row}
            elif e.startswith('camcal_'):
                d['camcal'].update(row)
                if e == 'camcal_step':
                    d['camcal'].pop('glare_warning', None)
                    count = max(0, int(row.get('sequence', 1)) - 1)
                    d['camcal']['completed_indices'] = list(range(min(count, len(row.get('plan') or []))))
                    d['camcal']['current_index'] = count if count < len(row.get('plan') or []) else None
            if e == 'tooloffset_command': d['command_seq'] = row.get('seq', d['command_seq'])
            if e == 'tooloffset_state':
                if (row.get('phase') == 'triangulate' and not (row.get('triangulation') or {}).get('views')) or (
                    row.get('phase') == 'cone_focus' and ((row.get('cone_depth') or {}).get('focus') or {}).get('subphase') == 'detect'
                ):
                    for key in ('triangulation', 'alignment', 'cone_depth', 'p0', 'p_final', 'plc_final', 'offset_xy', 'old_offset_xy', 'failure_code', 'failure_what', 'failure_where', 'failure_hint', 'next_camera_xyz'):
                        d['tooloffset'].pop(key, None)
                d['tooloffset'].update(row)
            if e == 'pickacc_state': d['pickacc'].update(row)
            if e == 'depthcal_exposure_state':
                depth = dict(d.get('depthcal') or {})
                for key in ('exposure_mode', 'manual_exposure_us', 'exposure_error',
                            'exposure_command_message', 'exposure_pending_next_point',
                            'exposure_command_seq', 'exposure_min_us', 'exposure_max_us'):
                    if key in row:
                        depth[key] = row[key]
                d['depthcal'] = depth
            if e == 'depthcal_exposure_warning':
                d.setdefault('depthcal', {})['exposure_warning'] = row.get('what')
            if e == 'depthcal_state':
                depth = d['depthcal']
                curves = depth.get('curves', {}) if row.get('session') == depth.get('session') else {}
                sample = row.get('sample')
                if sample:
                    points = curves.setdefault(sample['label'], {}).setdefault(str(sample['pass']), [])
                    points.append([sample['z_actual'], sample[row['metric']]])
                merged = {**row, 'curves': curves}
                for key in ('exposure_command_message', 'exposure_error', 'exposure_command_seq', 'exposure_pending_next_point'):
                    if key not in merged and key in depth:
                        merged[key] = depth[key]
                d['depthcal'] = merged
            if e == 'depthcal_abort_requested':
                d['depthcal'].update(abort_requested=True, message='已放弃，下一个 PLC 请求将回 999')
            if e == 'baseline_state': d['baseline'].update(row)
            if e == 'auto_baseline_state': d['auto_baseline'] = dict(row)
            if e == 'mode_change' and row.get('mode') == '对刀基准建立中':
                d.pop('auto_baseline', None)
            if e == 'tooltip_start': d['tooltip'] = {}
            if e == 'tooltip_display':
                d['tooltip'].update(tip_readings=row['tip_readings'], tip_holds=row['tip_holds'])
            elif e.startswith('tooltip_') and not e.startswith(('tooltip_preview_', 'tooltip_exposure_', 'tooltip_camera_', 'tooltip_preparation_', 'tooltip_focus_', 'tooltip_runout_')):
                d['tooltip'].update(row)
                if e in ('tooltip_detect','tooltip_offset','tooltip_reliability'): d['tooltip'].setdefault('history', []).append(dict(row))
            now = time.monotonic()
            urgent = (
                e == 'tray_start'
                or (e == 'request' and row.get('plc_tool_id') is not None)
                or (e == 'mode_change' and row.get('mode') == '对刀基准自动建立中')
                or (e == 'auto_baseline_state' and row.get('phase') in ('prepare', 'failed', 'saved'))
            )
            if now - self.last >= .2 or urgent:
                if self.timer is not None:
                    self.timer.cancel()
                    self.timer = None
                self.write(); self.last = now
            elif self.timer is None:
                self.timer = threading.Timer(.2 - (now - self.last), self.flush)
                self.timer.daemon = True
                self.timer.start()
