"""PLC 150/155/156 挑取精度标定。"""
import hashlib
import json
import math
from pathlib import Path
import subprocess
from autoweaver.motion_policy.nodes.node import Status
from nest_clear.guard import GuardError, diagnostic
from nest_clear.pickaccuracy.session import Session
from nest_clear.pickaccuracy.store import has_calibrated_z, pick_z_entry, read, save
from nest_clear.tooltip.store import current_tools_offsets
from .calibration import change_mode
from .modes import Mode
from .picking import calculate_pick_coords
from .tool_offset import ToolOffset, reader


def _offset_result(ctx, tool):
    import yaml
    path=Path(ctx.config.tool_calibration.directory)/'tool_offset.yaml'
    try:
        data=yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        result=data.get(f'tool{tool}')
        return result if isinstance(result, dict) else None
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return None


def _result_digest(result):
    try:
        encoded=json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
        return hashlib.sha256(encoded).hexdigest()
    except (ValueError, TypeError):
        return None


def _calibration_digest(result):
    if result is None:
        return None
    return _result_digest({k: v for k, v in result.items() if k != 'baseline_stale'})


def offset_digest(ctx, tool):
    """只跟踪该工具的 90 标定结果，排除对刀基准的状态标记。"""
    return _calibration_digest(_offset_result(ctx, tool))


def finish(ctx, bb, outcome, reason=None):
    s=bb.read('pickaccuracy_session',None)
    if s:
        engine=s.get('engine')
        record={'tool':s.get('tool'), 'start_time':s['start_time'], 'end_time':ctx.events.clock().isoformat(),
                'outcome':outcome,'reason':reason,'requests':s['requests'], 'commands':s['commands'],
                'shots':s['shots'], 'arrivals': s.get('arrivals', []),
                'result':engine.result() if engine and engine.candidate else None,
                'samples':engine.samples if engine else [], 'skipped':engine.skipped if engine else [],
                'plan':engine.plans if engine else {}}
        if ctx.events.run_directory is not None:
            path=ctx.events.run_directory/'pickacc'/s['directory']/'session_record.json'
            try:
                path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
            except (OSError,ValueError,TypeError) as exc: ctx.events.emit('error',operation='pickacc_record',reason=str(exc))
        ctx.events.emit('pickacc_'+outcome,**record)
    if bb.read('mode') == Mode.PICK_ACCURACY: change_mode(bb,ctx,Mode.IDLE,'结束挑取精度标定')
    bb.write('pickaccuracy_session',None,'结束挑取精度标定'); ctx.events.abort_pickaccuracy=None


def is_stale(ctx, result, tool, camera_digest):
    if not result:
        return False
    if result.get('camera_calibration_sha256') != camera_digest:
        return True
    if 'tool_offset_result_sha256' in result:
        saved_digest = result['tool_offset_result_sha256']
        current = _offset_result(ctx, tool)
        if saved_digest == _calibration_digest(current):
            return False
        # 旧版指纹包含 baseline_stale，重建对刀基准可单独清除此标记。
        if current is not None and 'baseline_stale' in current:
            return all(saved_digest != _result_digest(dict(current, baseline_stale=flag)) for flag in (True, False))
        return True
    # 旧结果缺少 90 的指纹时，有参考偏移就以标定时的 XY 比较，剔除换针增量。
    reference = result.get('offset_ref_xyz')
    if (not isinstance(reference, (list, tuple)) or len(reference) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in reference)):
        reference = ctx.config.tools[tool - 1]
    return result.get('tool_offset_xy') != list(reference[:2])


def existing(ctx,path,digest):
    data=read(path); result={}
    for i in (1,2):
        old=data.get(f'tool{i}') or {}
        result[f'tool{i}']={**old,
                            'z_calibrated': has_calibrated_z(old),
                            'legacy_z_calibrated': has_calibrated_z(pick_z_entry(old)),
                            'stale':is_stale(ctx, old, i, digest)}
    return result


def _tools_file_version(path):
    """用文件元数据检测原子替换、原地更新以及文件出现或消失。"""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _check_tools_snapshot(session):
    if _tools_file_version(session['tools_path']) != session['tools_file_version']:
        tool = session['tool']
        raise GuardError(
            'PICKACC-TOOLS-CHANGED',
            f'工具{tool}标定期间，对刀偏移文件 tools.yaml 已变更，本次测点不能继续使用。',
            '挑取精度标定',
            f'确认换针对刀等操作已完成，然后重新开始工具{tool}的挑取精度标定。',
        )


def refresh_existing(ctx):
    """其他标定完成后刷新失效提示，不能影响原标定协议。"""
    try:
        camera = Path(ctx.calibration_path or ctx.config.vision.calibration)
        digest = hashlib.sha256(camera.read_bytes()).hexdigest()
        path = Path(ctx.config.tool_calibration.directory) / 'pick_compensation.yaml'
        ctx.events.emit('pickacc_state', existing=existing(ctx, path, digest))
    except Exception as exc:
        ctx.events.emit('warning', reason=f'刷新挑取补偿状态失败：{exc}')


class PickAccuracy(ToolOffset):
    def __init__(self,ctx):
        super().__init__(ctx); self.name='挑取精度标定'; self.z_jitter_mm=None

    def publish(self,phase,message='',**extra):
        s=self._blackboard.read('pickaccuracy_session',None); e=s.get('engine') if s else None
        fields={'phase':phase,'message':message,'tool':s.get('tool') if s else self._blackboard.read('plc_tool_id'),
                'plc_tool_id':self._blackboard.read('plc_tool_id'),'command_seq':reader(self.ctx).last_seq,
                'sheet':self.ctx.config.pick_accuracy.get('sheet', 'v5'),
                'z_jitter_mm':getattr(self,'z_jitter_mm',None)}
        if s: fields['existing']=existing(self.ctx,s['path'],s['hash'])
        if e:
            z_points=[{'target':item['target'],'stage':item['stage'],'pick_z_mm':item['pick_z_mm']}
                      for item in e.samples if not item.get('discarded') and item.get('pick_z_mm') is not None]
            fields.update(sheet=e.cfg['sheet'], **e.progress(),
                          target=f'T{e.current:02d}' if e.current is not None else None,
                          samples=e.samples, skipped=e.skipped, infield=e.edges, warnings=e.warnings,
                          decision=e.decision, candidate=e.candidate, plan=e.plans, predicted={f'T{k:02d}':v.tolist() for k,v in e.predicted.items()},
                          queue=[{'target':f'T{i:02d}','stage':st} for i,st,_ in e.queue],
                          pending_sample=e.pending_sample, z_points=z_points, z_summary=e.z_summary(),
                          last_z_mm=z_points[-1]['pick_z_mm'] if z_points else None)
            if e.is_v3:
                fields['travel'] = [list(bounds) for bounds in e.travel[:2]]
        fields.update(extra); self.ctx.events.emit('pickacc_state',**fields)

    def settle_measurement(self, cfg, simultaneous):
        """V3 等三轴同时稳定，V2 第二步只检查 Z。"""
        if getattr(self, '_settler', None) is None:
            n = int(cfg['z_settle_samples'])
            window_s = float(cfg['z_settle_window_s'])
            interval_s = window_s / max(1, n - 1)
            self.begin_settle(
                interval_s=interval_s,
                samples=n,
                jitter_mm=min(cfg['jitter_tol_mm'], cfg['z_jitter_tol_mm']) if simultaneous else cfg['z_jitter_tol_mm'],
                # 采样间隔从上次读取完成起计时，给 PLC 读与任务调度留出余量。
                timeout_s=max(window_s * 3 if simultaneous else window_s, 0.25),
                axes=(0, 1, 2) if simultaneous else (2,),
            )
        res = self.step_settle('tooloffset_actual')
        if res is None:
            return None, None
        z_range = float(res.range_mm[2])
        self.z_jitter_mm = z_range
        s = self._blackboard.read('pickaccuracy_session', None)
        entry = {'task_id': self._blackboard.read('task_id'), 'request_func': self._blackboard.read('request_func'),
                 'stage': 'settle_z', 'actual': list(res.xyz), 'target': None, **res.to_record()}
        if s is not None:
            s.setdefault('arrivals', []).append(entry)
        self.ctx.events.emit('pickacc_arrival', **entry)
        if res.timed_out or not res.stable:
            return False, z_range
        return res.xyz, z_range

    def command(self,allowed):
        item=reader(self.ctx).poll(set(allowed)|{'abort'})
        if item:
            s=self._blackboard.read('pickaccuracy_session'); s['commands'].append({'seq':reader(self.ctx).last_seq,'command':item[0],'params':item[1]})
        return item

    def set_reply(self,code,coords=None,reason=None):
        bb=self._blackboard; bb.write('reply_func',code,self.name); bb.write('reply_coordinates',coords or {},self.name); bb.write('reply_tool',None,self.name)
        if reason: bb.write('reply_diagnostic',diagnostic(reason,code='PICKACC-FAILED',where=self.name),self.name)
        return Status.SUCCESS

    def fail(self,reason,business=True):
        self.publish('failed',reason); finish(self.ctx,self._blackboard,'failed',reason)
        if business: return self.set_reply(152,reason=reason)
        self._blackboard.write('error',reason,self.name); self._blackboard.write('error_diagnostic',diagnostic(reason,code='PICKACC-PROTOCOL',where=self.name),self.name)
        return Status.FAILURE

    def on_start(self):
        self.call=None; bb=self._blackboard; ctx=self.ctx; s=bb.read('pickaccuracy_session',None); func=bb.read('request_func')
        try:
            if func==150 and s is None:
                start=ctx.config.camera_calibration.get('start_xyz'); path=Path(ctx.calibration_path or ctx.config.vision.calibration)
                if start is None: raise ValueError('未配置相机标定起始坐标')
                if ctx.calibration is None or getattr(ctx.calibration,'placeholder',False) or not path.is_file(): raise ValueError('相机标定文件不存在或未完成标定')
                travel=ctx.config.travel
                if any(not lo<=v<=hi for v,(lo,hi) in zip(start,travel)): raise ValueError('起始坐标超出行程')
                now=ctx.events.clock(); s=dict(phase='select',tool=bb.read('plc_tool_id'),engine=None,start=tuple(start),travel=travel,
                    path=Path(ctx.config.tool_calibration.directory)/'pick_compensation.yaml',hash=hashlib.sha256(path.read_bytes()).hexdigest(),shots=0,commands=[],
                    start_time=now.isoformat(),directory=now.strftime('%Y%m%d_%H%M%S_%f'),requests=[{'task_id':bb.read('task_id'),'func':func}],kind='pickacc')
                bb.write('pickaccuracy_session',s,self.name); change_mode(bb,ctx,Mode.PICK_ACCURACY,self.name)
                ctx.events.abort_pickaccuracy=lambda reason: finish(ctx,bb,'aborted',reason)
                self.stage='select'; self.z_jitter_mm=None
                self.publish('select','请按【开始】', round_number=0, samples=[], skipped=[], decision={},
                             candidate=None, z_summary={}, predicted={}, queue=[], target=None, travel=None)
                return Status.RUNNING
            if s is None: raise ValueError('无挑取精度会话')
            s['requests'].append({'task_id':bb.read('task_id'),'func':func})
            if s['engine'] is not None:
                try:
                    _check_tools_snapshot(s)
                except GuardError as exc:
                    return self.fail(str(exc), business=False)
            if func==150 and s['phase']=='wait150':
                s['phase']='wait155'; self.publish('moving','相机移动中'); return self.set_reply(150,{'scan_xyz':tuple(s['engine'].target_pose)})
            if func==155 and s['phase']=='wait155':
                self.stage='settle_arrival'; self._settler=None; self.samples=[]; self.round=0; self.next_read=0.; self.publish('arrival','检查相机到位'); return Status.RUNNING
            if func==156 and s['phase']=='wait156':
                self.stage='tool'; self.z_jitter_mm=None
                message = ('点动针尖对准目标，用 0.1 mm 塞尺定位后按【计算补偿】'
                           if s['engine'].is_v3 else '工具已到位，调整好后按【计算补偿】')
                self.publish('tool_in_place', message)
                return Status.RUNNING
            return self.fail('挑取精度标定收到错序功能码',False)
        except Exception as exc:
            if bb.read('pickaccuracy_session',None): finish(ctx,bb,'aborted',str(exc))
            bb.write('error',str(exc),self.name); bb.write('error_diagnostic',diagnostic(exc,where=self.name),self.name); return Status.FAILURE

    def process_result(self,result):
        s=self._blackboard.read('pickaccuracy_session'); e=s['engine']
        if result=='failed': return self.fail(e.failure)
        if result=='continue':
            s['phase']='wait155'; self.publish('moving','相机移动中'); return self.set_reply(150,{'scan_xyz':tuple(e.target_pose)})
        if result=='tool':
            target=e.measured[e.current]; comp=e._verification_comp(e.current,target) if e.plan[0]=='verify' else (0.,0.)
            # Z 为标定配置绝对值，不叠加工具 Z。
            offsets=[(o[0],o[1],0.) for o in e.offsets]
            try:
                xyz=calculate_pick_coords((*target,0.),offsets,e.cfg['calib_tool_z_mm'],s['travel'],tool=s['tool'],compensation=lambda _t,_xy:comp)
            except Exception as exc:
                e.skipped.append({'target':f'T{e.current:02d}', 'stage':e.plan[0], 'reason':f'识别后工具坐标不可达：{exc}'})
                return self.process_result(e._move_next())
            e.sent=xyz; s['phase']='wait156'; self.publish('wait_tool','请等待工具前往'); return self.set_reply(155,{f'calibration{s["tool"]}_xyz':xyz})
        if result=='confirm':
            self.stage='confirm'
            self.publish('confirm','等待确认覆盖',candidate=e.result()); return Status.RUNNING
        raise ValueError('未知挑取精度阶段')

    def on_running(self):
        bb=self._blackboard; ctx=self.ctx; s=bb.read('pickaccuracy_session',None)
        if s is None: return self.fail('标定会话已结束',False)
        try:
            if s['engine'] is not None:
                _check_tools_snapshot(s)
            allowed={'select':{'pickacc_start'},'tool':{'pickacc_calculate','pickacc_discard'},'z_step':{'pickacc_record_z','pickacc_discard'},'confirm':{'pickacc_confirm'}}.get(self.stage,set())
            cmd=self.command(allowed)
            if cmd and cmd[0]=='abort': return self.fail('用户放弃')
            if self.stage=='select':
                if not cmd: return Status.RUNNING
                tool=s['tool']
                tools_path = s['path'].with_name('tools.yaml')
                s.update(tools_path=tools_path, tools_file_version=_tools_file_version(tools_path))
                offsets = current_tools_offsets(ctx.config)
                _check_tools_snapshot(s)
                prior=read(s['path']).get('tool1') if tool==2 else None
                if is_stale(ctx, prior, 1, s['hash']):
                    prior = None
                cfg={**ctx.config.tool_offset,**ctx.config.pick_accuracy}
                engine = Session(ctx.calibration,s['start'],s['travel'],cfg,tool,offsets,ctx.config.vision.fine_box_half_mm,ctx.config.camera_calibration['board_thickness_mm'],prior)
                detect_sheet = 'v4' if engine.cfg['sheet'] == 'v5' else engine.cfg['sheet']
                s.update(engine=engine, sheet=detect_sheet, phase='wait155', tool_offset_digest=offset_digest(ctx, tool))
                self.publish('moving','相机移动至起始位置'); return self.set_reply(150,{'scan_xyz':s['start']})
            if self.stage=='settle_z':
                e=s['engine']
                actual,z_range=self.settle_measurement(e.cfg, e.is_v3)
                if actual is None: return Status.RUNNING
                if actual is False and e.is_v3:
                    self.stage='tool'
                    self.publish('tool_in_place','三轴坐标未停稳，请停稳后再按【计算补偿】')
                    return Status.RUNNING
                if actual is False:
                    self.stage='z_step'
                    self.publish('z_step',f'Z 轴未停稳（当前极差 {z_range:.3f} mm > {e.cfg["z_jitter_tol_mm"]:.3f} mm），请等待停稳后再按【记录下针 Z】')
                    return Status.RUNNING
                try:
                    result = e.add_sample(actual, z_jitter_mm=z_range) if e.is_v3 else e.record_z(actual[2], z_jitter_mm=z_range)
                except GuardError as exc:
                    if exc.code=='POSITION-TRAVEL':
                        if e.is_v3:
                            self.stage='tool'
                            ctx.events.emit('warning',reason=str(exc),target=f'T{e.current:02d}')
                            self.publish('tool_in_place', f'{exc}，请调整后再按【计算补偿】')
                            return Status.RUNNING
                        self.stage='z_step'; self.samples=[]
                        ctx.events.emit('warning',reason=str(exc),target=f'T{e.current:02d}')
                        self.publish('z_step',f'下针 Z {actual[2]:.3f} mm 超出 Z 行程 {s["travel"][2]}，请调整后重新按【记录下针 Z】')
                        return Status.RUNNING
                    raise
                if result=='continue':
                    s['phase']='wait150'
                    last=e.samples[-1]
                    message='疑似对准失误，已排入重测' if last.get('outlier') else '等待下一相机位置'
                    self.publish('wait150',message)
                    if last.get('outlier'): ctx.events.emit('warning',reason=message,target=last['target'])
                    return self.set_reply(156)
                return self.process_result(result)
            if self.stage.startswith('settle_'):
                expected = s['engine'].target_pose if self.stage == 'settle_arrival' else None
                tolerance = ctx.config.camera_calibration.get('position_tolerance_mm', .05)
                actual = self.settle(target=expected, tol_mm=tolerance if expected is not None else None)
                if actual is None: return Status.RUNNING
                res = self.last_settle
                if res is not None:
                    entry = {'task_id': bb.read('task_id'), 'request_func': bb.read('request_func'),
                             'stage': self.stage, 'actual': list(res.xyz), 'target': list(expected) if expected is not None else None,
                             **res.to_record()}
                    s.setdefault('arrivals', []).append(entry)
                    ctx.events.emit('pickacc_arrival', **entry)
                if actual is False and (res is None or not res.stable):
                    if self.stage=='settle_tool': self.stage='tool'; self.publish('tool_in_place','轴还在动或抖动过大，请稍后再按【计算补偿】'); return Status.RUNNING
                    return self.fail('相机到位坐标未停稳',False)
                actual = res.xyz if res is not None else actual
                if self.stage=='settle_tool':
                    s['engine'].add_xy_sample(actual)
                    self.stage='z_step'; self.z_jitter_mm=None
                    self.publish('z_step','XY 已记录；请放 0.05mm 塞尺并点动工具尖刚好压住塞尺，按【记录下针 Z】')
                    return Status.RUNNING
                if any(abs(a-b)>tolerance for a,b in zip(actual,expected)): return self.fail(f'相机到位超差：期望 {expected}，实际 {actual}',False)
                self.actual=actual; s['engine'].capture_pose=actual
                self.start_call('camera',{'stage':'pickacc','task_id':bb.read('task_id')},'tooloffset_image'); self.stage='capture'; return Status.RUNNING
            if self.stage=='capture':
                status=self.tick_call()
                if status==Status.RUNNING: return status
                if status==Status.FAILURE: return self.fail('采图失败')
                self.start_call('tooloffset',{'captured':bb.read('tooloffset_image'),'context':ctx,'session':s,'task_id':bb.read('task_id'),'pose':self.actual},'tooloffset_detection'); self.stage='detect'; return Status.RUNNING
            if self.stage=='detect':
                status=self.tick_call()
                if status==Status.RUNNING: return status
                if status==Status.FAILURE: return self.fail('目标识别失败')
                data=bb.read('tooloffset_detection'); return self.process_result(s['engine'].image(data['targets'],self.actual,data['size']))
            if self.stage in ('tool','z_step'):
                if not cmd: return Status.RUNNING
                if cmd[0]=='pickacc_discard':
                    result=s['engine'].discard()
                    if result=='failed': return self.fail(s['engine'].failure)
                    s['phase']='wait150'; self.z_jitter_mm=None; self.publish('wait150','本点作废，等待重测'); return self.set_reply(156)
                if self.stage=='tool' and not s['engine'].is_v3:
                    self.stage='settle_tool'; self._settler=None; self.samples=[]; self.round=0; self.next_read=0.; return Status.RUNNING
                self.stage='settle_z'; self._settler=None; self.samples=[]; self.round=0; self.next_read=0.
                if s['engine'].is_v3:
                    self.publish('measuring','等待 XYZ 坐标稳定')
                return Status.RUNNING
            if self.stage=='confirm':
                if not cmd: return Status.RUNNING
                accept=cmd[1].get('accept')
                if type(accept) is not bool: return Status.RUNNING
                if not accept: return self.fail('用户取消保存')
                try: commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,timeout=2,check=True).stdout.strip()
                except (OSError,subprocess.SubprocessError): commit=None
                result = s['engine'].result()
                result.update(time=ctx.events.clock().isoformat(), git_commit=commit,
                              camera_calibration_sha256=s['hash'], tool_offset_xy=result['offset_ref_xyz'][:2],
                              tool_offset_result_sha256=s['tool_offset_digest'])
                _check_tools_snapshot(s)
                save(s['path'],s['tool'],result); self.publish('done','保存成功',candidate=result); finish(ctx,bb,'done'); return self.set_reply(151)
            raise ValueError('未知等待阶段')
        except Exception as exc: return self.fail(str(exc),business=self.stage not in ('settle_arrival','settle_z'))
