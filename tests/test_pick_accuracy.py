from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import yaml
from nest_clear.config import load_config
from nest_clear.guard import GuardError
from nest_clear.pickaccuracy.session import Session
from nest_clear.pickaccuracy.store import evaluate, save, read
from nest_clear.vision.geometry import Calibration
from test_tooloffset_flow import pick_accuracy_rig as base_rig


@pytest.fixture
def rig(base_rig):
    base_rig.cfg.pick_accuracy.update(sheet='v2', calib_tool_z_mm=-10., feeler_clearance_adjust=True)  # 旧口径用例
    return base_rig


def engine(tmp_path, tool=1, prior=None, **cfg):
    cal=Calibration(np.array([[2000.,0,2000],[0,2000.,1500],[0,0,1]]),np.zeros(5),np.diag([1.,-1.,-1.]),np.zeros(3),-105.)
    e=Session(cal,(130.,70.,-5.),((80,180),(-10,150),(-15,0)),{'sheet': 'v2', 'calib_tool_z_mm': -10., **cfg},tool,((0,0,0),(0,0,0)),4.,prior=prior)
    e.image_size=(4000,3000)
    e.predicted={i:np.asarray([130.,70.])+p for i,p in e.nominal.items()}
    return e


def run(e, model, noise=None):
    result=e._move_next(); n=0
    while result=='continue':
        n+=1; point=e.predicted[e.current]; e.measured[e.current]=point; e.phase='tool'
        comp=e._verification_comp(e.current,point) if e.plan[0]=='verify' else (0,0)
        e.sent=(*tuple(point+comp),-10.)
        error=np.asarray(model(*point))
        if noise: error+=noise(n,e)
        result=e.add_sample((*tuple(np.asarray(e.sent[:2])+error-np.asarray(comp)),-10.))
        assert n<50
    return result


def test_pick_accuracy_feeler_config_defaults(tmp_path):
    config = yaml.safe_load(Path('config/nest_clear.yaml').read_text(encoding='utf-8'))
    path = tmp_path / 'nest_clear.yaml'
    for key in ('feeler_gauge_mm', 'target_clearance_mm'):
        del config['pick_accuracy'][key]
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    settings = load_config(path).pick_accuracy
    assert settings['feeler_gauge_mm'] == settings['target_clearance_mm'] == 0.10


@pytest.mark.parametrize('key', ['feeler_gauge_mm', 'target_clearance_mm'])
@pytest.mark.parametrize('value', [0, -0.05, 1.01, 1.0])
def test_pick_accuracy_feeler_config_bounds(tmp_path, key, value):
    config = yaml.safe_load(Path('config/nest_clear.yaml').read_text(encoding='utf-8'))
    path = tmp_path / 'nest_clear.yaml'
    config['pick_accuracy'][key] = value
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    if value == 1.0:
        assert load_config(path).pick_accuracy[key] == 1.0
    else:
        with pytest.raises(GuardError, match=rf'pick_accuracy\.{key}'):
            load_config(path)


@pytest.mark.parametrize(('sheet', 'paper', 'target', 'lift'), [
    ('v2', 0.0, 0.10, 0.05), ('v2', 0.093, 0.10, 0.05),
    ('v3', 0.093, 0.10, 0.05), ('v3', 0.093, 0.15, 0.10),
])
def test_pick_accuracy_feeler_converts_every_recording_path(tmp_path, sheet, paper, target, lift):
    default = engine(tmp_path, sheet=sheet, paper_thickness_mm=paper)
    adjusted = engine(tmp_path, sheet=sheet, paper_thickness_mm=paper,
                      feeler_gauge_mm=0.05, target_clearance_mm=target)
    for live_z in (-8.0, -8.731, -14.6):
        for session in (default, adjusted):
            session.current = min(session.predicted)
            point = session.predicted[session.current]
            session.measured[session.current] = point
            session.phase = 'tool'
            session.plan = ('A', None)
            session.target_pose = session.sent = (*point, -5.)
            session.camera_clamped = False
            session._move_next = lambda: 'continue'
            if sheet == 'v3':
                session.add_sample((*point, live_z))
            else:
                session.add_xy_sample((*point, -5.))
                session.record_z(live_z)
        expected = live_z - paper if sheet == 'v3' else live_z
        assert default.samples[-1]['pick_z_mm'].hex() == expected.hex()
        assert adjusted.samples[-1]['pick_z_mm'] - default.samples[-1]['pick_z_mm'] == pytest.approx(lift)
        assert {key: adjusted.samples[-1][key] for key in adjusted.z_measurement_settings} == {
            'feeler_gauge_mm': 0.05, 'target_clearance_mm': target, 'paper_thickness_mm': paper, 'feeler_gap_mm': 0.02,
        }


def test_pick_accuracy_v2_default_records_live_z_bit_for_bit(tmp_path):
    session = engine(tmp_path, paper_thickness_mm=0.093)
    live_zs = (-15.0, -9.731, -8.125, -0.0)
    status = session._move_next()
    for live_z in live_zs:
        assert status == 'continue'
        point = session.predicted[session.current]
        session.measured[session.current] = point
        session.sent = (*point, -5.0)
        session.phase = 'tool'
        assert session.add_xy_sample(session.sent) == 'z_step'
        status = session.record_z(live_z)
    assert [sample['pick_z_mm'].hex() for sample in session.samples] == [z.hex() for z in live_zs]


def test_constant_and_table(tmp_path):
    e=engine(tmp_path)
    assert run(e,lambda x,y:(.08,-.05))=='confirm'
    assert e.candidate['type']=='constant'
    assert len(e.edges)==4 and len(e.samples)==15
    assert evaluate(e.candidate,(130,70))==pytest.approx((.08,-.05))
    def model(x,y): return (.002*(x-130)+.000002*(y-70)**2, -.001*(y-70))
    e=engine(tmp_path)
    assert run(e,model)=='confirm', e.failure
    assert e.candidate['type']=='table'
    rng=np.random.default_rng(7)
    for x,y in rng.uniform([85,25],[175,115],size=(200,2)):
        assert np.linalg.norm(np.asarray(model(x,y))-evaluate(e.candidate,(x,y)))<.05
    path=tmp_path/'pick_compensation.yaml'; save(path,1,e.result()); save(path,2,{'type':'constant','constant_xy':[.1,.2]})
    assert read(path)['tool1']['type']=='table'
    assert list((tmp_path/'history').glob('pick_compensation_*.yaml'))


def test_repeat_fail_and_simple(tmp_path):
    def gradient(x,y): return (.002*(x-130),.001*(y-70))
    e=engine(tmp_path)
    assert run(e,gradient,lambda n,e: np.array([.08,0]) if e.plan[0]=='repeat' else np.zeros(2))=='failed'
    assert '不可重复' in e.failure
    base=engine(tmp_path); assert run(base,gradient)=='confirm'
    e=engine(tmp_path,tool=2,prior=base.candidate,min_points_a=5)
    assert run(e,lambda x,y:np.asarray(gradient(x,y))+[.02,-.01])=='confirm'
    assert len(e.samples)==6
    e=engine(tmp_path,tool=2,prior=base.candidate,min_points_a=5,verify_tol_mm=.15)
    assert run(e,lambda x,y:(.004*(x-130),.002*(y-70)))=='confirm'
    assert not e.simple and len(e.samples)>6


def test_wrong_order(rig):
    assert rig.request(1,155)[0]==999
    assert rig.request(2,156)[0]==999
    assert rig.request(3,150)[0]==150
    assert rig.request(4,156)[0]==999


@pytest.mark.parametrize('accept', [True, False])
def test_plc_normal_cycle(rig, accept):
    from nest_clear.tooloffset.commands import send
    rig.cfg.pick_accuracy['z_settle_window_s'] = .001
    events = []
    rig.events.listener = events.append
    rig.plc.request=(1,150,1); rig.until(lambda:1 in rig.plc.replies)
    task=1; assert rig.plc.replies[task][0]==150
    assert 'scan_xyz' in rig.plc.replies[task][1] and rig.plc.replies[task][1]['pc_tool_id'] == 1
    for _ in range(80):
        task+=1; rig.plc.request=(task,155,1); rig.until(lambda:task in rig.plc.replies, timeout=35)
        code,coords=rig.plc.replies[task]
        if code==150:
            rig.plc.actual=coords['scan_xyz']; continue
        assert code==155, (code,rig.events.status.data['pickacc'])
        assert list(coords) == ['pick1_xyz', 'pc_tool_id', 'pc_pickacc_tool_id']
        assert coords['pc_tool_id'] == coords['pc_pickacc_tool_id'] == 1
        assert coords['pick1_xyz'][2] == -10
        xyz=coords['pick1_xyz']; rig.plc.actual=(xyz[0]+.08,xyz[1]-.05,xyz[2])
        e=rig.batch.blackboard.read('pickaccuracy_session')['engine']
        if e.plan[0]=='verify': rig.plc.actual=xyz
        task+=1; rig.plc.request=(task,156,1)
        rig.until(lambda:rig.events.status.data['pickacc'].get('phase')=='tool_in_place')
        assert task not in rig.plc.replies
        send(rig.root,'pickacc_calculate')
        rig.until(lambda:rig.events.status.data['pickacc'].get('phase')=='z_step', timeout=35)
        assert task not in rig.plc.replies
        rig.plc.actual=(xyz[0]+.08,xyz[1]-.05,-10.25)
        send(rig.root,'pickacc_record_z')
        rig.until(lambda:task in rig.plc.replies or rig.events.status.data['pickacc'].get('phase')=='confirm', timeout=35)
        if task not in rig.plc.replies:
            send(rig.root,'pickacc_confirm',{'accept':accept}); rig.until(lambda:task in rig.plc.replies)
        code=rig.plc.replies[task][0]
        if code in (151,152): break
        assert code==156, (code,rig.events.status.data['pickacc'])
        task+=1; code,coords=rig.request(task,150); assert code==150; rig.plc.actual=coords['scan_xyz']
    else: pytest.fail('会话未结束')
    assert code==(151 if accept else 152)
    assert all(coords['pc_tool_id'] == coords['pc_pickacc_tool_id'] == 1 for _, coords in rig.plc.replies.values())
    assert list(rig.events.run_directory.glob('pickacc/*/*_raw.png'))
    if accept:
        saved = read(rig.root/'calibration'/'pick_compensation.yaml')['tool1']
        assert saved['type']=='constant'
        assert saved['z_type']=='constant' and saved['z_mm']==pytest.approx(-10.20) and saved['z_ref']==0.0
        settings = {'feeler_gauge_mm': 0.05, 'target_clearance_mm': 0.10, 'paper_thickness_mm': 0.093}
        done = next(event for event in events if event['event'] == 'pickacc_done')
        for record in (saved, *saved['samples'], done['result'], *done['samples']):
            assert {key: record[key] for key in settings} == settings
    else: assert not (rig.root/'calibration'/'pick_compensation.yaml').exists()


def test_infield_warning_and_maximum(tmp_path):
    e=engine(tmp_path)
    assert run(e,lambda x,y:(.08,-.05),lambda n,e: np.array([.07,0]) if e.plan[0]=='infield' else np.zeros(2))=='confirm'
    assert len(e.edges)==4 and all(edge['warning'] for edge in e.edges)
    assert e.result()['warnings']
    e=engine(tmp_path,max_points=4)
    assert run(e,lambda x,y:(.08,-.05))=='failed'
    assert '最大测点' in e.failure


def test_center_retry(tmp_path):
    from types import SimpleNamespace
    e=engine(tmp_path); assert e._move_next()=='continue'
    pose=e.target_pose; target=SimpleNamespace(index=e.current,ring_uv=(2020.,1500.),cross_error_mm=0.)
    assert e.image([target],pose,(4000,3000))=='continue'
    assert e.target_pose[0] == pytest.approx(pose[0]+1, abs=.002)
    assert e.image([target],e.target_pose,(4000,3000))=='continue'
    assert e.image([target],e.target_pose,(4000,3000))=='failed'
    assert '重试超限' in e.failure


def test_discard_and_abort(rig):
    from nest_clear.tooloffset.commands import send
    assert rig.request(1,150,1)[0]==150
    send(rig.root,'abort')
    rig.until(lambda:rig.batch.blackboard.read('pickaccuracy_session') is None)
    assert rig.request(2,150,2)[0]==150
    code,coords=rig.request(3,155,2); assert code==150
    rig.plc.actual=coords['scan_xyz']
    code, coords = rig.request(4, 155, 2)
    assert code == 155 and list(coords) == ['pick2_xyz', 'pc_tool_id', 'pc_pickacc_tool_id']
    assert coords['pc_tool_id'] == coords['pc_pickacc_tool_id'] == 2
    assert coords['pick2_xyz'][2] == -10
    rig.plc.request=(5,156,2); rig.until(lambda:rig.events.status.data['pickacc'].get('phase')=='tool_in_place')
    send(rig.root,'pickacc_discard'); rig.until(lambda:5 in rig.plc.replies)
    assert rig.plc.replies[5][0]==156
    e=rig.batch.blackboard.read('pickaccuracy_session')['engine']; assert e.samples[-1]['discarded']
    assert rig.request(6,150,2)[0]==150
    send(rig.root,'abort'); rig.until(lambda:rig.batch.blackboard.read('pickaccuracy_session') is None)


def test_unsupported_start_or_mode(rig):
    object.__setattr__(rig.cfg,'camera_calibration',{**rig.cfg.camera_calibration,'start_xyz':None})
    assert rig.request(1,150)[0]==999
    object.__setattr__(rig.cfg,'camera_calibration',{**rig.cfg.camera_calibration,'start_xyz':[130.,70.,-5.]})
    (rig.root/'calibration'/'camera.yaml').unlink(); assert rig.request(2,150)[0]==999
    from nest_clear.flow.modes import Mode
    rig.batch.blackboard.write('mode',Mode.PICKING,'test'); assert rig.request(3,150)[0]==999


def test_production_compensation_hot_load(tmp_path):
    from nest_clear.config import load_config
    from nest_clear.flow.context import FlowContext, RequestTracker
    from nest_clear.flow.picking import WorkRequest
    from test_hair_integration import Board, Events
    from calibration_fixtures import seed_chain, seed_pick, write_camera
    cfg=load_config('config/nest_clear.yaml')
    cfg=replace(cfg,record_directory=str(tmp_path),tools=((1,2,0),(3,4,0)),travel=((-100,100),)*3,tool_calibration=replace(cfg.tool_calibration,directory=str(tmp_path)))
    camera = write_camera(tmp_path / 'camera.yaml')
    cfg = replace(cfg, vision=replace(cfg.vision, calibration=str(camera)))
    seed_chain(tmp_path, camera, cfg.tools)
    events=Events(); bb=Board(work_cycle=None,request_func=1,task_id=1)
    request=WorkRequest(FlowContext(None,cfg,[(0,0,0)],RequestTracker(0),events)); request._blackboard=bb; request.perform()
    pick=bb.read('work_cycle')._pick_coords
    assert pick((1,2,0))[0][:2]==(2,4)
    seed_pick(tmp_path, camera, 1, cfg.tools[0], constant_xy=[.08, -.05])
    assert pick((1,2,0))[0][:2]==pytest.approx((2.08,3.95))
    seed_pick(tmp_path, camera, 1, cfg.tools[0], constant_xy=[.10, -.03])
    assert pick((1,2,0))[0][:2]==pytest.approx((2.10,3.97))
    assert events.rows[-1][0]=='pick_compensation_used'


def test_selected_register_writes():
    from nest_clear.comm import Handshake, load_contract
    class IO:
        def __init__(self):
            self.words = {}
            self.writes = []
        def write_u16(self,a,v):
            self.writes.append(a)
            self.words[a] = v
        def write_real32_block(self,a,v):
            self.writes.append(a)
            from nest_clear.comm.codec import encode_real32
            for i, word in enumerate(sum((encode_real32(x) for x in v), [])): self.words[a+i]=word
    io=IO(); h=Handshake(io,load_contract('config/plc_contract.yaml'),write_readback=False)
    for tool,address in ((1,40960),(2,40966)):
        io.words.clear(); io.writes.clear(); h.write_reply(1,155,{f'pick{tool}_xyz':(100,30,-5), 'pc_tool_id':tool})
        assert io.writes == [address, 40935, 40934, 40933]
        assert io.words[40935] == tool and io.words[40934] == 155 and io.words[40933] == 1
        assert all(a in io.words for a in range(address, address+6))
        other = 40966 if tool == 1 else 40960
        assert not any(a in io.words for a in range(40948, 40960))
        assert all(a not in io.words for a in range(other, other+6))


def test_pickacc_status_model(tmp_path):
    from nest_clear.ui.status import MainStatus
    status=MainStatus(tmp_path); status.observe({'event':'pickacc_state','phase':'tool_in_place','tool':2,'message':'工具已到位'})
    assert status.data['pickacc']['phase']=='tool_in_place' and status.data['pickacc']['tool']==2


@pytest.mark.parametrize('scenario', ['table','simple','constant'])
def test_plc_table_simple_and_constant(rig, scenario):
    import math
    from nest_clear.tooloffset.commands import send
    from nest_clear.tooloffset.session import nominal_targets
    rig.cfg.pick_accuracy.update(const_max_dev_mm=0.05, const_std_mm=0.025, z_settle_window_s=.001)
    tool=2 if scenario=='simple' else 1
    gradient=lambda x,y:(.002*(x-130),.001*(y-70))
    if tool==2:
        from calibration_fixtures import references
        angle=.02; matrix=1.005*np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        nodes=[]
        for i in (2,3,4,5,10,11,12,13,18,19,20,21,26,27,28,29):
            xy=np.array([130.,70.])+matrix@nominal_targets()[i]; dx,dy=gradient(*xy)
            nodes.append(dict(target=f'T{i:02d}',x=float(xy[0]),y=float(xy[1]),dx=float(dx),dy=float(dy),n=1))
        save(rig.root/'calibration'/'pick_compensation.yaml',1,{'type':'table','nodes':nodes,'z_type':'constant','z_mm':-8.,'z_ref':0.,**references(rig.root/'calibration'/'camera.yaml', 1),'tool_offset_xy':list(rig.cfg.tools[0][:2])})
    rig.plc.request=(1,150,tool); rig.until(lambda:1 in rig.plc.replies)
    task=1
    for _ in range(100):
        task+=1; rig.plc.request=(task,155,tool); rig.until(lambda:task in rig.plc.replies,timeout=35)
        code,coords=rig.plc.replies[task]
        if code==150: rig.plc.actual=coords['scan_xyz']; continue
        assert code==155, (code,rig.events.status.data['pickacc'])
        assert list(coords) == [f'pick{tool}_xyz', 'pc_tool_id', 'pc_pickacc_tool_id']
        assert coords['pc_tool_id'] == coords['pc_pickacc_tool_id'] == tool
        e=rig.batch.blackboard.read('pickaccuracy_session')['engine']; target=e.measured[e.current]; xyz=coords[f'pick{tool}_xyz']
        error=np.array((.08,-.05) if scenario=='constant' else gradient(*target))
        if scenario=='simple': error+=np.array([.02,-.01])
        applied=np.asarray(xyz[:2])-target-np.asarray(rig.cfg.tools[tool-1][:2])
        actual=np.asarray(xyz[:2])+error-applied; rig.plc.actual=(*actual,-10.)
        task+=1; rig.plc.request=(task,156,tool); rig.until(lambda:rig.events.status.data['pickacc'].get('phase')=='tool_in_place')
        send(rig.root,'pickacc_calculate')
        rig.until(lambda:rig.events.status.data['pickacc'].get('phase')=='z_step',timeout=35)
        z_meas = -10.0 - (.003 * (target[0] - 85.) if scenario == 'table' else .02)
        rig.plc.actual=(*actual, z_meas)
        send(rig.root,'pickacc_record_z')
        rig.until(lambda:task in rig.plc.replies or rig.events.status.data['pickacc'].get('phase')=='confirm',timeout=35)
        if task not in rig.plc.replies:
            send(rig.root,'pickacc_confirm',{'accept':True}); rig.until(lambda:task in rig.plc.replies)
        code=rig.plc.replies[task][0]
        if code==151: break
        assert code==156, (code,rig.events.status.data['pickacc'])
        task+=1; code,coords=rig.request(task,150,tool); assert code==150; rig.plc.actual=coords['scan_xyz']
    else: pytest.fail('会话未结束')
    result=read(rig.root/'calibration'/'pick_compensation.yaml')[f'tool{tool}']
    assert result['type']==('constant' if scenario=='constant' else 'table')
    assert result['z_type']==('table' if scenario=='table' else 'constant')
    if scenario=='simple': assert len(result['samples'])==6


def test_arrival_outside_and_motion_unstable(rig):
    rig.plc.request=(1,150,1); rig.until(lambda:1 in rig.plc.replies)
    rig.plc.actual=(140,70,-5)
    assert rig.request(2,155)[0]==999
    assert rig.batch.blackboard.read('pickaccuracy_session') is None


def test_outlier_retest_policy(tmp_path):
    def disturbance(n,e):
        if e.current==12 and e.plan[0]=='A': return np.array([.15,0])
        return np.zeros(2)
    e=engine(tmp_path)
    assert run(e,lambda x,y:(.08,-.05),disturbance)=='confirm'
    original=next(s for s in e.samples if s.get('outlier'))
    assert original['discarded'] and original['resolved']
    assert any(s['stage']=='outlier_retest' for s in e.samples)
    assert e.candidate['constant_xy']==pytest.approx([.08,-.05])


def test_fixed_compensation_with_human_noise(tmp_path):
    rng=np.random.default_rng(42); e=engine(tmp_path)
    assert run(e,lambda x,y:(.08,-.05),lambda n,e:rng.normal(0,.01,2))=='confirm'
    assert e.candidate['type']=='constant'
    assert np.linalg.norm(np.asarray(e.candidate['constant_xy'])-[.08,-.05])<.02


def test_repeat_uses_accepted_retest_not_discarded_sample(tmp_path):
    e=engine(tmp_path)
    def disturbance(n,e):
        return np.array([.18,0]) if e.current==12 and e.plan[0]=='A' else np.zeros(2)
    assert run(e,lambda x,y:(.002*(x-130),.001*(y-70)),disturbance)=='confirm', e.failure
    assert e.candidate['type']=='table'


def test_first_outlier_is_retested(tmp_path):
    e=engine(tmp_path)
    assert run(e,lambda x,y:(.08,-.05),lambda n,e:np.array([.16,0]) if n==1 else np.zeros(2))=='confirm'
    assert e.samples[0]['outlier'] and e.samples[0]['discarded']
    assert e.candidate['constant_xy']==pytest.approx([.08,-.05])


def test_constant_verification_falls_back_to_table(tmp_path):
    e=engine(tmp_path)
    def noise(n,e):
        return np.array([.06,0]) if e.plan[0]=='verify' and not getattr(e,'in_b',False) else np.zeros(2)
    assert run(e,lambda x,y:(.08,-.05),noise)=='confirm', e.failure
    assert e.candidate['type']=='table'
    assert sum(bool(s.get('superseded')) for s in e.samples)==2


def field_engine(tool=1, **cfg):
    e=engine(None, tool=tool, min_points_a=5, min_points_b=6, min_infield_corners=0, **cfg)
    e.offsets=((29.330,24.322,0),(30.092,-25.283,0))
    e.predicted={i:np.array([49.1+30*(i//8),-14.2+30*(i%8)]) for i in range(32)}
    e._pose_for=lambda xy, uv: (xy[0]+.86,xy[1]+.92,-5.)
    e._project=lambda xy, pose: np.array([2000.+20*(xy[0]+.86-pose[0]),1500.+20*(xy[1]+.92-pose[1])])
    return e


@pytest.mark.parametrize('tool', [1,2])
def test_field_reachable_constant(tool):
    e=field_engine(tool)
    if tool == 1:
        assert sum(e._within(e._pose_for(e.predicted[i], (2000,1500))) and e._within((*tuple(e.predicted[i]+np.asarray(e.offsets[0][:2])),-10)) for i in (2,3,5,10,12,21,26,28,29)) == 2
    result=e._move_next()
    while result=='continue':
        assert e._within(e.target_pose)
        point=e.predicted[e.current]; e.measured[e.current]=point; e.phase='tool'
        comp=np.asarray(e._verification_comp(e.current,point) if e.plan[0]=='verify' else (0,0))
        xyz=(*tuple(point+np.asarray(e.offsets[tool-1][:2])+comp),-10.)
        assert e._within(xyz)
        e.sent=xyz
        result=e.add_sample((*tuple(np.asarray(xyz[:2])+[.08,-.05]-comp),-10.))
    assert result=='confirm', e.failure
    assert len(e.plans['A'])>=5 and e.candidate['type']=='constant'
    assert 'infield' in e.plans and len(e.plans['verify'][0])==2


def test_field_table_and_failure():
    e=field_engine(verify_tol_mm=0.1)
    assert run(e,lambda x,y:(.002*(x-130),.001*(y-70)))=='confirm', e.failure
    assert set(e.plans['B']) == {f'T{i:02d}' for i in e.available}
    assert len(e.plans['repeat'])==3 and e.candidate['type']=='table'
    e=field_engine(); e.travel=((80,100),(-10,10),(-15,0))
    assert run(e,lambda x,y:(0,0))=='failed'
    assert '阶段 A 可用目标不足' in e.failure and '相机 ' in e.failure and '工具 ' in e.failure


def test_table_rejects_collinear_nodes():
    e=field_engine()
    e.b_nodes=[16,17,18,19,20,21]
    e.samples=[{'target':f'T{i:02d}', 'stage':'B', 'target_xy_mm':e.predicted[i].tolist(),
                'residual_xy_mm':[0.,0.]} for i in e.b_nodes]
    with pytest.raises(ValueError, match='共线'):
        e._table()


@pytest.mark.parametrize("code", [90, 100, 110, 130])
def test_invalid_plc_tool_id_gets_999_with_raw_echo(rig, code):
    rows = []
    rig.events.listener = rows.append
    assert rig.request(1, code, 65535) == (999, {"pc_tool_id": 65535})
    assert any(row.get("event") == "error" and "40905=65535 非法" in row.get("reason", "") for row in rows)


def test_session_tool_is_locked_and_corrected_request_recovers(rig):
    assert rig.request(1, 150, 7, pickacc_tool_id=1) == (
        150, {"scan_xyz": (130., 70., -5.), "pc_tool_id": 7, "pc_pickacc_tool_id": 1}
    )
    assert rig.request(2, 155, 5, pickacc_tool_id=2) == (999, {"pc_tool_id": 5, "pc_pickacc_tool_id": 2})
    state = rig.events.status.data["pickacc"]
    assert state["tool"] == 1 and state["pickacc_tool_id"] == 2
    assert "40906 从 1 变为 2" in state["message"]
    code, coordinates = rig.request(3, 155, 0, pickacc_tool_id=1)
    assert code == 150
    assert coordinates["pc_tool_id"] == 0


def test_z_constant_vs_table_decision(tmp_path):
    # 极差 <= 0.1 mm -> 全盘下针 Z = 最大值（最高=最安全）
    e = engine(tmp_path)
    zs_flat = {2: -10.10, 3: -10.05, 5: -10.02, 10: -10.08, 12: -10.04, 21: -10.06, 26: -10.09, 28: -10.03, 29: -10.07}
    res = e._move_next()
    while res == 'continue':
        point = e.predicted[e.current]; e.measured[e.current] = point; e.phase = 'tool'
        comp = e._verification_comp(e.current, point) if e.plan[0] == 'verify' else (0, 0)
        e.sent = (*tuple(point + comp), -10.)
        assert e.add_xy_sample((*tuple(np.asarray(e.sent[:2]) + [.08, -.05] - np.asarray(comp)), -10.)) == 'z_step'
        res = e.record_z(zs_flat.get(e.current, -10.05), z_jitter_mm=0.005)
    assert res == 'confirm'
    summary = e.result()
    assert summary['z_type'] == 'constant'
    assert summary['z_mm'] == pytest.approx(-10.02)
    assert summary['z_decision']['range_mm'] == pytest.approx(0.08)

    # 极差 > 0.1 mm -> 生成挑取 Z 表
    e2 = engine(tmp_path)
    res2 = e2._move_next()
    while res2 == 'continue':
        point = e2.predicted[e2.current]; e2.measured[e2.current] = point; e2.phase = 'tool'
        comp = e2._verification_comp(e2.current, point) if e2.plan[0] == 'verify' else (0, 0)
        e2.sent = (*tuple(point + comp), -10.)
        assert e2.add_xy_sample((*tuple(np.asarray(e2.sent[:2]) + [.08, -.05] - np.asarray(comp)), -10.)) == 'z_step'
        z_val = -10.0 - 0.004 * (point[0] - 85.0)
        res2 = e2.record_z(z_val, z_jitter_mm=0.006)
    assert res2 == 'confirm'
    summary2 = e2.result()
    assert summary2['z_type'] == 'table'
    assert len(summary2['z_nodes']) >= 9
    assert summary2['z_decision']['range_mm'] > 0.1


def test_z_table_interpolation_and_pluck_hair_parity(tmp_path):
    from nest_clear.pickaccuracy.store import evaluate_z, resolve_pick_z
    # 移植自 pluck-hair grasp_z_table 的对照规则：表内节点精确命中、缺点/空表回退默认值；
    # 2D 散点在凸包内分段线性插值、凸包外使用最近节点（安全边界不外推）。
    nodes = [
        {'target': 'T01', 'x': 100.0, 'y': 20.0, 'z': -10.00, 'n': 1},
        {'target': 'T02', 'x': 140.0, 'y': 20.0, 'z': -10.40, 'n': 1},
        {'target': 'T03', 'x': 100.0, 'y': 80.0, 'z': -10.20, 'n': 1},
        {'target': 'T04', 'x': 140.0, 'y': 80.0, 'z': -10.60, 'n': 1},
    ]
    z_table = {'type': 'constant', 'constant_xy': [0., 0.], 'z_type': 'table', 'z_nodes': nodes, 'z_ref': 0.0}
    # 对照组1：节点精确命中，与 pluck-hair resolve_grasp_z 完全同输入同输出
    pluck_style_map = {(round(n['x'], 3), round(n['y'], 3)): n['z'] for n in nodes}
    for (kx, ky), kz in pluck_style_map.items():
        assert evaluate_z(z_table, (kx, ky)) == pytest.approx(kz)
        assert resolve_pick_z(z_table, (kx, ky), 0.0) == pytest.approx(kz)
    # 对照组2：凸包内中点与四分位点（线性平面 z = -10.0 - 0.01*(x-100) - (0.20/60)*(y-20)）
    for x, y, expected in [(120.0, 50.0, -10.30), (110.0, 35.0, -10.15), (130.0, 65.0, -10.45)]:
        assert evaluate_z(z_table, (x, y)) == pytest.approx(expected, abs=1e-9)
    # 对照组3：凸包外边界（最近节点钳位，不危险外推）
    assert evaluate_z(z_table, (80.0, 10.0)) == pytest.approx(-10.00)
    assert evaluate_z(z_table, (170.0, 110.0)) == pytest.approx(-10.60)
    # 对照组4：共线/不足3点不崩溃，回退最近节点
    collinear = {'z_type': 'table', 'z_nodes': nodes[:2], 'z_ref': 0.0}
    assert evaluate_z(collinear, (135.0, 25.0)) == pytest.approx(-10.40)
    # 对照组5：缺失/未标定回退 default pick_depth_z + offset_z（同 grasp_z_table 缺表回退）
    assert evaluate_z({}, (100.0, 20.0)) is None
    from nest_clear.guard import GuardError
    with pytest.raises(GuardError, match="下针 Z 标定"):
        resolve_pick_z({}, (100.0, 20.0), 0.25)


def test_z_ref_following_after_tool_change(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from nest_clear.config import load_config
    from nest_clear.flow.context import FlowContext, RequestTracker
    from nest_clear.flow.picking import WorkRequest
    from nest_clear.tooltip.store import initialize_tools, save_tools
    from nest_clear.vision.fine import FineResult
    from nest_clear.vision.geometry import Calibration
    from test_hair_integration import Board, Events

    from calibration_fixtures import references, seed_chain, write_camera

    cam_path = write_camera(tmp_path / 'camera.yaml')
    seed_chain(tmp_path, cam_path, ((1., 2., .5), (4., 5., -.4)), pick=False)
    save_tools(tmp_path / 'tools.yaml', 1, [1.0, 2.0, 0.5], source='baseline')
    save_tools(tmp_path / 'tools.yaml', 2, [4.0, 5.0, -0.4], source='baseline')
    comp_path = tmp_path / 'pick_compensation.yaml'
    # 工具1 用全盘常数，工具2 用 Z 表；保存时 Z_ref 分别为 0.5 与 -0.4。
    save(comp_path, 1, {'type': 'constant', 'constant_xy': [0.0, 0.0], 'z_type': 'constant', 'z_mm': -10.2, 'z_ref': 0.5, **references(cam_path, 1)})
    save(comp_path, 2, {
        'type': 'constant', 'constant_xy': [0.0, 0.0], 'z_type': 'table', 'z_ref': -0.4, **references(cam_path, 2),
        'z_nodes': [
            {'target': 'T01', 'x': 0.0, 'y': 0.0, 'z': -10.0, 'n': 1},
            {'target': 'T02', 'x': 10.0, 'y': 0.0, 'z': -10.4, 'n': 1},
            {'target': 'T03', 'x': 0.0, 'y': 10.0, 'z': -10.0, 'n': 1},
        ],
    })
    cfg = load_config('config/nest_clear.yaml')
    cfg = replace(cfg, record_directory=str(tmp_path), travel=((-100., 100.),) * 3,
                  tools=((1.0, 2.0, 0.5), (4.0, 5.0, -0.4)), pick_depth_z=-2.0,
                  tool_calibration=replace(cfg.tool_calibration, directory=str(tmp_path)))
    cfg = replace(cfg, vision=replace(cfg.vision, calibration=str(cam_path)))
    events = Events()
    ctx = FlowContext(None, cfg, [(0., 0., 0.)], RequestTracker(0), events, Calibration(np.eye(3), np.zeros(5), np.eye(3), np.zeros(3), 10))
    bb = Board(work_cycle=None, request_func=1, task_id=1)
    req = WorkRequest(ctx); req._blackboard = bb; req.perform()
    cycle = bb.read('work_cycle')
    obs = SimpleNamespace(target=SimpleNamespace(xyz=(5.0, 0.0, 0.0)), identity=(5.0, 0.0, 0.0), status='eligible', reason=None, area=1.)
    cycle.on_coarse((0., 0., 0.), [obs])
    reply0 = cycle.on_fine((0., 0., 0.), FineResult('ok', target_xyz=(5.0, 0.0, 0.0)))
    assert reply0.tool1_xyz[2] == pytest.approx(-10.2)
    assert reply0.tool2_xyz[2] == pytest.approx(-10.2)
    assert not any(name == 'warning' and '未做下针深度标定' in row.get('reason', '') for name, row in events.rows)

    # 模拟换针对刀：工具1 offset Z 变化 +0.3 (0.5 -> 0.8)，工具2 offset Z 变化 -0.2 (-0.4 -> -0.6)
    save_tools(tmp_path / 'tools.yaml', 1, [1.0, 2.0, 0.8], source='calibration')
    save_tools(tmp_path / 'tools.yaml', 2, [4.0, 5.0, -0.6], source='calibration')
    cycle.on_picked(); cycle.on_next(); cycle.on_coarse((0., 0., 0.), [obs])
    # 改用第二个目标触发精定位计算
    obs2 = SimpleNamespace(target=SimpleNamespace(xyz=(5.0, 0.0, 0.0)), identity=(5.0, 0.0, 0.0), status='eligible', reason=None, area=1.)
    cycle2 = WorkRequest(ctx)
    bb2 = Board(work_cycle=None, request_func=1, task_id=2)
    cycle2._blackboard = bb2; cycle2.perform()
    wc2 = bb2.read('work_cycle')
    wc2.on_coarse((0., 0., 0.), [obs2])
    reply1 = wc2.on_fine((0., 0., 0.), FineResult('ok', target_xyz=(5.0, 0.0, 0.0)))
    assert reply1.tool1_xyz[2] == pytest.approx(-9.9)
    assert reply1.tool2_xyz[2] == pytest.approx(-10.4)


def test_uncalibrated_z_startup_publishes_chain_status(tmp_path, monkeypatch):
    from calibration_fixtures import references, seed_chain, write_camera
    from nest_clear.config import load_config
    from nest_clear.main import Application
    from nest_clear.record.events import EventRecorder
    from test_auto_baseline import MemoryRegisters

    directory = tmp_path / 'cal'
    directory.mkdir()
    camera = write_camera(directory / 'camera.yaml')
    cfg = load_config('config/nest_clear.yaml')
    cfg = replace(cfg, record_directory=str(tmp_path / 'runs'), tools=((1., 2., .2), (4., 5., -.3)),
                  vision=replace(cfg.vision, calibration=str(camera), camera_backend='mock', detector='stub'),
                  tool_calibration=replace(cfg.tool_calibration, enabled=False, directory=str(directory)))
    seed_chain(directory, camera, cfg.tools, pick=False)
    save(directory / 'pick_compensation.yaml', 1,
         {'type': 'constant', 'constant_xy': [.05, -.02], **references(camera, 1)})
    registers = MemoryRegisters()
    registers.connect = lambda: None
    registers.close = lambda: None
    from nest_clear.comm import load_contract
    registers.contract = load_contract('config/plc_contract.yaml')
    registers.read = lambda name: 0
    registers.write = lambda name, value: None
    monkeypatch.setattr('nest_clear.main.PLCClient', lambda *args, **kwargs: registers)
    events = EventRecorder(tmp_path / 'runs', run=True)
    app = Application(cfg, 'config/nest_clear.yaml', events=events)
    try:
        states = events.status.data['calibration_chain']
        assert '下针 Z 标定' in states['tool1']['message']
        assert '未做挑取精度标定' in states['tool2']['message']
        assert events.status.data['pickacc']['existing']['tool1']['z_calibrated'] is False
    finally:
        app.close()


def test_z_step_jitter_retry_travel_guard_discard_and_registers(rig):
    from nest_clear.tooloffset.commands import send
    from nest_clear.comm import Handshake, load_contract
    rig.cfg.pick_accuracy.update(z_settle_window_s=.001, z_settle_samples=6, z_jitter_tol_mm=.02,
                                 feeler_gauge_mm=.08)
    rig.plc.request = (1, 150, 2)
    rig.until(lambda: 1 in rig.plc.replies)
    assert rig.plc.replies[1] == (150, {'scan_xyz': (130., 70., -5.), 'pc_tool_id': 2, 'pc_pickacc_tool_id': 2})

    # 到位扫描并拿到第一个 155（工具2 写 pick2_xyz）
    code, coords = rig.request(2, 155, 2)
    assert code == 150
    rig.plc.actual = coords['scan_xyz']
    code, coords = rig.request(3, 155, 2)
    assert code == 155 and list(coords) == ['pick2_xyz', 'pc_tool_id', 'pc_pickacc_tool_id']
    assert coords['pc_tool_id'] == coords['pc_pickacc_tool_id'] == 2

    xyz = coords['pick2_xyz']
    rig.plc.actual = (xyz[0] + .05, xyz[1] - .03, xyz[2])
    rig.plc.request = (4, 156, 2)
    rig.until(lambda: rig.events.status.data['pickacc'].get('phase') == 'tool_in_place')
    send(rig.root, 'pickacc_calculate')
    rig.until(lambda: rig.events.status.data['pickacc'].get('phase') == 'z_step')
    assert 4 not in rig.plc.replies
    assert '0.08 mm 塞尺刚好塞不进去，再按【记录下针 Z】' in rig.events.status.data['pickacc']['message']

    # Z 抖动 > 0.02 mm -> 提示再按且不回复 156
    rig.plc.jitter = 0.025  # ptp = 0.05 > 0.02
    send(rig.root, 'pickacc_record_z')
    rig.until(lambda: '未停稳' in rig.events.status.data['pickacc'].get('message', ''))
    assert rig.events.status.data['pickacc']['z_jitter_mm'] > 0.02
    assert 4 not in rig.plc.replies

    # 实测 Z 在行程内，换算后下针 Z 超出行程 -> 拒绝记录并保留在 z_step
    rig.plc.jitter = 0.0
    rig.plc.actual = (xyz[0] + .05, xyz[1] - .03, -0.01)
    send(rig.root, 'pickacc_record_z')
    rig.until(lambda: '超出 Z 行程' in rig.events.status.data['pickacc'].get('message', ''))
    assert '换算 Z 0.010 mm' in rig.events.status.data['pickacc']['message']
    assert 4 not in rig.plc.replies

    # 在 z_step 阶段作废重测
    send(rig.root, 'pickacc_discard')
    rig.until(lambda: 4 in rig.plc.replies)
    assert rig.plc.replies[4] == (156, {'pc_tool_id': 2, 'pc_pickacc_tool_id': 2})
    e = rig.batch.blackboard.read('pickaccuracy_session')['engine']
    assert e.samples[-1]['discarded'] and e.pending_sample is None

    # 下一轮正常记录 6 次均值换算出的下针 Z
    code, coords = rig.request(5, 150, 2); assert code == 150; rig.plc.actual = coords['scan_xyz']
    code, coords = rig.request(6, 155, 2); assert code == 155
    xyz = coords['pick2_xyz']
    rig.plc.actual = (xyz[0] + .05, xyz[1] - .03, xyz[2])
    rig.plc.request = (7, 156, 2)
    rig.until(lambda: rig.events.status.data['pickacc'].get('phase') == 'tool_in_place')
    send(rig.root, 'pickacc_calculate')
    rig.until(lambda: rig.events.status.data['pickacc'].get('phase') == 'z_step')
    rig.plc.jitter = 0.005  # ptp = 0.01 <= 0.02
    rig.plc.actual = (xyz[0] + .05, xyz[1] - .03, -11.35)
    send(rig.root, 'pickacc_record_z')
    rig.until(lambda: 7 in rig.plc.replies)
    assert rig.plc.replies[7] == (156, {'pc_tool_id': 2, 'pc_pickacc_tool_id': 2})
    assert e.samples[-1]['pick_z_mm'] == pytest.approx(-11.33)
    send(rig.root, 'abort')
    rig.until(lambda: rig.batch.blackboard.read('pickaccuracy_session') is None)

    # 寄存器级 150/155/156 与 40935/40960/40966 校验
    class IO:
        def __init__(self): self.words = {}; self.writes = []
        def write_u16(self, a, v): self.writes.append(a); self.words[a] = v
        def write_real32_block(self, a, v):
            from nest_clear.comm.codec import encode_real32
            self.writes.append(a)
            for i, word in enumerate(sum((encode_real32(x) for x in v), [])): self.words[a + i] = word
    io = IO(); h = Handshake(io, load_contract('config/plc_contract.yaml'), write_readback=False)
    for task_id, func, payload, expected_addrs in (
        (10, 150, {'scan_xyz': (130., 70., -5.), 'pc_tool_id': 1}, [40942, 40935, 40934, 40933]),
        (11, 155, {'pick1_xyz': (100., 30., -5.), 'pc_tool_id': 1}, [40960, 40935, 40934, 40933]),
        (12, 156, {'pc_tool_id': 1}, [40935, 40934, 40933]),
        (13, 155, {'pick2_xyz': (110., 40., -5.), 'pc_tool_id': 2}, [40966, 40935, 40934, 40933]),
    ):
        io.words.clear(); io.writes.clear(); h.write_reply(task_id, func, payload)
        assert io.writes == expected_addrs
        assert io.words[40935] == payload['pc_tool_id']
        assert io.words[40934] == func and io.words[40933] == task_id


@pytest.mark.parametrize('sheet', ['v2', 'v3'])
def test_pick_accuracy_no_feeler_adjust_reading_minus_paper(tmp_path, sheet):
    """12-04 用户定：读数=按下按钮时 PLC 实时 Z；下针深度=读数−纸厚（V2 不扣纸厚）−塞尺间隙 0.02。"""
    session = engine(tmp_path, sheet=sheet, paper_thickness_mm=0.093,
                     feeler_gauge_mm=0.05, target_clearance_mm=0.10, feeler_clearance_adjust=False)
    for live_z in (-6.403, -7.303):
        session.current = min(session.predicted)
        point = session.predicted[session.current]
        session.measured[session.current] = point
        session.phase = 'tool'
        session.plan = ('A', None)
        session.target_pose = session.sent = (*point, -5.)
        session.camera_clamped = False
        session._move_next = lambda: 'continue'
        if sheet == 'v3':
            session.add_sample((*point, live_z))
        else:
            session.add_xy_sample((*point, -5.))
            session.record_z(live_z)
        expected = (live_z - 0.093 if sheet == 'v3' else live_z) - 0.02
        assert session.samples[-1]['pick_z_mm'] == pytest.approx(expected, abs=1e-12)
        assert session.samples[-1]['z_live_mm'] == live_z
