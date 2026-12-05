import json
import os
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from nest_clear.config import load_config
from nest_clear.paths import live_image_file, main_status_file, supervisor_state_file
from nest_clear.supervisor.runner import Supervisor
from nest_clear.record.live import write_live
from nest_clear.ui.status import MainStatus

class PLC:
    def read(self, name): return {'status': 5, 'algorithm_ready': 1}.get(name, 0)
    def write(self, name, value): pass
    def close(self): pass

def test_supervisor_state(tmp_path):
    cfg=replace(load_config('config/nest_clear.yaml'), record_directory=str(tmp_path))
    s=Supervisor(cfg,PLC()); s.tick(); s._publish(); state=json.loads(supervisor_state_file(tmp_path).read_text())
    assert state['pid']==os.getpid() and state['word']==5 and state['plc_connected'] is True
    assert state['plc_last_read'] and state['heartbeat_last_write'] and state['algorithm_ready']==1
    assert state['child_state']=='未启动'

def test_status_and_images(tmp_path):
    status=MainStatus(tmp_path)
    for row in ({'event':'mode_change','mode':'挑毛中'},{'event':'request','task_id':3,'func':20},{'event':'reply','reply_func':999,'wall':'now'},{'event':'camcal_step','sequence':1,'plan':[[1,2,3]]},{'event':'tooltip_detect','delta':[1,2,3]}): status.observe(row)
    status.flush(); data=json.loads(main_status_file(tmp_path).read_text()); assert data['mode']=='挑毛中' and data['task_id']==3 and data['last_reply_func']==999
    assert data['camcal']['sequence']==1 and data['tooltip']['history'][0]['delta']==[1,2,3]
    for name in ('camcal_latest','calib_front_latest','calib_side_latest'):
        write_live(tmp_path,name,np.zeros((8,8,3),dtype=np.uint8)); assert live_image_file(tmp_path,name).is_file()

def test_ui_restarts_and_gives_up(tmp_path,monkeypatch):
    cfg=replace(load_config('config/nest_clear.yaml'),record_directory=str(tmp_path)); s=Supervisor(cfg,PLC())
    clock=[100.0]; monkeypatch.setattr('nest_clear.supervisor.runner.time.monotonic',lambda:clock[0]); starts=[]
    class Process:
        pid=99
        def poll(self): return 1
    monkeypatch.setattr('nest_clear.supervisor.runner.subprocess.Popen',lambda *a,**k: starts.append(a) or Process())
    s._ui_tick()
    for _ in range(5):
        s._ui_tick(); clock[0]+=5; s._ui_tick()
    assert len(starts)==5 and s._ui_disabled

@pytest.mark.skipif(not os.environ.get('DISPLAY'),reason='无 DISPLAY')
@pytest.mark.parametrize('geometry', ['1366x768', '1920x1080'])
def test_home_layout_with_system_python(tmp_path, geometry):
    import subprocess
    import tkinter
    from pathlib import Path
    python = Path('/usr/bin/python3')
    if not python.exists():
        pytest.skip('系统 Python 不存在')
    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    code = '''
import sys, time
from nest_clear.ui.app import App
from nest_clear.ui.demo import write_demo
write_demo(sys.argv[1], initial=True)
app = App(sys.argv[1], 50, page='main', ignore_before_ns=0)
try:
    app.root.state('normal')
    app.root.attributes('-zoomed', False)
    app.root.geometry(sys.argv[2])
    app.refresh()
    for index in range(4):
        app.table.insert('', 'end', iid=f'test-{index}')
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        app.root.update()
        time.sleep(0.01)
    for content in (app.bits[0].master, app.pick_values['盘号'].master):
        body = content.master
        for widget in content.winfo_children():
            bottom = widget.winfo_rooty() + widget.winfo_height()
            for ancestor in (body, body.master, body.master.master, app.home):
                assert bottom <= ancestor.winfo_rooty() + ancestor.winfo_height(), (widget, ancestor)
    for table, count in ((app.process_table, 2), (app.reply_table, 5), (app.table, 4)):
        bbox = table.bbox(table.get_children()[count - 1])
        assert bbox and bbox[1] + bbox[3] <= table.winfo_height(), (table, bbox)
    if sys.argv[2] == '1920x1080':
        assert app.bits[3].winfo_y() - app.bits[0].winfo_y() == 30
finally:
    app.root.destroy()
'''
    result = subprocess.run([str(python), '-c', code, str(tmp_path), geometry],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='无 DISPLAY')
@pytest.mark.parametrize('enabled', [False, True], ids=['off', 'on'])
def test_home_exposure_button_fits_below_film_button(tmp_path, enabled):
    import tkinter
    from nest_clear.ui.app import App
    from nest_clear.ui.demo import write_demo

    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    write_demo(tmp_path, initial=True, exposure_gate=enabled)
    app = App(tmp_path, 50, page='main', ignore_before_ns=0)
    try:
        app.root.state('normal')
        app.root.attributes('-zoomed', False)
        app.root.geometry('1366x768')
        app.refresh()
        app.root.update()
        film, exposure = app.film_button, app.exposure_gate_button
        assert film.winfo_viewable() and exposure.winfo_viewable()
        assert exposure.winfo_rooty() >= film.winfo_rooty() + film.winfo_height()
        assert exposure.winfo_rootx() + exposure.winfo_width() == film.winfo_rootx() + film.winfo_width()
        assert exposure.winfo_width() >= exposure.winfo_reqwidth()
        assert exposure.winfo_rootx() + exposure.winfo_width() <= app.home.winfo_rootx() + app.home.winfo_width()
        toolbar = film.master
        buttons = sorted(toolbar.winfo_children(), key=lambda button: button.winfo_rootx())
        assert [button.cget('text').split('：', 1)[0] for button in buttons] == [
            '重复定位记录', '重复定位测试', '主流程测试模式（菲林片）',
        ]
        card = toolbar.master
        for button in buttons:
            assert button.winfo_width() >= button.winfo_reqwidth()
            assert card.winfo_rootx() <= button.winfo_rootx()
            assert button.winfo_rootx() + button.winfo_width() <= card.winfo_rootx() + card.winfo_width()
        assert exposure.cget('text') == '裸露筛选（层下/难挑不挑）：' + ('开' if enabled else '关')
        assert app.exposure_button.cget('text') == '曝光自测'
        assert bool(app.covered_count_label.winfo_viewable()) is enabled
        if enabled:
            assert app.covered_count_label.cget('text') == '层下 2 · 难挑 1'
    finally:
        app.root.destroy()


@pytest.mark.skipif(not os.environ.get('DISPLAY'),reason='无 DISPLAY')
@pytest.mark.parametrize('geometry', ['1366x768', '1680x1050', '1920x1080'])
def test_home_tables_fit_window(tmp_path, geometry):
    import tkinter
    from nest_clear.ui.app import App
    from nest_clear.ui.demo import write_demo
    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    write_demo(tmp_path, initial=True)
    status_path = main_status_file(tmp_path)
    status = json.loads(status_path.read_text())
    status['calibration_chain'] = {
        'tool1': {'ok': True, 'message': '工具1：标定链有效'},
        'tool2': {'ok': False, 'message': '工具2：挑取精度标定结果无效，请重做挑取精度标定（' + '详细诊断' * 100 + '）'},
    }
    status_path.write_text(json.dumps(status, ensure_ascii=False))
    app = App(tmp_path, 50, page='main', ignore_before_ns=0)
    try:
        try:
            app.root.state('normal')
            app.root.attributes('-zoomed', False)
        except tkinter.TclError:
            pass
        app.root.geometry(geometry)
        app.refresh()
        for index in range(4):
            app.table.insert('', 'end', iid=f'test-{index}')
        for _ in range(5):
            app.root.update()
        for table, count in ((app.process_table, 2), (app.reply_table, 5), (app.table, 4)):
            row = table.get_children()[count - 1]
            bbox = table.bbox(row)
            assert bbox and bbox[1] + bbox[3] <= table.winfo_height()
        for table in (app.process_table, app.reply_table):
            bbox = table.bbox(table.get_children()[-1])
            assert table.winfo_height() - bbox[1] - bbox[3] <= 4
        chain_labels = app.calibration_chain_labels
        assert chain_labels['tool1'].cget('text') == '工具1：标定链有效'
        assert chain_labels['tool2'].cget('text') == '工具2：挑取精度标定结果无效，请重做挑取精度标定'
        for label in chain_labels.values():
            assert label.winfo_viewable()
            assert label.winfo_width() >= label.winfo_reqwidth()
            assert label.winfo_rootx() + label.winfo_width() <= app.home.winfo_rootx() + app.home.winfo_width()
            assert label.winfo_rooty() + label.winfo_height() <= app.table.winfo_rooty()
        from tkinter import font as tkfont
        assert tkfont.Font(root=app.root, font=app.bits[0].cget('font')).actual('size') == 12
        assert tkfont.Font(root=app.root, font=app.pick_values['盘号'].cget('font')).actual('size') == 12
        for widgets in (app.bits[::3], list(app.pick_values.values())[::2]):
            assert all(22 <= second.winfo_y() - first.winfo_y() <= 34
                       for first, second in zip(widgets, widgets[1:]))
            content = widgets[0].master
            body = content.master
            assert content.winfo_y() == 0
            assert content.winfo_height() <= body.winfo_height()
            for widget in content.winfo_children():
                bottom = widget.winfo_rooty() + widget.winfo_height()
                for ancestor in (body, body.master, body.master.master, app.home):
                    assert bottom <= ancestor.winfo_rooty() + ancestor.winfo_height()
        if geometry == '1920x1080':
            assert app.table.winfo_height() >= 26 * 7
    finally:
        app.root.destroy()


@pytest.mark.skipif(not os.environ.get('DISPLAY'),reason='无 DISPLAY')
def test_ui_smoke(tmp_path, monkeypatch):
    import tkinter
    from nest_clear.ui.app import App
    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    from nest_clear.ui.demo import write_demo
    write_demo(tmp_path, initial=True)
    app = App(tmp_path, 50, page='camcal', ignore_before_ns=0)
    app.root.geometry('1366x768')
    try:
        for i in range(app.tabs.index('end')):
            app.tabs.select(i); app.refresh(); app.root.update()
        assert app.tabs.index('end') == 7
        class Screenshot:
            def save(self, path): path.write_bytes(b'png')
        monkeypatch.setattr('nest_clear.ui.app.ImageGrab.grab', lambda **kwargs: Screenshot())
        target = tmp_path / 'screen.png'
        app.capture_and_exit(target)
        assert target.read_bytes() == b'png'
    finally:
        try: app.root.destroy()
        except tkinter.TclError: pass


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='无 DISPLAY')
def test_restart_ignores_old_pictures_until_updated(tmp_path):
    import time
    import tkinter
    from PIL import Image
    from nest_clear.ui.app import App
    from nest_clear.ui.demo import write_demo
    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    write_demo(tmp_path, initial=True)
    app = App(tmp_path, 50, page='main')
    try:
        app.refresh()
        for _ in range(4):
            app.poll_pictures()
            app.root.update()
            time.sleep(0.02)
        assert all(pic.image is None and pic.cget('text') == '暂无图像' for pic in app.pictures)
        assert len(app.reply_table.get_children()) == 5
        assert app.pick_values['盘号'].cget('text') == '1'
        path = live_image_file(tmp_path, 'latest')
        Image.new('RGB', (32, 24), 'red').save(path, format='JPEG')
        for _ in range(15):
            app.poll_pictures()
            app.root.update()
            if app.pictures[0].image is not None:
                break
            time.sleep(0.02)
        assert app.pictures[0].image is not None
        assert app.pictures[0].cget('text') == ''
    finally:
        try: app.root.destroy()
        except tkinter.TclError: pass

def test_no_display_does_not_start_ui(tmp_path, monkeypatch):
    cfg=replace(load_config('config/nest_clear.yaml'),record_directory=str(tmp_path)); s=Supervisor(cfg,PLC())
    monkeypatch.delenv('DISPLAY',raising=False)
    monkeypatch.setattr('nest_clear.supervisor.runner.subprocess.Popen',lambda *a,**k: pytest.fail('不应启动界面'))
    monkeypatch.setattr(s,'tick',lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    s.run(); assert s._ui_disabled


def test_ui_system_python_imports():
    import subprocess
    import sys
    from pathlib import Path
    python = Path('/usr/bin/python3')
    if not python.exists(): pytest.skip('/usr/bin/python3 不存在')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src')
    result = subprocess.run([str(python), '-c', "import sys; sys.modules.update(dict.fromkeys(('cv2','numpy','yaml'))); import nest_clear.ui.app, nest_clear.ui.model, nest_clear.ui.demo, nest_clear.ui.status; assert 'autoweaver' not in sys.modules"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

def test_supervisor_ui_python_and_source_path(tmp_path, monkeypatch):
    from pathlib import Path
    cfg=replace(load_config('config/nest_clear.yaml'), record_directory=str(tmp_path))
    cfg=replace(cfg, ui=replace(cfg.ui, python='/custom/python'))
    supervisor=Supervisor(cfg,PLC()); captured={}
    def start(command, **kwargs):
        captured.update(command=command, **kwargs)
        return SimpleNamespace(pid=123)
    monkeypatch.setattr('nest_clear.supervisor.runner.subprocess.Popen', start)
    monkeypatch.setenv('PYTHONPATH', '/existing/path')
    supervisor._ui_tick()
    assert captured['command'][:3] == ['/custom/python','-m','nest_clear.ui']
    assert captured['env']['PYTHONPATH'].split(os.pathsep) == [str(Path(__file__).resolve().parents[1] / 'src'), '/existing/path']


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='无 DISPLAY')
def test_depthcal_1920x1080_layout_and_zoom_with_system_python(tmp_path):
    import subprocess
    import tkinter
    from pathlib import Path
    python = Path('/usr/bin/python3')
    if not python.exists():
        pytest.skip('系统 Python 不存在')
    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    code = '''
import os, sys, time
from PIL import Image
sys.modules.update(dict.fromkeys(('cv2', 'numpy', 'yaml')))
from nest_clear.paths import live_image_file
from nest_clear.ui.app import App
from nest_clear.ui.demo import write_demo

root_dir = sys.argv[1]
write_demo(root_dir, initial=True, depthcal_state='done_skip')
app = App(root_dir, 50, page='depthcal', ignore_before_ns=0)
try:
    try:
        app.root.state('normal')
        app.root.attributes('-zoomed', False)
    except Exception:
        pass
    app.root.geometry('1920x1080+0+0')
    app.refresh()
    for _ in range(20):
        app.poll_pictures()
        app.root.update()
        time.sleep(0.015)
    rw, rh = app.depth_roi_pic.winfo_width(), app.depth_roi_pic.winfo_height()
    assert rw >= 480 and rh >= 480, (rw, rh)
    assert abs(rw - rh) <= 2, (rw, rh)
    assert app.depth_plane_grid.winfo_rooty() >= app.depth_roi_pic.winfo_rooty() + rh
    assert app.depth_table.winfo_height() >= 150
    assert app.depth_curves.winfo_height() >= 380

    # 打开放大窗口并确认有画面、随样本刷新、可切换整幅居中图
    top = app.open_depth_zoom()
    for _ in range(10):
        app.root.update()
        time.sleep(0.01)
    canvas = app._depth_zoom['canvas']
    assert getattr(canvas, 'image', None) is not None
    roi_path = live_image_file(root_dir, 'depthcal_roi')
    Image.new('RGB', (512, 512), 'navy').save(roi_path, format='JPEG')
    ns = time.time_ns() + 5_000_000_000
    os.utime(roi_path, ns=(ns, ns))
    app._refresh_depth_zoom(reschedule=False)
    assert '512×512' in app._depth_zoom['info'].cget('text')
    app.set_depth_zoom_mode('center')
    app.root.update()
    assert getattr(canvas, 'image', None) is not None
    assert '1006×759' in app._depth_zoom['info'].cget('text')
    top.destroy()
finally:
    app.root.destroy()
'''
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src')
    result = subprocess.run([str(python), '-c', code, str(tmp_path)], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='无 DISPLAY')
def test_all_click_to_enlarge_entries_with_system_python(tmp_path):
    """使用系统 Python 屏蔽 cv2/numpy/yaml，实测所有页面点击放大入口均能打开且显示非空图像。"""
    import subprocess
    import tkinter
    from pathlib import Path
    python = Path('/usr/bin/python3')
    if not python.exists():
        pytest.skip('系统 Python 不存在')
    try:
        probe = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip('DISPLAY 不可连接')
    probe.destroy()
    code = '''
import json, os, sys, time
from pathlib import Path
from PIL import Image
sys.modules.update(dict.fromkeys(('cv2', 'numpy', 'yaml')))
from nest_clear.paths import live_image_file, main_status_file, supervisor_state_file
from nest_clear.ui.app import App
from nest_clear.ui.demo import write_demo

root_dir = sys.argv[1]
write_demo(root_dir, initial=True, offset_state='align', pickacc_state='tool_in_place',
           tooltip_state='in_range', camcal_state='running', depthcal_state='coarse')
# 补齐 4024x3036 大图与各页实时图（含手动/自动基准图与异常原图）
for big_name in ('latest', 'camcal_latest', 'pickacc_latest'):
    Image.new('RGB', (4024, 3036), '#204080').save(live_image_file(root_dir, big_name), format='JPEG')
for small_name, color in (('baseline_front', '#205050'), ('baseline_side', '#504020'),
                          ('auto_baseline_front', '#306040'), ('auto_baseline_side', '#603040'),
                          ('pickacc_crop', '#705020'), ('tooloffset_tri_1', '#104050')):
    Image.new('RGB', (600, 600), color).save(live_image_file(root_dir, small_name), format='JPEG')
extra_path = Path(root_dir) / 'err_raw.png'
Image.new('RGB', (1280, 960), '#502060').save(extra_path)

app = App(root_dir, 50, page='home', ignore_before_ns=0)
try:
    try:
        app.root.state('normal')
        app.root.attributes('-zoomed', False)
    except Exception:
        pass
    app.root.geometry('1920x1080+0+0')
    app.refresh()

    def pump(n=12):
        for _ in range(n):
            app.poll_pictures()
            app.root.update()
            time.sleep(0.015)

    def check_enlarge(page, pic, label):
        app.select_page(page)
        app.root.update()
        deadline = time.monotonic() + 3.0
        while pic.image is None and time.monotonic() < deadline:
            app.poll_pictures()
            app.root.update()
            time.sleep(0.015)
        assert pic.image is not None, f'{label}: 缩略图未加载'
        pic.event_generate('<Button-1>', x=10, y=10)
        pump(6)
        tops = [w for w in app.root.winfo_children() if w.winfo_class() == 'Toplevel']
        assert tops, f'{label}: 未弹出放大窗口'
        top = tops[-1]
        assert top.winfo_viewable() == 1 and top.winfo_ismapped() == 1, f'{label}: 放大窗口不可见'
        canvases = [c for c in top.winfo_children() if c.winfo_class() == 'Canvas']
        assert canvases and getattr(canvases[0], 'image', None) is not None, f'{label}: 画布无图像'
        if hasattr(top, '_zoom_state'):
            s0 = top._zoom_state['scale']
            canvases[0].event_generate('<Button-4>', x=50, y=50)
            app.root.update()
            assert top._zoom_state['scale'] > s0, f'{label}: 滚轮放大无效'
        top.destroy()
        app.root.update()

    # 1) 主页、相机标定、工具偏移(三角图+双侧图)、挑取精度(全景+裁剪)、手动基准、换针对刀、深度标定
    check_enlarge('home', app.home_picture, '主页 latest')
    check_enlarge('camera', app.cam_picture, '相机标定 camcal_latest')
    check_enlarge('offset', app.offset_tri_pics[0], '工具偏移 tooloffset_tri_1')
    check_enlarge('offset', app.offset_front_pic, '工具偏移 tooloffset_front_latest')
    check_enlarge('offset', app.offset_side_pic, '工具偏移 tooloffset_side_latest')
    check_enlarge('pickacc', app.pickacc_picture, '挑取精度 pickacc_latest')
    check_enlarge('pickacc', app.pickacc_crop_picture, '挑取精度 pickacc_crop')
    check_enlarge('baseline', app.baseline_views['front']['picture'], '对刀基准 baseline_front')
    check_enlarge('baseline', app.baseline_views['side']['picture'], '对刀基准 baseline_side')
    check_enlarge('toolcal', app.tip_pictures['front'], '换针对刀 calib_front_latest')
    check_enlarge('toolcal', app.tip_pictures['side'], '换针对刀 calib_side_latest')
    app.update_tip({'phase': 'confirm_move', 'target_uv': {'front': [320, 242], 'side': [310, 230]},
                    'tip_readings': {'front': {'tip_uv': [323, 240]}, 'side': {'tip_uv': [308, 233]}}})
    assert '像素误差 (-3.00, +2.00) px' in app.tip_readouts['front'].cget('text')
    assert '像素误差 (+2.00, -3.00) px' in app.tip_readouts['side'].cget('text')
    check_enlarge('depth', app.depth_roi_pic, '下针深度 depthcal_roi')

    # 2) 自动对刀基准面板两路放大
    main_path = main_status_file(root_dir)
    original_main = main_path.read_text(encoding='utf-8')
    main = json.loads(original_main)
    main.update(mode='对刀基准自动建立中',
                auto_baseline={'session': 's1', 'active': True, 'stage': '采样', 'steps': 1, 'max_moves': 10})
    main_path.write_text(json.dumps(main), encoding='utf-8')
    supervisor_path = supervisor_state_file(root_dir)
    supervisor = json.loads(supervisor_path.read_text(encoding='utf-8'))
    supervisor.update(child_pid=os.getpid(), child_state='运行')
    supervisor_path.write_text(json.dumps(supervisor), encoding='utf-8')
    app.refresh()
    pump(6)
    check_enlarge('baseline', app.auto_baseline_panel.pictures['front'], '自动基准 auto_baseline_front')
    check_enlarge('baseline', app.auto_baseline_panel.pictures['side'], '自动基准 auto_baseline_side')
    main_path.write_text(original_main, encoding='utf-8')
    app.refresh()

    # 3) 异常详情 open_image 放大
    top_img = app.open_image(extra_path)
    pump(4)
    assert top_img is not None and top_img.winfo_viewable() == 1
    canvases = [c for c in top_img.winfo_children() if c.winfo_class() == 'Canvas']
    assert canvases and getattr(canvases[0], 'image', None) is not None
    top_img.destroy()
finally:
    app.root.destroy()
'''
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src')
    result = subprocess.run([str(python), '-c', code, str(tmp_path)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
