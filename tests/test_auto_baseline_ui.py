"""Use the deployed Python interpreter for the automatic baseline page."""

import os
from pathlib import Path
import subprocess

import pytest


def test_automatic_baseline_tk_page(tmp_path):
    if not os.environ.get('DISPLAY'):
        pytest.skip('需要虚拟 X 显示')
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(['/usr/bin/python3', '-c', r'''
import json
import os
import sys
import time
from pathlib import Path

sys.modules.update(dict.fromkeys(('cv2', 'numpy', 'yaml')))
from PIL import Image
from nest_clear.baseline.tip_display import HOLD_FG, TipDisplay, TipDisplayConfig, hold_image_path, publish_hold_deadline
from nest_clear.paths import live_image_file, main_status_file, supervisor_state_file, tooltip_preview_file
from nest_clear.tooloffset.commands import command_path
from nest_clear.ui.app import App

directory = Path(sys.argv[1])
for name in ('front', 'side'):
    path = live_image_file(directory, f'auto_baseline_{name}')
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (1920, 1080), 'gray').save(path)
app = App(directory)
try:
    state = {'session': 't97', 'active': True, 'tool': 2, 'stage': '第 2 轮 扫Y',
             'steps': 80, 'curves': {'front': [(0, 3), (1, 5), (2, 3)], 'side': [(0, 8), (1, 9), (2, 6)]},
             'curve_peaks': {'front': 1, 'side': .8}, 'scan_axis': 'Y'}
    main = {'mode': '对刀基准自动建立中', 'auto_baseline': state}
    main_path = main_status_file(directory)
    main_path.parent.mkdir(parents=True, exist_ok=True)
    main_path.write_text(json.dumps(main))
    supervisor_state_file(directory).write_text(json.dumps({'pid': os.getpid(), 'child_pid': os.getpid()}))
    app.refresh()
    app.root.update_idletasks()
    assert app.tabs.select() == str(app.baseline)
    panel = app.auto_baseline_panel
    assert panel.frame.winfo_ismapped()
    assert not app.baseline_start.instate(['!disabled'])
    assert not app.baseline_measure.instate(['!disabled'])
    assert '扫Y' in panel.progress.cget('text')
    assert len(panel.plots['front'].find_all()) >= 10
    for picture in panel.pictures.values():
        picture.poll()
        assert picture.image is None  # stale file predates the UI
    panel.abort.invoke()
    command = json.loads(command_path(directory).read_text())
    assert command['command'] == 'auto_baseline_abort'
    assert command['params'] == {'session': 't97'}
    state.update(active=False, outcome='low', saved=True, jacobian=True, p0=[1, 2, 3],
                 ratios={'front': 0.985, 'side': 0.942})
    app.update_baseline(main, {'child_pid': 123})
    result_text = panel.result.cget('text')
    assert '偏低' in result_text and '已保存' in result_text
    assert '98.5%' in result_text and '94.2%' in result_text
    assert panel.result.cget('bg') == '#fef3c7'
    state.update(jacobian=False, jacobian_pending=True, message='激励不足，换针时自动探测')
    app.update_baseline(main, {'child_pid': 123})
    result_text = panel.result.cget('text')
    assert '雅可比  待定' in result_text and '激励不足' in result_text
    panel.manual.invoke()
    assert not panel.visible
    state.update(session='t97-next', outcome='failed', saved=False, message='侧面在最佳双路点清晰度只有 78%')
    app.update_baseline(main, {'child_pid': 123})
    assert panel.visible and '78%' in panel.result.cget('text')
    assert panel.result.cget('bg') == '#fee4e2'
    app.select_page('主页')
    main['mode'] = '空闲'
    state.update(session='t97-fast-failure')
    main_path.write_text(json.dumps(main))
    app.refresh()
    assert app.tabs.select() == str(app.baseline)

    hit = {'tip_uv': [753.4, 502.6], 'edge_width_px': 1.35, 'detection_status': '精定位',
           'image_size': [1920, 1080], 'percent': 97, 'peak': 1.0}
    miss = {**hit, 'tip_uv': None, 'detection_status': '未识别', 'percent': None, 'edge_width_px': None}
    tracker = TipDisplay()
    assert tracker.observe(hit, now=100) is None
    for i in range(4):
        hold = tracker.observe(miss, now=100.1 + .05*i)
        assert hold['values'] == hit
    assert tracker.observe(miss, now=100.3) is None
    assert tracker.observe(hit, now=101) is None
    assert tracker.observe(miss, now=101.1) is not None
    assert tracker.observe(miss, now=101.6) is None
    assert tracker.observe(hit, now=101.61) is None
    assert tracker.observe(miss, now=101.62) is not None
    assert TipDisplay(TipDisplayConfig(loss_frames=1)).observe(miss, now=100) is None

    def wait_image(picture, expected):
        end = time.monotonic() + 3
        while time.monotonic() < end:
            picture.poll()
            app.root.update_idletasks()
            if getattr(picture, 'shown_path', None) == expected:
                return
            time.sleep(.015)
        raise AssertionError(f'图像未切换到 {expected}')

    hold = {'until': time.time() + 10, 'values': hit}
    preview_path = tooltip_preview_file(directory)
    raw = {**miss, 'updated_at': time.time(), 'tip_hold': hold}
    preview_path.write_text(json.dumps({'cameras': {'front': raw}}))
    for phase, preview in [('live', {}), ('prepare', {'front': {'on': True}})]:
        baseline = {'baseline': {'phase': phase, 'tool': 1, 'preview': preview}}
        app.update_baseline(baseline, {'child_pid': 123})
        front = app.baseline_views['front']
        assert front['focus_badge'].cget('text') == '暂未识别'
        assert '753.40' in front['detail'].cget('text') and front['detail'].cget('fg') == HOLD_FG
        assert '暂未识别' in app.baseline_overall.cget('text')
        assert not app.baseline_measure.instate(['!disabled'])
    normal = front['picture'].path
    normal.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (640, 480), 'white').save(normal)
    Image.new('RGB', (640, 480), 'gray').save(hold_image_path(normal))
    publish_hold_deadline(normal, hold)
    wait_image(front['picture'], hold_image_path(normal))
    raw['tip_hold']['until'] = time.time() - 1
    raw['updated_at'] = time.time()
    publish_hold_deadline(normal, raw['tip_hold'])
    preview_path.write_text(json.dumps({'cameras': {'front': raw}}))
    app.update_baseline(baseline, {'child_pid': 123})
    assert front['focus_badge'].cget('text') != '暂未识别'
    wait_image(front['picture'], normal)
    preview_path.write_text(json.dumps({'cameras': {'front': {**hit, 'updated_at': time.time()}}}))
    app.update_baseline(baseline, {'child_pid': 123})
    assert '753.40' in front['detail'].cget('text') and front['detail'].cget('fg') != HOLD_FG

    hold['until'] = time.time() + 1
    state.update(session='t97-hold', active=True, outcome=None, views={'front': {'uv': None}},
                 tip_holds={'front': {'until': hold['until'], 'values': {'tip_uv': hit['tip_uv'], 'edge': 1.35, 'ratio': .97}}})
    app.update_baseline({'auto_baseline': state}, {'child_pid': 123})
    assert '暂未识别' in panel.metrics['front'].cget('text') and panel.metrics['front'].cget('fg') == HOLD_FG
    state.update(views={'front': {'uv': hit['tip_uv'], 'edge': 1.35}}, tip_holds={})
    app.update_baseline({'auto_baseline': state}, {'child_pid': 123})
    assert '暂未识别' not in panel.metrics['front'].cget('text')
    app.update_tip({'tip_holds': {'front': hold}, 'tip_readings': {'front': miss}})
    assert '753.40' in app.tip_readouts['front'].cget('text') and app.tip_readouts['front'].cget('fg') == HOLD_FG
    app.update_tip({'tip_readings': {'front': hit}})
    assert '已识别' in app.tip_readouts['front'].cget('text') and app.tip_readouts['front'].cget('fg') != HOLD_FG
    app.update_tip({'jacobian_status': '未测', 'jacobian_rejection': '侧面 Y 横向响应超限'})
    assert '待探测（侧面 Y 横向响应超限）' in app.tip_details.cget('text')

    # 验证收到 100+40905=3 进入准备阶段时：立即切页、显示准备提示、并在准备阶段即展示画面，失败后保留画面
    app.select_page('主页')
    prep_state = {
        'session': 't103-prep',
        'active': True,
        'tool': 1,
        'phase': 'prepare',
        'stage': '准备',
        'message': '准备中：关闭预览、打开相机、采图识别…',
        'steps': 0,
        'max_moves': 250,
    }
    main_path.write_text(json.dumps({'mode': '空闲', 'request_func': 100, 'plc_tool_id': 3, 'auto_baseline': prep_state}))
    app.refresh()
    app.root.update_idletasks()
    assert app.tabs.select() == str(app.baseline)
    assert panel.frame.winfo_ismapped()
    assert '准备中：关闭预览、打开相机、采图识别…' in panel.progress.cget('text')
    for name in ('front', 'side'):
        path = live_image_file(directory, f'auto_baseline_{name}')
        Image.new('RGB', (640, 480), 'white').save(path)
        wait_image(panel.pictures[name], path)
        assert panel.pictures[name].image is not None

    prep_fail = {
        **prep_state,
        'active': False,
        'phase': 'failed',
        'stage': '失败',
        'outcome': 'failed',
        'reply_code': 131,
        'message': '正面：未识别到可靠针尖（识别成功 2/5 帧，要求至少 3/5 帧）',
    }
    main_path.write_text(json.dumps({'mode': '空闲', 'auto_baseline': prep_fail}))
    app.refresh()
    app.root.update_idletasks()
    assert panel.visible and '2/5' in panel.result.cget('text')
    for name in ('front', 'side'):
        panel.pictures[name].poll()
        assert panel.pictures[name].image is not None
finally:
    app.root.destroy()
''', str(tmp_path)], cwd=root, env={**os.environ, 'PYTHONPATH': str(root / 'src')},
        text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
