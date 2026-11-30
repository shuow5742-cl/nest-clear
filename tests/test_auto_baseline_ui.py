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
from pathlib import Path

sys.modules.update(dict.fromkeys(('cv2', 'numpy', 'yaml')))
from PIL import Image
from nest_clear.paths import live_image_file, main_status_file, supervisor_state_file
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
    state.update(active=False, outcome='low', saved=True, jacobian=True, p0=[1, 2, 3])
    app.update_baseline(main, {'child_pid': 123})
    assert '偏低' in panel.result.cget('text') and '已保存' in panel.result.cget('text')
    assert panel.result.cget('bg') == '#fef3c7'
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
finally:
    app.root.destroy()
''', str(tmp_path)], cwd=root, env={**os.environ, 'PYTHONPATH': str(root / 'src')},
        text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
