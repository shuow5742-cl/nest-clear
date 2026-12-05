"""T137 PLC 初始化后清空界面所有图像窗口测试。

覆盖：
1. Supervisor 在初始化中上升沿（含首次连接即初始化、运行中重启）递增 plc_init_seq 并写入 plc_init_at；
   急停/暂停/稳态不误增。
2. 纯函数 image_is_current 与 detect_plc_init_change（含父程序重启回 0、首次启动已在初始化后等边界）。
3. Picture.clear_for_plc_init / Picture.poll / App.check_plc_init / _depth_zoom 过滤与清空逻辑，
   且不删除磁盘旧图像文件，新图像到来后正常显示。
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from types import SimpleNamespace

from PIL import Image

from nest_clear.config import load_config
from nest_clear.paths import live_image_file, supervisor_state_file
from nest_clear.supervisor.runner import Supervisor
from nest_clear.ui import app as ui_app
from nest_clear.ui.model import WAITING_IMAGE_TEXT, detect_plc_init_change, image_is_current


class _FakePLC:
    def __init__(self, word=0):
        self.word = word
        self.writes = []

    def read(self, name):
        if name == 'status':
            return self.word
        if name == 'algorithm_ready':
            return 1
        return 0

    def write(self, name, value):
        self.writes.append((name, value))

    def close(self):
        pass


def _make_supervisor(tmp_path, plc):
    script = tmp_path / 'dummy_child.py'
    script.write_text('import time\nwhile True:\n    time.sleep(0.05)\n', encoding='utf-8')
    cfg = load_config('config/nest_clear.yaml')
    cfg = replace(
        cfg,
        record_directory=str(tmp_path),
        supervisor=replace(cfg.supervisor, child_command=(sys.executable, str(script))),
    )
    return Supervisor(cfg, plc)


# ---------------------------------------------------------------------------
# 1. Supervisor：初始化中上升沿递增 plc_init_seq 与更新 plc_init_at
# ---------------------------------------------------------------------------

def test_supervisor_plc_init_seq_first_connect_and_restart(tmp_path):
    plc = _FakePLC(word=0)
    sup = _make_supervisor(tmp_path, plc)
    state_path = supervisor_state_file(tmp_path)
    try:
        # 初始无初始化：seq=0, at=None
        sup.tick()
        data = json.loads(state_path.read_text(encoding='utf-8'))
        assert data['plc_init_seq'] == 0
        assert data['plc_init_at'] is None

        # 暂停 / 循环启动 / 急停均不递增 plc_init_seq
        for word in (1 << 3, 1 << 2, 1 << 6, 0):
            plc.word = word
            sup.tick()
            data = json.loads(state_path.read_text(encoding='utf-8'))
            assert data['plc_init_seq'] == 0
            assert data['plc_init_at'] is None

        # 第一次初始化上升沿 -> seq=1, at 为有效时间戳
        t_before = time.time() - 0.1
        plc.word = 1 << 7
        sup.tick()
        data1 = json.loads(state_path.read_text(encoding='utf-8'))
        assert sup.child is not None
        assert data1['plc_init_seq'] == 1
        assert isinstance(data1['plc_init_at'], float)
        assert data1['plc_init_at'] >= t_before

        # 持续高电平不重复递增
        sup.tick()
        data1_hold = json.loads(state_path.read_text(encoding='utf-8'))
        assert data1_hold['plc_init_seq'] == 1
        assert data1_hold['plc_init_at'] == data1['plc_init_at']

        # 下降沿再上升沿（子进程运行中触发重启）-> seq=2, at 变大
        plc.word = 0
        sup.tick()
        time.sleep(0.02)
        plc.word = 1 << 7
        sup.tick()
        data2 = json.loads(state_path.read_text(encoding='utf-8'))
        assert sup.child is not None
        assert data2['plc_init_seq'] == 2
        assert isinstance(data2['plc_init_at'], float)
        assert data2['plc_init_at'] >= data1['plc_init_at']
    finally:
        sup._stop('测试结束')


def test_supervisor_plc_init_seq_when_first_connected_already_initializing(tmp_path):
    """首次连接即处于初始化中（bit7=1）也视为上升沿。"""
    plc = _FakePLC(word=1 << 7)
    sup = _make_supervisor(tmp_path, plc)
    state_path = supervisor_state_file(tmp_path)
    try:
        sup.tick()
        data = json.loads(state_path.read_text(encoding='utf-8'))
        assert sup.child is not None
        assert data['plc_init_seq'] == 1
        assert isinstance(data['plc_init_at'], float) and data['plc_init_at'] > 0
    finally:
        sup._stop('测试结束')


# ---------------------------------------------------------------------------
# 2. 纯函数：image_is_current 与 detect_plc_init_change
# ---------------------------------------------------------------------------

def test_image_is_current():
    assert image_is_current(None, None) is False
    assert image_is_current(None, 100.0) is False
    assert image_is_current(50.0, None) is True
    assert image_is_current(50.0, 0) is True
    assert image_is_current(50.0, 100.0) is False
    assert image_is_current(100.0, 100.0) is False
    assert image_is_current(100.001, 100.0) is True


def test_detect_plc_init_change_transitions():
    # 缺失/空状态不触发
    assert detect_plc_init_change({}, None, None) == (False, None, None)
    assert detect_plc_init_change(None, None, None) == (False, None, None)

    # 首次读取 seq=0, at=None -> 不触发
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 0, 'plc_init_at': None}, None, None)
    assert (triggered, seq, at) == (False, 0, None)

    # 第一次初始化上升沿
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 1, 'plc_init_at': 1000.0}, seq, at)
    assert (triggered, seq, at) == (True, 1, 1000.0)

    # 稳态轮询不重复触发
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 1, 'plc_init_at': 1000.0}, seq, at)
    assert (triggered, seq, at) == (False, 1, 1000.0)

    # 同序号但 plc_init_at 推进（如 _stop 后刷新时间戳）-> 触发并更新截止时间
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 1, 'plc_init_at': 1000.5}, seq, at)
    assert (triggered, seq, at) == (True, 1, 1000.5)

    # 第二次初始化
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 2, 'plc_init_at': 1050.0}, seq, at)
    assert (triggered, seq, at) == (True, 2, 1050.0)

    # 父程序重启后回到 seq=0, at=None -> 不误清，但保留已有 cutoff
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 0, 'plc_init_at': None}, seq, at)
    assert (triggered, seq, at) == (False, 0, 1050.0)

    # 重启后的首次初始化 -> 触发
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 1, 'plc_init_at': 1100.0}, seq, at)
    assert (triggered, seq, at) == (True, 1, 1100.0)

    # 父程序重启且界面直接看到新一次 seq=1（时间戳变大）-> 仍触发
    triggered, seq, at = detect_plc_init_change({'plc_init_seq': 1, 'plc_init_at': 1200.0}, seq, at)
    assert (triggered, seq, at) == (True, 1, 1200.0)

    # 临时读不到 supervisor.json -> 不丢状态、不触发
    assert detect_plc_init_change({}, seq, at) == (False, 1, 1200.0)

    # 界面在 PLC 已初始化之后才启动 -> 首次即应用 cutoff 并触发清空
    assert detect_plc_init_change({'plc_init_seq': 2, 'plc_init_at': 1300.0}, None, None) == (True, 2, 1300.0)


# ---------------------------------------------------------------------------
# 3. 界面 Picture 过滤、清空与新图恢复（不删除旧文件）
# ---------------------------------------------------------------------------

class _FakeCanvas:
    def __init__(self):
        self.items = []
        self.image = 'old_photo'

    def delete(self, _tag):
        self.items.clear()

    def winfo_width(self):
        return 600

    def winfo_height(self):
        return 400

    def create_text(self, x, y, **kwargs):
        self.items.append(('text', x, y, kwargs))

    def create_image(self, x, y, **kwargs):
        self.items.append(('image', x, y, kwargs))


class _FakePicture:
    """无 Tk 依赖地驱动真实 Picture.poll 与 Picture.clear_for_plc_init。"""
    def __init__(self, path: Path, *, keep_on_missing: bool = False):
        self.path = path
        self.min_mtime_ns = 0
        self.plc_init_at = None
        self.empty_text = '暂无图像'
        self.mtime = None
        self.image = None
        self.photo = None
        self.shown_path = None
        self.results = queue.Queue()
        self.busy = False
        self.size = None
        self.aspect_changed = None
        self.keep_on_missing = keep_on_missing
        self.config_state = {'image': '', 'text': '暂无图像'}
        self._zoom_top = None
        self._zoom_canvas = None

    def winfo_width(self):
        return 120

    def winfo_height(self):
        return 90

    def configure(self, **kwargs):
        self.config_state.update(kwargs)

    config = configure

    def clear_for_plc_init(self, plc_init_at):
        return ui_app.Picture.clear_for_plc_init(self, plc_init_at)

    def poll(self):
        return ui_app.Picture.poll(self)


def _write_png(path: Path, color, mtime_s: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (64, 48), color=color).save(path, format='PNG')
    os.utime(path, (mtime_s, mtime_s))


def test_picture_clear_and_mtime_filter_without_deleting_files(tmp_path, monkeypatch):
    class ImmediateThread:
        def __init__(self, target, daemon=True):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(threading, 'Thread', ImmediateThread)
    monkeypatch.setattr(ui_app.ImageTk, 'PhotoImage', lambda img, **_kw: ('photo', img.size))

    img_path = live_image_file(tmp_path, 'tooloffset_front_latest')
    _write_png(img_path, (200, 10, 10), mtime_s=1000.0)

    pic = _FakePicture(img_path, keep_on_missing=True)
    zoom_canvas = _FakeCanvas()
    pic._zoom_top = SimpleNamespace(winfo_exists=lambda: True)
    pic._zoom_canvas = zoom_canvas

    # 初始化前：正常加载显示旧图
    pic.poll()
    assert pic.image is not None
    assert pic.config_state['text'] == ''

    # PLC 初始化发生在 1010.0：清空控件及放大弹窗，改为"等待新图像"，旧文件不删
    pic.clear_for_plc_init(1010.0)
    assert pic.image is None and pic.photo is None
    assert pic.config_state['image'] == ''
    assert pic.config_state['text'] == WAITING_IMAGE_TEXT
    assert img_path.is_file()  # 旧文件保留在磁盘
    assert zoom_canvas.image is None
    assert any(item[0] == 'text' and item[3].get('text') == WAITING_IMAGE_TEXT for item in zoom_canvas.items)

    # 再次轮询：旧文件 mtime=1000.0 <= 1010.0，不会重新显示
    pic.poll()
    assert pic.image is None
    assert pic.config_state['text'] == WAITING_IMAGE_TEXT

    # 新图像到来（mtime=1020.0 > 1010.0）：正常加载显示
    _write_png(img_path, (10, 200, 10), mtime_s=1020.0)
    pic.poll()
    assert pic.image is not None
    assert pic.config_state['text'] == ''


def test_app_check_plc_init_clears_all_pictures_including_hidden_cone_curve_and_depth_zoom(tmp_path):
    roi_path = live_image_file(tmp_path, 'depthcal_roi')
    center_path = live_image_file(tmp_path, 'depthcal_center')
    _write_png(roi_path, (10, 10, 200), mtime_s=2000.0)
    _write_png(center_path, (200, 200, 10), mtime_s=2000.0)

    pic_home = _FakePicture(live_image_file(tmp_path, 'latest'))
    pic_cam = _FakePicture(live_image_file(tmp_path, 'camcal_latest'), keep_on_missing=True)
    pic_cone = _FakePicture(live_image_file(tmp_path, 'tooloffset_cone_curve'))
    pic_depth = _FakePicture(roi_path)
    for p in (pic_home, pic_cam, pic_cone, pic_depth):
        p.image = object()
        p.photo = object()
        p.config_state = {'image': p.photo, 'text': ''}

    ui = object.__new__(ui_app.App)
    ui.directory = tmp_path
    ui.started_at_ns = 0
    ui._plc_init_seq = None
    ui._plc_init_at = None
    ui._last_main = {'depthcal': {'label': 'P1', 'z': 10.0}}
    ui._depth_fonts = {'body': ('Sans', 10)}
    # 模拟 offset_cone_curve 当前不在 pictures 中（锥尖模式关闭时会被 remove）
    ui.pictures = [pic_home, pic_cam, pic_depth]
    ui.all_pictures = [pic_home, pic_cam, pic_cone, pic_depth]
    ui.offset_cone_curve = pic_cone
    ui.depth_roi_pic = pic_depth

    zoom_canvas = _FakeCanvas()
    info_label = SimpleNamespace(props={}, config=lambda **kw: info_label.props.update(kw))
    ui._depth_zoom = {
        'top': SimpleNamespace(winfo_exists=lambda: True),
        'canvas': zoom_canvas,
        'info': info_label,
        'mode': 'roi',
        'img_sig': 123,
        'pil_image': object(),
        'draw_sig': (123, 600, 400, 'roi'),
    }

    # 无初始化时不清空
    assert ui.check_plc_init({'plc_init_seq': 0, 'plc_init_at': None}) is False
    assert all(p.image is not None for p in (pic_home, pic_cam, pic_cone, pic_depth))

    # 检测到初始化上升沿 -> 全部清空，包括隐藏的 offset_cone_curve 和打开的 depth_zoom
    assert ui.check_plc_init({'plc_init_seq': 1, 'plc_init_at': 2010.0}) is True
    for p in (pic_home, pic_cam, pic_cone, pic_depth):
        assert p.image is None and p.photo is None
        assert p.config_state['text'] == WAITING_IMAGE_TEXT
        assert p.plc_init_at == 2010.0
    assert zoom_canvas.image is None
    assert any(item[0] == 'text' and item[3].get('text') == WAITING_IMAGE_TEXT for item in zoom_canvas.items)

    # _depth_zoom_source 过滤掉旧 ROI 与旧居中图（不删除旧文件）
    assert ui._depth_zoom_source('roi') == (None, None, None)
    assert ui._depth_zoom_source('center') == (None, None, None)
    assert roi_path.is_file() and center_path.is_file()

    # 新图像写入后（mtime > 2010.0），_depth_zoom_source 正常返回
    _write_png(roi_path, (30, 180, 30), mtime_s=2020.0)
    _write_png(center_path, (30, 180, 180), mtime_s=2020.0)
    assert ui._depth_zoom_source('roi')[0] == roi_path
    assert ui._depth_zoom_source('center')[0] == center_path


def test_clear_during_inflight_load_does_not_freeze_picture(tmp_path, monkeypatch):
    """PLC 初始化恰在一次加载结果入队后、被 poll 取走前清空：busy 必须复位，新图照常显示（12-05 现场预览卡“等待新图像”）。"""
    class ImmediateThread:
        def __init__(self, target, daemon=True):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(threading, 'Thread', ImmediateThread)
    monkeypatch.setattr(ui_app.ImageTk, 'PhotoImage', lambda img, **_kw: ('photo', img.size))
    img_path = live_image_file(tmp_path, 'preview_latest')
    _write_png(img_path, (200, 10, 10), mtime_s=1000.0)
    pic = _FakePicture(img_path, keep_on_missing=True)
    pic.busy = True  # 模拟加载线程已把结果放入队列、尚未被 poll 取走
    pic.results.put((img_path, 1000 * 10**9, (120, 90), None, None))
    pic.clear_for_plc_init(1010.0)
    _write_png(img_path, (10, 200, 10), mtime_s=1020.0)
    pic.poll()
    assert pic.image is not None
    assert pic.config_state['text'] == ''
