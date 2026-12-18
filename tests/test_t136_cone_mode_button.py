"""T136 标定尖下针标定模式按钮反馈测试：原因纯函数、弹窗提示、异常捕获与按钮状态。"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from nest_clear.cone_depth_mode import may_change_mode, read_mode, start_session, write_mode
from nest_clear.paths import main_status_file, supervisor_state_file
from nest_clear.ui import app as ui_app
from nest_clear.ui.model import cone_mode_block_reason


SESSION_MSG = '标定尖下针标定会话进行中（从 PLC 发 90 开始到 130 汇总结束）。请等本次结束，或先点【放弃本次标定】后再切换。'


class DummyWidget:
    def __init__(self):
        self.props = {}
        self.visible = False

    def config(self, **kw):
        self.props.update(kw)

    def grid(self, *a, **kw):
        self.visible = True

    def grid_remove(self):
        self.visible = False


def _write_state(tmp_path, supervisor, main):
    sup_path = supervisor_state_file(tmp_path)
    sup_path.parent.mkdir(parents=True, exist_ok=True)
    if supervisor is not None:
        sup_path.write_text(json.dumps(supervisor), encoding='utf-8')
    main_path = main_status_file(tmp_path)
    main_path.parent.mkdir(parents=True, exist_ok=True)
    if main is not None:
        main_path.write_text(json.dumps(main), encoding='utf-8')


def _make_toggle_ui(tmp_path):
    ui = object.__new__(ui_app.App)
    ui.directory = tmp_path
    ui.root = DummyWidget()
    ui.refreshed = 0
    ui.refresh = lambda: setattr(ui, 'refreshed', ui.refreshed + 1)
    return ui


# ---------------------------------------------------------------------------
# 1. cone_mode_block_reason 纯函数各分支与 may_change_mode 一致性
# ---------------------------------------------------------------------------

def test_cone_mode_block_reason_allowed_cases():
    sup_idle = {'pid': 100, 'child_pid': 200, 'child_state': '运行'}
    assert cone_mode_block_reason(sup_idle, {'mode': '空闲'}, busy=False) is None

    sup_no_child = {'pid': 100, 'child_pid': None, 'child_state': '未运行'}
    assert cone_mode_block_reason(sup_no_child, {}, busy=False) is None


def test_cone_mode_block_reason_session_active_takes_precedence():
    sup = {'pid': 100, 'child_pid': 200, 'child_state': '运行'}
    assert cone_mode_block_reason(sup, {'mode': '空闲'}, busy=True) == SESSION_MSG
    assert cone_mode_block_reason(sup, {'mode': '工具偏移标定中'}, busy=True) == SESSION_MSG


@pytest.mark.parametrize('mode', ['挑毛中', '工具偏移标定中', '相机标定中', '下针深度标定中'])
def test_cone_mode_block_reason_main_non_idle(mode):
    sup = {'pid': 100, 'child_pid': 200, 'child_state': '运行'}
    assert cone_mode_block_reason(sup, {'mode': mode}, busy=False) == f'主程序当前状态：{mode}，空闲后才能切换。'


def test_cone_mode_block_reason_not_running_or_not_ready():
    # 父程序未运行 / 状态缺失
    for sup in ({}, None, {'pid': None}):
        reason = cone_mode_block_reason(sup, {'mode': '空闲'}, busy=False)
        assert reason is not None
        assert '未运行' in reason or '未就绪' in reason

    # 主程序已启动但 main_status 无 mode
    sup_child = {'pid': 100, 'child_pid': 200, 'child_state': '运行'}
    for main in ({}, None, {'mode': ''}):
        reason = cone_mode_block_reason(sup_child, main, busy=False)
        assert reason is not None
        assert '未就绪' in reason

    # 父程序标记 child_state 为启动中/运行/就绪，但尚无 child_pid
    for state in ('启动中', '运行', '就绪'):
        reason = cone_mode_block_reason({'pid': 100, 'child_pid': None, 'child_state': state}, {}, busy=False)
        assert reason == f'主程序当前状态：{state}，空闲后才能切换。'


@pytest.mark.parametrize(
    ('sup', 'main', 'busy'),
    [
        ({'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '空闲'}, False),
        ({'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '空闲'}, True),
        ({'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '挑毛中'}, False),
        ({'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {}, False),
        ({'pid': 1, 'child_pid': None, 'child_state': '未运行'}, {}, False),
        ({'pid': 1, 'child_pid': None, 'child_state': '启动中'}, {}, False),
        ({}, {'mode': '空闲'}, False),
    ],
)
def test_cone_mode_block_reason_consistent_with_may_change_mode(sup, main, busy):
    allowed = may_change_mode(sup, main, busy) and not busy
    assert (cone_mode_block_reason(sup, main, busy) is None) is allowed


# ---------------------------------------------------------------------------
# 2. toggle_cone_depth_mode 弹窗提示与异常捕获
# ---------------------------------------------------------------------------

def test_toggle_blocked_by_active_session_shows_warning(tmp_path, monkeypatch):
    _write_state(tmp_path, {'pid': 1, 'child_pid': os.getpid(), 'child_state': '运行'}, {'mode': '工具偏移标定中'})
    write_mode(tmp_path, True)
    start_session(tmp_path)

    warnings = []
    monkeypatch.setattr(ui_app.messagebox, 'showwarning', lambda title, msg, **kw: warnings.append((title, msg, kw)))
    ui = _make_toggle_ui(tmp_path)
    ui.toggle_cone_depth_mode()

    assert read_mode(tmp_path) is True
    assert len(warnings) == 1
    assert warnings[0][0] == '无法切换'
    assert warnings[0][1] == SESSION_MSG
    assert warnings[0][2].get('parent') is ui.root


def test_toggle_blocked_by_non_idle_shows_mode_warning(tmp_path, monkeypatch):
    _write_state(tmp_path, {'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '挑毛中'})
    write_mode(tmp_path, False)

    warnings = []
    monkeypatch.setattr(ui_app.messagebox, 'showwarning', lambda title, msg, **kw: warnings.append((title, msg, kw)))
    ui = _make_toggle_ui(tmp_path)
    ui.toggle_cone_depth_mode()

    assert read_mode(tmp_path) is False
    assert len(warnings) == 1
    assert warnings[0][0] == '无法切换'
    assert warnings[0][1] == '主程序当前状态：挑毛中，空闲后才能切换。'


def test_toggle_blocked_by_missing_supervisor_shows_warning(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(ui_app.messagebox, 'showwarning', lambda title, msg, **kw: warnings.append((title, msg, kw)))
    ui = _make_toggle_ui(tmp_path)
    ui.toggle_cone_depth_mode()

    assert read_mode(tmp_path) is False
    assert len(warnings) == 1
    assert warnings[0][0] == '无法切换'
    assert '未运行' in warnings[0][1] or '未就绪' in warnings[0][1]


def test_toggle_catches_value_error_and_unexpected_exception(tmp_path, monkeypatch):
    _write_state(tmp_path, {'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '空闲'})
    mode_file = tmp_path / 'state' / 'cone_depth_mode.json'
    mode_file.write_text('{"enabled": "corrupt"}', encoding='utf-8')

    errors = []
    monkeypatch.setattr(ui_app.messagebox, 'showerror', lambda title, msg, **kw: errors.append((title, msg, kw)))
    ui = _make_toggle_ui(tmp_path)
    ui.toggle_cone_depth_mode()

    assert len(errors) == 1
    assert errors[0][0] == '切换失败'
    assert '无效' in errors[0][1]
    assert ui.refreshed == 1

    # 非 (OSError, ValueError) 异常也应弹 showerror，不被 Tk 吞掉
    import nest_clear.cone_depth_mode as cdm
    monkeypatch.setattr(cdm, 'read_mode', lambda root: (_ for _ in ()).throw(RuntimeError('模拟未知异常')))
    ui.toggle_cone_depth_mode()

    assert len(errors) == 2
    assert errors[1][0] == '切换失败'
    assert '模拟未知异常' in errors[1][1]
    assert ui.refreshed == 2


# ---------------------------------------------------------------------------
# 3. 按钮保持可点击，不可切换时追加"（暂不可切换）"并置灰
# ---------------------------------------------------------------------------

def test_refresh_keeps_cone_button_normal_and_styles_blocked_state(tmp_path, monkeypatch):
    _write_state(tmp_path, {'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '挑毛中'})
    write_mode(tmp_path, True)

    ui = object.__new__(ui_app.App)
    ui.directory = tmp_path
    ui.files = {}
    ui.last_mode = None
    ui.film_banner = DummyWidget()
    ui.pick_z_banner = DummyWidget()
    ui.film_button = DummyWidget()
    ui.repeat_position_button = DummyWidget()
    ui.exposure_gate_button = DummyWidget()
    ui.hair_mode_button = DummyWidget()
    ui.film_reason = DummyWidget()
    ui.cone_depth_banner = DummyWidget()
    ui.offset_cone_banner = DummyWidget()
    ui.cone_depth_button = DummyWidget()
    ui.cone_depth_reason = DummyWidget()
    ui.update_offset_cone_layout = lambda enabled: None

    # 截断 refresh 中标定尖按钮之后的其余页面刷新
    class StopAfterCone(Exception):
        pass

    monkeypatch.setattr(ui_app, 'next_auto_page', lambda *a, **kw: (_ for _ in ()).throw(StopAfterCone()))

    with pytest.raises(StopAfterCone):
        ui.refresh()

    assert ui.cone_depth_button.props['state'] == 'normal'
    assert ui.cone_depth_button.props['text'] == '标定尖下针标定模式：开（暂不可切换）'
    assert ui.cone_depth_button.props['fg'] == '#777777'
    assert ui.cone_depth_reason.visible is True
    assert ui.cone_depth_reason.props['text'] == '主程序当前状态：挑毛中，空闲后才能切换。'

    # 切回空闲后恢复高亮文字，仍保持 state='normal'
    _write_state(tmp_path, {'pid': 1, 'child_pid': 2, 'child_state': '运行'}, {'mode': '空闲'})
    ui.files = {}
    with pytest.raises(StopAfterCone):
        ui.refresh()

    assert ui.cone_depth_button.props['state'] == 'normal'
    assert ui.cone_depth_button.props['text'] == '标定尖下针标定模式：开'
    assert ui.cone_depth_button.props['fg'] == '#b45309'
    assert ui.cone_depth_reason.visible is False
    assert ui.cone_depth_reason.props['text'] == ''
