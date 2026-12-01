"""Tk presentation of the PLC-driven baseline session."""

import tkinter as tk
from tkinter import ttk

from nest_clear.baseline.tip_display import HOLD_FG, HOLD_TEXT


LABELS = {'front': '主对刀相机（正面）', 'side': '辅助对刀相机（侧面）'}
INK = '#182639'
ACCENTS = {'pass': ('#dcfce7', '#166534', '成功'),
           'low': ('#fef3c7', '#854d0e', '合格（清晰度偏低）'),
           'failed': ('#fee4e2', '#b42318', '失败')}
RUNNING = ('#eaf2ff', '#17488e', '自动建立中')


def auto_session_key(main):
    data = main.get('auto_baseline') or {}
    return None if data.get('blocked_manual') else data.get('session')


class AutoBaselinePanel:
    def __init__(self, app, parent):
        self.frame = tk.Frame(parent, bg='#eff3f8', padx=8, pady=7)
        self.app = app
        self.state = {}
        self.frame.columnconfigure((0, 1), weight=1, uniform='auto_views')
        self.frame.rowconfigure(1, weight=1)

        header = tk.Frame(self.frame, bg='white', padx=12, pady=8)
        header.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 7))
        header.columnconfigure(0, weight=1)
        self.heading = app.label(header, font=app.theme.title)
        self.heading.grid(row=0, column=0, sticky='ew')
        self.abort = ttk.Button(header, text='放弃', command=self.request_abort)
        self.abort.grid(row=0, column=1, rowspan=2, padx=(8, 0), sticky='e')
        self.manual = ttk.Button(header, text='返回手动对刀基准', command=self.show_manual)
        self.manual.grid(row=0, column=1, rowspan=2, padx=(8, 0), sticky='e')
        self.progress = app.label(header, fg='#475569')
        self.progress.grid(row=1, column=0, sticky='ew', pady=(4, 0))

        self.clearance = app.label(header, fg='#9a4a09')
        self.clearance.grid(row=2, column=0, sticky='ew', pady=(4, 0))

        self.pictures = {}
        self.plots = {}
        self.metrics = {}
        for col, (name, label) in enumerate(LABELS.items()):
            body = tk.Frame(self.frame, bg='white', padx=9, pady=7, highlightthickness=1, highlightbackground='#d5dde7')
            body.grid(row=1, column=col, sticky='nsew', padx=(0, 4) if col == 0 else (4, 0))
            body.columnconfigure(0, weight=1)
            body.rowconfigure(1, weight=1)
            app.label(body, label, font=app.theme.title).grid(row=0, column=0, sticky='ew', pady=(0, 5))
            viewport = tk.Frame(body, bg='#eef1f5')
            viewport.grid(row=1, column=0, sticky='nsew')
            viewport.grid_propagate(False)
            viewport.columnconfigure(0, weight=1)
            viewport.rowconfigure(0, weight=1)
            self.pictures[name] = app.picture(viewport, f'auto_baseline_{name}')
            self.metrics[name] = app.label(body, fg='#334155')
            self.metrics[name].grid(row=2, column=0, sticky='ew', pady=(5, 3))
            plot = tk.Canvas(body, height=145, highlightthickness=0, bg='#f5f8fc')
            plot.grid(row=3, column=0, sticky='ew')
            plot.bind('<Configure>', lambda _event, camera=name: self.draw_curve(camera))
            self.plots[name] = plot

        self.result = app.label(self.frame, font=app.theme.title, justify='left', padx=12, pady=8)
        self.result.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(7, 0))
        self.hidden_session = None
        self.abort_session = None
        self.visible = False

    def request_abort(self):
        if self.app.baseline_command('auto_baseline_abort', {'session': self.state['session']}) is not None:
            self.abort_session = self.state['session']
            self.abort.config(state='disabled')
            self.progress.config(text='已点击放弃，等待下一次 PLC 请求')

    def show_manual(self):
        self.hidden_session = self.state.get('session')
        self.hide()

    def hide(self):
        if self.visible:
            self.frame.place_forget()
            self.visible = False

    def update_state(self, state, pending):
        self.state = state
        session = state.get('session')
        if not session or state.get('blocked_manual') or (session == self.hidden_session and not state.get('active')):
            self.hide()
            return
        self.frame.place(x=0, y=0, relwidth=1, relheight=1)
        self.frame.tkraise()
        self.visible = True
        active = state.get('active', False)
        self.abort.grid() if active else self.abort.grid_remove()
        self.manual.grid_remove() if active else self.manual.grid()
        self.abort.config(state='disabled' if pending or session == self.abort_session or state.get('abort_requested') else 'normal')
        tool = f'工具 {state["tool"]}' if state.get('tool') else '工具未确认'
        self.heading.config(text=f'自动对刀基准建立   ·   {tool}')
        message = state.get('message') or ''
        progress = f'{state.get("stage", "准备")}    |    步数 {state.get("steps", 0)} / {state.get("max_moves", 250)}'
        if active and (state.get('abort_requested') or session == self.abort_session):
            progress += '    |    已点击放弃，下一次 PLC 请求将回 131'
        if active and message and not state.get('abort_requested'):
            progress += f'    |    {message}'
        self.progress.config(text=progress)
        clearance = state.get('cone_clearance') or {}
        if clearance:
            gaps = [(clearance.get(name) or {}).get('mm') for name in LABELS]
            front, side = (f'{gap:.2f}' if gap is not None else '—' for gap in gaps)
            cons = clearance.get('conservative_gap_mm')
            margin = clearance.get('uncertainty_margin_mm')
            extra = f' · 保守 {cons:.2f} mm（余量 {margin:.2f}）' if cons is not None and margin is not None else ''
            self.clearance.config(text=f'与标准尖间隙  正面 {front} / 侧面 {side} mm{extra}（{clearance["mode"]}）')
            self.clearance.grid()
        else:
            self.clearance.grid_remove()
        color_bg, color_fg, badge = ACCENTS.get(state.get('outcome'), RUNNING)
        if state.get('saved'):
            badge += '  ·  已保存'
        elif state.get('reply_code'):
            badge += f'  ·  PLC {state["reply_code"]}'
        point = state.get('p0')
        p0 = '    '.join(f'{axis} {value:.3f}' for axis, value in zip('XYZ', point)) + ' mm' if point else '—'
        ratios = state.get('ratios') or {}
        front_ratio = ratios.get('front')
        side_ratio = ratios.get('side')
        front_txt = f'{front_ratio:.1%}' if front_ratio is not None else '—'
        side_txt = f'{side_ratio:.1%}' if side_ratio is not None else '—'
        jacobian = '待定' if state.get('jacobian_pending') else '—'
        if state.get('jacobian'):
            jacobian = '已存' if state.get('saved') else '已测'
        summary = (f'{badge}     P0  {p0}     比值  正面 {front_txt} / 侧面 {side_txt}     雅可比  {jacobian}'
                   f'     {state.get("rounds", 0)} 轮 / {state.get("steps", 0)} 步 / {state.get("elapsed_s", 0):.1f} s')
        if message and not active:
            summary += '\n' + message
        self.result.config(text=summary, bg=color_bg, fg=color_fg)
        for name in LABELS:
            view = (state.get('views') or {}).get(name) or {}
            hold = self.app.watch_tip_hold(self.pictures[name], (state.get('tip_holds') or {}).get(name))
            reading = hold['values'] if hold else view
            uv = reading.get('tip_uv' if hold else 'uv')
            edge = reading.get('edge')
            ratio = reading.get('ratio') if hold else (state.get('ratios') or {}).get(name)
            pixel_text = f'({uv[0]:.2f}, {uv[1]:.2f}) px' if uv else '—'
            edge_text = f'{edge:.2f} px' if edge is not None else '—'
            focus_text = f'{ratio:.1%}' if ratio is not None else '—'
            label = HOLD_TEXT if hold else '针尖' if uv else '未识别' if view else '等待针尖'
            self.metrics[name].config(text=f'{label} {pixel_text}     边缘宽度 {edge_text}     清晰度 / 拟合峰值 {focus_text}',
                                      fg=HOLD_FG if hold else '#334155' if uv or not view else '#b42318')
            self.draw_curve(name)

    def draw_curve(self, name):
        plot = self.plots[name]
        plot.delete('all')
        width, height = plot.winfo_width(), plot.winfo_height()
        if width < 90 or height < 50:
            return
        left, right = 62, width - 25
        top, bottom = 30, height - 29
        axis = self.state.get('scan_axis') or 'X/Y'
        plot.create_text(left, 13, text=f'清晰度–位置   ·   {axis} (mm)', anchor='w', fill=INK, font=self.app.theme.body)
        points = (self.state.get('curves') or {}).get(name) or []
        if not points:
            plot.create_text(width / 2, height / 2, text='等待扫描采样', fill='#64748b', font=self.app.theme.body)
            return
        xs, ys = zip(*points)
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        if y_max == y_min:
            padding = max(.001, abs(y_min) * .015)
            y_min, y_max = max(0, y_min - padding), y_max + padding
        x_span, y_span = max(x_max - x_min, .001), y_max - y_min
        def x_pos(x):
            return left + (x - x_min) / x_span * (right - left)
        def y_pos(y):
            return bottom - (y - y_min) / y_span * (bottom - top)
        for fraction in (0, .5, 1):
            y = bottom - fraction * (bottom - top)
            plot.create_line(left, y, right, y, fill='#d4deea')
            plot.create_text(left - 6, y, text=f'{y_min + fraction * y_span:.3g}', anchor='e', fill='#475569')
            if x_max > x_min or fraction == 0:
                plot.create_text(x_pos(x_min + fraction * x_span), bottom + 14, text=f'{x_min + fraction * x_span:.2f}', fill='#475569')
        peak = (self.state.get('curve_peaks') or {}).get(name)
        if peak is not None and x_min <= peak <= x_max:
            x = x_pos(peak)
            plot.create_line(x, top, x, bottom, fill='#b45309', dash=(5, 3), width=2)
            plot.create_text(x, top - 7, text=f'峰位 {peak:.3f}', fill='#854d0e', font=self.app.theme.body)
        coords = [(x_pos(x), y_pos(y)) for x, y in points]
        if len(coords) > 1:
            plot.create_line(*[value for xy in coords for value in xy], fill='#1c63a6', width=2)
        for x, y in coords:
            plot.create_oval(x-2, y-2, x+2, y+2, fill='#1c63a6', outline='')
