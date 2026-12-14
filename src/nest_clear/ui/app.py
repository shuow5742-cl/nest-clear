"""基于共享文件的 Tk 界面；预览命令写入文件，图片解码与缩放在后台线程完成。"""
import json
import math
import logging
import os
import time
from datetime import datetime
import queue
import subprocess
import threading
from datetime import date
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont, ttk, messagebox

from PIL import Image, ImageGrab, ImageTk

from nest_clear.tip_defaults import TRIDENT_MAX_AXIS_RMS_PX
from nest_clear.baseline.tip_display import HOLD_FG, HOLD_TEXT, active_hold, hold_image_path, hold_state_path
from nest_clear.depthcal.exposure import validate_depthcal_exposure
from nest_clear.paths import live_image_file, main_alive_file, main_status_file, supervisor_state_file, ui_command_file, tooltip_preview_file
from .auto_baseline import AutoBaselinePanel, auto_session_key
from .model import (EventTail, camcal_progress, command_timeout_message, decode_status, display_time, duration,
                    read_json, status_indicators, parent_process_row, child_process_row, tooltip_progress, preview_controls, edge_corner_label,
                    pickacc_tray_geometry, pickacc_type, pickacc_z_type, pickacc_z_summary_text, pickacc_z_banner_text, pickacc_plane_text,
                    pickacc_stage, pickacc_note, pickacc_infield,
                    tooltip_vector, tooltip_deviation, tooltip_pixels, tooltip_quality, tooltip_time, tooltip_camera_drift,
                    page_for_mode, depthcal_session_key, next_auto_page, locating_film_window,
                    baseline_focus_status, baseline_preview_display, extract_tooltip_preview,
                    CAMERA_AXES, EDGE_MARGIN_MESSAGE, GEOMETRY_SUMMARY, PEAK_OVERSHOOT_HINT,
                    STAGE_ASCENDING_TEXT, STAGE_OVERSHOT_TEXT, STAGE_READY_TEXT,
                    evaluate_baseline_readiness, evaluate_camera_readiness,
                    depthcal_stage_info, depthcal_feasibility_text, depthcal_fine_plan_text, depthcal_subplot_layout,
                    depthcal_curve_dof, depthcal_latest_dof_text, depthcal_dof_summary_text,
                    depthcal_point_arrival_text, depthcal_arrival_summary_text, depthcal_exposure_display,
                    depthcal_skip_summary_text, depthcal_surface_text, depthcal_board_fit_text,
                    depthcal_point_position, cone_mode_block_reason,
                    WAITING_IMAGE_TEXT, detect_plc_init_change, detect_tray_change, image_is_current)

COLORS = {'green': '#168448', 'yellow': '#916300', 'red': '#b42318',
          'gray': '#85909f', 'blue': '#2563eb'}
BG = '#F3F4F6'
BORDER = '#D0D5DD'
INK = '#1d2939'
MUTED = '#667085'
FONT_WARNING = '界面字体系统不支持抗锯齿，请用系统 Python 运行'
logger = logging.getLogger(__name__)
WHITE = '#ffffff'


def modal_window(top, parent):
    """Keep a dialog above its parent, including when the parent is fullscreen."""
    top.transient(parent)
    try:
        if parent.attributes('-fullscreen') or parent.overrideredirect() or parent.attributes('-topmost'):
            top.attributes('-topmost', True)
    except Exception:
        pass
    try:
        top.update_idletasks()
    except Exception:
        pass

    def _apply_grab(attempts=25):
        try:
            if hasattr(top, 'winfo_exists') and not top.winfo_exists():
                return
            top.grab_set()
        except tk.TclError:
            if attempts > 0 and hasattr(top, 'after'):
                top.after(20, lambda: _apply_grab(attempts - 1))

    _apply_grab()
    try:
        top.lift()
        top.focus_force()
    except Exception:
        pass


def bind_text_tooltip(widget, source):
    """Expose the full status text when its row has limited space."""
    timer = tip = None

    def show():
        nonlocal timer, tip
        timer = None
        text = source.cget('text')
        if not text:
            return
        tip = tk.Toplevel(widget)
        tip.overrideredirect(True)
        tk.Label(tip, text=text, bg=WHITE, fg=INK, font=source.cget('font'),
                 relief='solid', borderwidth=1, padx=6, pady=4, wraplength=480,
                 justify='left').pack()
        tip.update_idletasks()
        x = min(widget.winfo_rootx(), widget.winfo_screenwidth() - tip.winfo_reqwidth())
        y = widget.winfo_rooty() + widget.winfo_height() + 3
        if y + tip.winfo_reqheight() > widget.winfo_screenheight():
            y = widget.winfo_rooty() - tip.winfo_reqheight() - 3
        tip.geometry(f'+{max(0, x)}+{max(0, y)}')

    def enter(_event):
        nonlocal timer
        timer = widget.after(450, show)

    def leave(_event):
        nonlocal timer, tip
        if timer is not None:
            widget.after_cancel(timer)
            timer = None
        if tip is not None:
            tip.destroy()
            tip = None

    widget.bind('<Enter>', enter)
    widget.bind('<Leave>', leave)
    widget.bind('<Destroy>', leave)


def select_font():
    """从 fontconfig 的实际字体族和字重中选择，避免合成粗体。"""
    try:
        output = subprocess.run(['fc-list', '--format=%{family}\t%{style}\n'], capture_output=True,
                                text=True, timeout=3, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return 'TkDefaultFont', False
    rows = [line.split('\t', 1) for line in output.splitlines() if '\t' in line]
    for family in ('Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'AR PL UMing'):
        matches = [(names, style) for names, style in rows if any(
            n.strip() == family or (family == 'AR PL UMing' and n.strip().startswith(family))
            for n in names.split(','))]
        if matches:
            chosen = next((n.strip() for n in matches[0][0].split(',')
                           if n.strip() == family or n.strip().startswith(family)), family)
            return chosen, any('bold' in style.lower() for _, style in matches)
    return 'TkDefaultFont', False


def supports_xft(root):
    try:
        return str(root.tk.call('::tk::pkgconfig', 'get', 'fontsystem')).lower() == 'xft'
    except Exception:
        return False


class Theme:
    """所有显示字体、DPI 和 ttk 外观集中在这里。"""
    def __init__(self, root):
        root.tk.call('tk', 'scaling', root.winfo_fpixels('1i') / 72.0)
        family, has_bold = select_font()
        available = set(tkfont.families(root))
        mono = 'Noto Sans Mono CJK SC' if 'Noto Sans Mono CJK SC' in available else family
        self.body = (family, 12)
        self.title = (family, 13, 'bold' if has_bold else 'normal')
        self.status = (family, 13)
        self.tab = (family, 13)
        self.table = (family, 11)
        self.mono = (mono, 12)
        self.mono_status = (mono, 13)
        self.mono_table = (mono, 11)
        self.large = (mono, 18, 'bold' if has_bold and mono == family else 'normal')
        root.option_add('*Font', self.body)
        root.configure(bg=BG)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=self.body, background=BG, foreground=INK)
        style.configure('TFrame', background=BG)
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', font=self.tab, padding=(14, 6), background='#e4e7ec', foreground=INK)
        style.map('TNotebook.Tab', background=[('selected', WHITE)], foreground=[('selected', '#175cd3')])
        style.configure('Treeview', font=self.mono_table, rowheight=26, background=WHITE,
                        fieldbackground=WHITE, foreground=INK, bordercolor=BORDER, borderwidth=1)
        style.configure('Treeview.Heading', font=self.table, background='#eaecf0', foreground=INK, relief='flat')
        style.map('Treeview', background=[('selected', '#dbeafe')], foreground=[('selected', INK)])
        style.configure('Horizontal.TProgressbar', background=COLORS['blue'], troughcolor='#e4e7ec',
                        bordercolor='#e4e7ec', lightcolor=COLORS['blue'], darkcolor=COLORS['blue'])


class Card(tk.Frame):
    def __init__(self, parent, title, theme):
        super().__init__(parent, bg=WHITE, highlightbackground=BORDER, highlightcolor=BORDER, highlightthickness=1)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.title_label = tk.Label(self, text=title, font=theme.title, bg=WHITE, fg=INK, anchor='w')
        self.title_label.grid(row=0, column=0, sticky='ew', padx=8, pady=(5, 0))
        self.body = tk.Frame(self, bg=WHITE)
        self.body.grid(row=1, column=0, sticky='nsew', padx=8, pady=(2, 6))
        self.body.rowconfigure(0, weight=1)
        self.body.columnconfigure(0, weight=1)


class KeyValueGrid(tk.Frame):
    """按字体自然高度排布多行文本；宽度变化时更新值列换行。"""
    def __init__(self, parent, keys, theme):
        super().__init__(parent, bg=WHITE)
        self.columnconfigure(1, weight=1)
        self.values = {}
        self._wrap_width = None
        for index, key in enumerate(keys):
            label = tk.Label(self, text=key, font=theme.body, bg=WHITE, fg=MUTED, anchor='ne', justify='right')
            label.grid(row=index, column=0, sticky='ne', padx=(0, 8), pady=2)
            value = tk.Label(self, text='—', font=theme.mono, bg=WHITE, fg=INK, anchor='nw', justify='left', wraplength=200)
            value.grid(row=index, column=1, sticky='new', pady=2)
            self.values[key] = value
        self.bind('<Configure>', self._rewrap)

    def _rewrap(self, event):
        key_width = max((child.winfo_reqwidth() for child in self.grid_slaves(column=0)), default=0)
        width = max(40, event.width - key_width - 12)
        if width == getattr(self, '_wrap_width', None):
            return
        self._wrap_width = width
        for value in self.values.values():
            value.configure(wraplength=width)

    def set(self, values):
        for key, widget in self.values.items():
            value = values.get(key)
            widget.configure(text=str(value) if value is not None else '—')


class ScrollGeometry:
    """Coalesce geometry events and update the canvas only when values change."""
    def __init__(self, canvas, window):
        self.canvas, self.window = canvas, window
        self.width = self.applied_width = self.region = None
        self.pending = False

    def viewport_changed(self, event):
        if event.width > 1:
            self.width = event.width
            self.schedule()

    def content_changed(self, _event):
        if self.width is not None:
            self.schedule()

    def schedule(self):
        if not self.pending:
            self.pending = True
            self.canvas.after_idle(self.apply)

    def apply(self):
        self.pending = False
        if self.width is None:
            return
        if self.width != self.applied_width:
            self.applied_width = self.width
            self.canvas.itemconfigure(self.window, width=self.width)
        bounds = self.canvas.bbox('all')
        region = (0, 0, self.width, max(0, bounds[3]) if bounds else 0)
        if region != self.region:
            self.region = region
            self.canvas.configure(scrollregion=region)


class Picture(tk.Label):
    def __init__(self, parent, path, theme, *, min_mtime_ns=0):
        super().__init__(parent, text='暂无图像', anchor='center', bg='#eef1f5', fg=MUTED, font=theme.body)
        self.path = path
        self.min_mtime_ns = min_mtime_ns
        self.plc_init_at = None
        self.empty_text = '暂无图像'
        self.mtime = None
        self.image = None
        self.photo = None
        self.results = queue.Queue()
        self.busy = False
        self.size = None
        self.aspect_changed = None
        self.keep_on_missing = False
        self._zoom_canvas = None
        self.bind('<Button-1>', self.enlarge)

    def clear_for_plc_init(self, plc_init_at):
        self.plc_init_at = plc_init_at
        self.empty_text = WAITING_IMAGE_TEXT
        self.image = self.photo = self.mtime = self.size = self.shown_path = None
        while True:
            try:
                self.results.get_nowait()
            except queue.Empty:
                break
        # 丢弃了在途加载结果就必须复位 busy，否则 poll 永远不再加载（12-05 预览一直“等待新图像”）。
        self.busy = False
        self.configure(image='', text=WAITING_IMAGE_TEXT)
        zoom_canvas = getattr(self, '_zoom_canvas', None)
        zoom_top = getattr(self, '_zoom_top', None)
        if zoom_canvas is not None and zoom_top is not None:
            exists = getattr(zoom_top, 'winfo_exists', lambda: not getattr(zoom_top, 'destroyed', False))
            try:
                if exists():
                    zoom_canvas.delete('all')
                    zoom_canvas.image = None
                    try:
                        cw = max(200, int(zoom_canvas.winfo_width()))
                        ch = max(200, int(zoom_canvas.winfo_height()))
                    except Exception:
                        cw, ch = 800, 600
                    zoom_canvas.create_text(cw / 2, ch / 2, text=WAITING_IMAGE_TEXT, fill='#cbd5e1')
            except Exception:
                pass

    def poll(self):
        wanted = self.path
        if getattr(self, 'tip_hold_enabled', False):
            try:
                hold = active_hold(json.loads(hold_state_path(wanted).read_text(encoding='utf-8')))
            except (OSError, ValueError):
                hold = None
        else:
            hold = None
        if hold:
            held = hold_image_path(wanted)
            if held.is_file():
                wanted = held
        try:
            st = wanted.stat()
            stamp = st.st_mtime_ns
            mtime_s = st.st_mtime
        except OSError:
            stamp = None
            mtime_s = None
        if stamp is not None and self.min_mtime_ns and stamp < self.min_mtime_ns:
            stamp = None
        plc_init_at = getattr(self, 'plc_init_at', None)
        if stamp is not None and not image_is_current(mtime_s, plc_init_at):
            stamp = None
        size = (max(1, self.winfo_width()), max(1, self.winfo_height()))
        if stamp is None:
            if not getattr(self, 'keep_on_missing', False) and (self.image is not None or self.photo is not None or self.mtime is not None):
                self.image = self.photo = self.mtime = self.size = None
                self.configure(image='', text=getattr(self, 'empty_text', '暂无图像'))
        elif (stamp != self.mtime or size != self.size or wanted != getattr(self, 'shown_path', None)) and not self.busy and min(size) > 1:
            self.busy = True
            path = wanted
            def load():
                try:
                    with Image.open(path) as source:
                        original = source.copy()
                    preview = original.copy()
                    preview.thumbnail(size, Image.Resampling.LANCZOS)
                    self.results.put((path, stamp, size, original, preview))
                except Exception:
                    self.results.put((path, None, size, None, None))
            threading.Thread(target=load, daemon=True).start()
        try:
            path, stamp, size, original, preview = self.results.get_nowait()
        except queue.Empty:
            return
        self.busy = False
        if (original is not None and path == wanted
                and (not self.min_mtime_ns or (stamp is not None and stamp >= self.min_mtime_ns))
                and image_is_current(stamp / 1e9 if stamp is not None else None, getattr(self, 'plc_init_at', None))):
            old_size = self.image.size if self.image is not None else None
            self.image, self.mtime, self.size, self.shown_path = original, stamp, size, path
            self.photo = ImageTk.PhotoImage(preview)
            self.configure(image=self.photo, text='')
            if self.aspect_changed and (old_size is None or old_size[0] * original.height != original.width * old_size[1]):
                self.aspect_changed()

    def enlarge(self, _event=None):
        hook = getattr(self, 'on_enlarge', None)
        if hook is not None:
            return hook()
        if self.image is None:
            return None
        existing = getattr(self, '_zoom_top', None)
        if existing is not None:
            exists = getattr(existing, 'winfo_exists', lambda: not getattr(existing, 'destroyed', False))
            try:
                if exists():
                    existing.lift()
                    existing.focus_force()
                    return existing
            except Exception:
                pass
            self._zoom_top = None

        parent = self.winfo_toplevel()
        top = tk.Toplevel(parent)
        self._zoom_top = top
        top.title(str(self.path))
        try:
            sw, sh = parent.winfo_screenwidth(), parent.winfo_screenheight()
            ww = min(max(720, round(sw * 0.82)), max(720, sw - 80))
            wh = min(max(540, round(sh * 0.82)), max(540, sh - 80))
            px, py = max(0, (sw - ww) // 2), max(0, (sh - wh) // 2)
            top.geometry(f'{ww}x{wh}+{px}+{py}')
        except Exception:
            ww, wh = 1000, 700
        top.rowconfigure(1, weight=1)
        top.columnconfigure(0, weight=1)

        pil_img = self.image.copy()
        if getattr(pil_img, 'mode', 'RGB') not in ('1', 'L', 'RGB', 'RGBA'):
            pil_img = pil_img.convert('RGB')
        iw, ih = pil_img.size

        toolbar = tk.Frame(top, bg=WHITE)
        toolbar.grid(row=0, column=0, sticky='ew', padx=6, pady=4)
        toolbar.columnconfigure(4, weight=1)

        canvas = tk.Canvas(top, width=max(400, ww - 20), height=max(300, wh - 60), bg='#1e293b', highlightthickness=0)
        canvas.grid(row=1, column=0, sticky='nsew')
        self._zoom_canvas = canvas

        state = {
            'mode': 'fit',
            'scale': 1.0,
            'center': [iw / 2.0, ih / 2.0],
            'photo': None,
            'drag': None,
        }
        top._zoom_state = state

        info = tk.Label(toolbar, text='', bg=WHITE, fg=INK, anchor='w')
        info.grid(row=0, column=4, sticky='ew', padx=(8, 8))

        def _canvas_size():
            try:
                cw = int(canvas.winfo_width())
                ch = int(canvas.winfo_height())
            except Exception:
                cw, ch = 0, 0
            if cw <= 10 or ch <= 10:
                return max(400, ww - 20), max(300, wh - 60)
            return cw, ch

        def _fit_scale(cw, ch):
            return min((cw - 16) / max(1, iw), (ch - 16) / max(1, ih))

        def _render():
            cw, ch = _canvas_size()
            if state['mode'] == 'fit':
                scale = max(0.05, _fit_scale(cw, ch))
                state['scale'] = scale
                state['center'] = [iw / 2.0, ih / 2.0]
            else:
                scale = max(0.05, min(8.0, float(state['scale'])))
                state['scale'] = scale
            nw, nh = iw * scale, ih * scale
            canvas.delete('all')
            if nw <= cw and nh <= ch:
                tw, th = max(1, round(nw)), max(1, round(nh))
                resized = pil_img.resize((tw, th), Image.Resampling.LANCZOS)
                dx, dy = cw / 2.0, ch / 2.0
                anchor = 'center'
            else:
                half_vw = cw / (2.0 * scale)
                half_vh = ch / (2.0 * scale)
                cx = max(half_vw, min(iw - half_vw, state['center'][0])) if iw > 2 * half_vw else iw / 2.0
                cy = max(half_vh, min(ih - half_vh, state['center'][1])) if ih > 2 * half_vh else ih / 2.0
                state['center'] = [cx, cy]
                vx0 = max(0, int(math.floor(cx - half_vw)))
                vy0 = max(0, int(math.floor(cy - half_vh)))
                vx1 = min(iw, int(math.ceil(cx + half_vw)))
                vy1 = min(ih, int(math.ceil(cy + half_vh)))
                crop_box = pil_img.crop((vx0, vy0, max(vx0 + 1, vx1), max(vy0 + 1, vy1)))
                tw = max(1, round((vx1 - vx0) * scale))
                th = max(1, round((vy1 - vy0) * scale))
                resample = Image.Resampling.BILINEAR if scale > 1.0 else Image.Resampling.LANCZOS
                resized = crop_box.resize((tw, th), resample)
                dx = cw / 2.0 - (cx - vx0) * scale
                dy = ch / 2.0 - (cy - vy0) * scale
                anchor = 'nw'
            try:
                photo = ImageTk.PhotoImage(resized, master=top)
            except TypeError:
                photo = ImageTk.PhotoImage(resized)
            canvas.create_image(dx, dy, image=photo, anchor=anchor)
            canvas.image = photo
            state['photo'] = photo
            mode_txt = '适配' if state['mode'] == 'fit' else '缩放'
            info.config(text=f'{Path(self.path).name} ({iw}×{ih}) · {mode_txt} {scale * 100:.0f}% · 滚轮缩放/左键拖动')

        def _zoom(factor):
            if state['mode'] == 'fit':
                cw, ch = _canvas_size()
                state['scale'] = max(0.05, _fit_scale(cw, ch))
            state['mode'] = 'zoom'
            state['scale'] = max(0.05, min(8.0, state['scale'] * factor))
            _render()

        def _fit():
            state['mode'] = 'fit'
            _render()

        def _one_to_one():
            state['mode'] = 'zoom'
            state['scale'] = 1.0
            state['center'] = [iw / 2.0, ih / 2.0]
            _render()

        def _on_wheel(event):
            if getattr(event, 'num', None) == 4 or getattr(event, 'delta', 0) > 0:
                _zoom(1.25)
            elif getattr(event, 'num', None) == 5 or getattr(event, 'delta', 0) < 0:
                _zoom(0.8)

        def _on_press(event):
            state['drag'] = (event.x, event.y, state['center'][0], state['center'][1])

        def _on_drag(event):
            if state['drag'] is None or state['mode'] == 'fit':
                return
            x0, y0, cx0, cy0 = state['drag']
            scale = max(0.05, state['scale'])
            state['center'][0] = cx0 - (event.x - x0) / scale
            state['center'][1] = cy0 - (event.y - y0) / scale
            _render()

        def _close(_event=None):
            if getattr(self, '_zoom_top', None) is top:
                self._zoom_top = None
            top.destroy()

        tk.Button(toolbar, text='适配窗口', command=_fit, bd=1, padx=8, pady=2).grid(row=0, column=0, padx=(0, 4))
        tk.Button(toolbar, text='1:1 原图', command=_one_to_one, bd=1, padx=8, pady=2).grid(row=0, column=1, padx=(0, 4))
        tk.Button(toolbar, text='+', command=lambda: _zoom(1.25), bd=1, padx=8, pady=2).grid(row=0, column=2, padx=(0, 2))
        tk.Button(toolbar, text='−', command=lambda: _zoom(0.8), bd=1, padx=8, pady=2).grid(row=0, column=3, padx=(0, 4))
        tk.Button(toolbar, text='关闭', command=_close, bd=1, padx=10, pady=2).grid(row=0, column=5)

        canvas.bind('<Configure>', lambda _e: _render())
        canvas.bind('<MouseWheel>', _on_wheel)
        canvas.bind('<Button-4>', _on_wheel)
        canvas.bind('<Button-5>', _on_wheel)
        canvas.bind('<ButtonPress-1>', _on_press)
        canvas.bind('<B1-Motion>', _on_drag)
        canvas.bind('<Double-Button-1>', lambda _e: _one_to_one() if state['mode'] == 'fit' else _fit())
        top.bind('<Escape>', _close)
        top.protocol('WM_DELETE_WINDOW', _close)
        modal_window(top, parent)
        _render()
        return top


def resize_home_picture(container, body, picture, *, max_width=None):
    height = body.winfo_height()
    if height <= 1:
        return
    width, original_height = picture.image.size if picture.image is not None else (4024, 3036)
    target = round(height * width / original_height) + 24
    if max_width is not None:
        target = min(target, max_width)
    if abs(container.winfo_width() - target) >= 2:
        container.configure(width=target)


class App:
    PAGE_NAMES = ('主页', '相机标定', '工具偏移标定', '挑取精度标定', '对刀基准建立', '换针对刀', '下针深度标定')
    PAGE_ALIASES = {'home': '主页', 'main': '主页', 'camera': '相机标定', 'camcal': '相机标定',
                    'offset': '工具偏移标定', 'tool-offset': '工具偏移标定',
                    'pickacc': '挑取精度标定', 'pick-accuracy': '挑取精度标定',
                    'baseline': '对刀基准建立', 'toolcal': '换针对刀', 'tooltip': '换针对刀',
                    'depth': '下针深度标定', 'depthcal': '下针深度标定', 'depth-calib': '下针深度标定'}

    def __init__(self, root, refresh_ms=300, fullscreen=False, page=None, screenshot=None, screenshot_after_ms=None, ignore_before_ns=None):
        self.directory = Path(root); self.interval = refresh_ms
        self.started_at_ns = time.time_ns() if ignore_before_ns is None else ignore_before_ns
        self.root = tk.Tk(); self.root.title('Nest Clear 算法状态')
        self.theme = Theme(self.root)
        self.root.minsize(1366, 768)
        self.root.geometry(f'{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0')
        try:
            self.root.state('zoomed')
        except tk.TclError:
            try:
                self.root.attributes('-zoomed', True)
            except tk.TclError:
                pass
        if fullscreen:
            self.root.attributes('-fullscreen', True)
        self.root.bind('<Escape>', lambda event: self.root.attributes('-fullscreen', False))
        self.root.columnconfigure(0, weight=1); self.root.rowconfigure(2, weight=1)
        if not supports_xft(self.root):
            logger.warning(FONT_WARNING)
            banner = tk.Label(self.root, text=FONT_WARNING, bg='#fef0c7', fg='#7a4b00', font=self.theme.status, anchor='w', padx=8, pady=4)
            banner.grid(row=0, column=0, sticky='ew', padx=6, pady=(4, 0))
        self.film_banner = tk.Label(self.root, text='主流程测试模式（菲林片）已开启：识别菲林片目标，非燕窝挑毛',
                                    bg='#b00020', fg='white', font=self.theme.status, anchor='center', padx=8, pady=5)
        self.cone_depth_banner = tk.Label(self.root, text='标定尖下针标定模式已开启（仅记录显示，不写生产）',
                                          bg='#b45309', fg='white', font=self.theme.status, anchor='center', padx=8, pady=5)
        self.pick_z_banner = tk.Label(self.root, text='', bg='#eef2f6', fg=INK, font=self.theme.title, anchor='center', padx=8, pady=4)
        self._tip_hold_deadlines = []
        self._plc_init_seq = None
        self._plc_init_at = None
        self._tray_id = None
        self._tray_start_at = None
        self.tail = EventTail(root); self.pictures = []; self.all_pictures = []; self.cache = {}; self.events = []; self.files = {}
        initial_status = read_json(main_status_file(self.directory)) if page is not None else {}
        self.last_mode = initial_status.get('mode') if page is not None else None
        self.last_depth_session = depthcal_session_key(initial_status) if page is not None else None
        self.last_auto_baseline_session = auto_session_key(initial_status)
        self.build_status()
        self.tabs = ttk.Notebook(self.root)
        self.tabs.grid(row=2, column=0, sticky='nsew', padx=6, pady=(0, 6))
        self.home = self.new_page('主页'); self.build_home()
        self.cam = self.new_page('相机标定'); self.build_cam()
        self.offset = self.new_page('工具偏移标定'); self.build_offset()
        self.pickacc = self.new_page('挑取精度标定'); self.build_pickacc()
        self.baseline = self.new_page('对刀基准建立'); self.build_baseline()
        self.auto_baseline_panel = AutoBaselinePanel(self, self.baseline)
        self.tip = self.new_page('换针对刀'); self.build_tip()
        self.depth = self.new_page('下针深度标定'); self.build_depth()
        self.select_page(page if page is not None else '主页')
        self.root.after(50, self.refresh)
        self.root.after(50, self.poll_pictures)
        if screenshot is not None and screenshot_after_ms is not None:
            self.root.after(screenshot_after_ms, lambda: self.capture_and_exit(screenshot))

    def new_page(self, title):
        frame = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(frame, text=title)
        return frame

    def select_page(self, page_name):
        if not isinstance(page_name, str):
            raise ValueError('页面名称必须为字符串')
        page_name = self.PAGE_ALIASES.get(page_name, page_name)
        if page_name.endswith('页') and page_name not in self.PAGE_NAMES:
            page_name = page_name[:-1]
        if page_name not in self.PAGE_NAMES:
            raise ValueError(f'未知页面：{page_name}')
        self.tabs.select(self.PAGE_NAMES.index(page_name))

    def capture_and_exit(self, path):
        try:
            self.root.update_idletasks()
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            width, height = self.root.winfo_width(), self.root.winfo_height()
            target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
            shot = ImageGrab.grab(bbox=(x, y, x + width, y + height))
            if hasattr(shot, 'convert'):
                shot = shot.convert('RGB')
            shot.save(target)
        finally:
            self.root.destroy()

    def card(self, parent, title, row, column, **options):
        card = Card(parent, title, self.theme)
        card.grid(row=row, column=column, sticky='nsew', padx=3, pady=3, **options)
        return card.body

    def label(self, parent, text='', **kwargs):
        kwargs.setdefault('bg', WHITE); kwargs.setdefault('fg', INK)
        kwargs.setdefault('font', self.theme.body); kwargs.setdefault('anchor', 'w')
        return tk.Label(parent, text=text, **kwargs)

    def picture(self, parent, name):
        widget = Picture(parent, live_image_file(self.directory, name), self.theme)
        widget.min_mtime_ns = self.started_at_ns
        widget.plc_init_at = self._image_cutoff_at()
        widget.grid(row=0, column=0, sticky='nsew')
        self.pictures.append(widget)
        if not hasattr(self, 'all_pictures'):
            self.all_pictures = []
        self.all_pictures.append(widget)
        return widget

    def _iter_all_pictures(self):
        seen = set()
        for seq in (getattr(self, 'all_pictures', ()), getattr(self, 'pictures', ())):
            for pic in seq:
                if pic is not None and id(pic) not in seen:
                    seen.add(id(pic))
                    yield pic
        cone_curve = getattr(self, 'offset_cone_curve', None)
        if cone_curve is not None and id(cone_curve) not in seen:
            seen.add(id(cone_curve))
            yield cone_curve

    def clear_all_images(self, plc_init_at):
        for pic in self._iter_all_pictures():
            clear_fn = getattr(pic, 'clear_for_plc_init', None)
            if callable(clear_fn):
                clear_fn(plc_init_at)
            else:
                pic.plc_init_at = plc_init_at
                pic.empty_text = WAITING_IMAGE_TEXT
                pic.image = pic.photo = pic.mtime = pic.size = None
                if hasattr(pic, 'configure'):
                    pic.configure(image='', text=WAITING_IMAGE_TEXT)
        depth_zoom = getattr(self, '_depth_zoom', None)
        if depth_zoom is not None:
            depth_zoom['img_sig'] = None
            depth_zoom['pil_image'] = None
            depth_zoom['draw_sig'] = None
            self._refresh_depth_zoom(reschedule=False)

    def _image_cutoff_at(self):
        values = [
            v for v in (getattr(self, '_plc_init_at', None), getattr(self, '_tray_start_at', None))
            if v is not None
        ]
        return max(values) if values else None

    def check_plc_init(self, supervisor):
        triggered, next_seq, next_at = detect_plc_init_change(
            supervisor,
            getattr(self, '_plc_init_seq', None),
            getattr(self, '_plc_init_at', None),
        )
        self._plc_init_seq = next_seq
        self._plc_init_at = next_at
        if triggered:
            self.clear_all_images(self._image_cutoff_at())
        return triggered

    def check_tray_change(self, main):
        triggered, next_id, next_at = detect_tray_change(
            main,
            getattr(self, '_tray_id', None),
            getattr(self, '_tray_start_at', None),
        )
        self._tray_id = next_id
        if next_at is not None:
            self._tray_start_at = next_at
        elif triggered:
            self._tray_start_at = time.time()
        if triggered:
            self.clear_all_images(self._image_cutoff_at())
        return triggered

    def watch_tip_hold(self, picture, metadata):
        hold = active_hold(metadata)
        picture.tip_hold_enabled = True
        if hold:
            self._tip_hold_deadlines.append(hold['until'])
        return hold

    def build_status(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.grid(row=1, column=0, sticky='ew', padx=3, pady=3)
        self.lights = {}
        for i, name in enumerate(('父程序', '主程序', 'PLC 连接', '心跳', '40932 就绪')):
            bar.columnconfigure(i, weight=1, uniform='pills')
            pill = tk.Frame(bar, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
            pill.grid(row=0, column=i, sticky='ew', padx=3)
            pill.columnconfigure(2, weight=1)
            dot = tk.Label(pill, text='●', bg=WHITE, fg=COLORS['gray'], font=self.theme.status)
            dot.grid(row=0, column=0, padx=(8, 3), pady=4)
            label = tk.Label(pill, text=name, bg=WHITE, fg=INK, font=self.theme.status, anchor='w')
            label.grid(row=0, column=1, sticky='w', pady=4)
            value = tk.Label(pill, text='无数据', bg=WHITE, fg=INK, font=self.theme.mono_status, anchor='w')
            value.grid(row=0, column=2, sticky='ew', padx=(6, 0), pady=4)
            for widget in (pill, dot, label, value):
                widget.bind('<Button-1>', lambda event, item=name: self.show_status(item))
            self.lights[name] = (dot, value)

    def table_widget(self, parent, columns, widths, stretch=(), height=1, anchor='w', heading_anchor=None):
        tree = ttk.Treeview(parent, columns=columns, show='headings', height=height)
        tree.grid(row=0, column=0, sticky='nsew')
        for column, width in zip(columns, widths):
            if heading_anchor is not None:
                tree.heading(column, text=column, anchor=heading_anchor)
            else:
                tree.heading(column, text=column)
            tree.column(column, width=width, minwidth=35, stretch=column in stretch, anchor=anchor)
        return tree

    def build_home(self):
        self.home.columnconfigure(0, weight=1)
        self.home.rowconfigure(1, weight=1)
        left = tk.Frame(self.home, bg=BG)
        left.grid(row=0, column=0, sticky='nsew')
        left.columnconfigure(0, weight=3)
        left.columnconfigure(1, weight=2)
        device = self.card(left, '设备状态 40901', 0, 0)
        device_content = tk.Frame(device, bg=WHITE)
        device_content.grid(row=0, column=0, sticky='new')
        for i in range(4): device_content.rowconfigure(i, minsize=30)
        for i in range(3): device_content.columnconfigure(i, weight=1, uniform='bits')
        self.bits = []
        for i in range(12):
            label = self.label(device_content)
            label.grid(row=i // 3, column=i % 3, sticky='w')
            self.bits.append(label)
        process = self.card(left, '进程', 1, 0, columnspan=2)
        cols = ('程序', 'PID', '启动时间', '运行时长', '状态', '最近退出原因')
        self.process_table = self.table_widget(process, cols, (55, 55, 75, 75, 60, 100), stretch=('最近退出原因',), height=2)
        self.process_table.insert('', 'end', iid='parent'); self.process_table.insert('', 'end', iid='child')
        pick = self.card(left, '挑毛进度', 0, 1)
        pick_content = tk.Frame(pick, bg=WHITE)
        pick_content.grid(row=0, column=0, sticky='new')
        for i in range(4): pick_content.rowconfigure(i, minsize=30)
        self.pick_values = {}
        for i, title in enumerate(('盘号', '视野', '粗拍次数', '可去数量', '红框数量', '已下发', '不可去', '失败')):
            r, c = divmod(i, 2)
            pick_content.columnconfigure(c * 2 + 1, weight=1)
            label = self.label(pick_content, title + '  ', fg=MUTED)
            label.grid(row=r, column=c * 2, sticky='w')
            value = self.label(pick_content, '—', font=self.theme.mono)
            value.grid(row=r, column=c * 2 + 1, sticky='w'); self.pick_values[title] = value
        pick.grid_configure(columnspan=2)
        film_controls = tk.Frame(pick.master, bg=WHITE)
        film_controls.grid(row=0, column=1, sticky='e', padx=(0, 8))
        tk.Button(film_controls, text='重复定位记录', padx=5, command=self.show_repeat_position_records).grid(
            row=0, column=0, padx=(0, 4))
        self.repeat_position_button = tk.Button(film_controls, text='重复定位测试：关', padx=5,
                                                command=self.toggle_repeat_position)
        self.repeat_position_button.grid(row=0, column=1, padx=(0, 4))
        self.film_button = tk.Button(film_controls, text='主流程测试模式（菲林片）', padx=5,
                                     command=self.toggle_film_mode)
        self.film_button.grid(row=0, column=2)
        mode_controls = tk.Frame(pick, bg=WHITE)
        mode_controls.grid(row=1, column=0, sticky='e', pady=(2, 0))
        self.exposure_gate_button = tk.Button(mode_controls, text='裸露筛选（层下/难挑不挑）：关',
                                         command=self.toggle_exposure_gate)
        self.exposure_gate_button.grid(row=0, column=1)
        self.hair_mode_button = tk.Button(mode_controls, text='当前：小毛', command=self.toggle_hair_mode)
        self.hair_mode_button.grid(row=0, column=0, padx=(0, 4))
        mode_notes = tk.Frame(pick, bg=WHITE)
        mode_notes.grid(row=2, column=0, sticky='e')
        self.film_reason = self.label(mode_notes, '', fg=MUTED)
        self.film_reason.grid(row=0, column=0, sticky='w')
        self.covered_count_label = self.label(mode_notes, '', fg=MUTED)
        self.covered_count_label.grid(row=0, column=1, sticky='w', padx=(8, 0))
        reply = self.card(left, '最近应答', 2, 0, columnspan=2)
        self.reply_table = self.table_widget(reply, ('时间', 'Task_ID', '功能码', '原因'),
                                             (150, 65, 85, 120), stretch=('原因',), height=5)
        self.reply_table.bind('<Double-1>', self.reply_detail)
        self.reply_table.bind('<Motion>', self.reply_hover)
        self.reply_table.bind('<Leave>', self.reply_hover_close)
        image_container = tk.Frame(self.home, bg=BG, width=400)
        image_container.grid(row=0, column=1, sticky='nsew')
        image_container.grid_propagate(False)
        image_container.rowconfigure(0, weight=1); image_container.columnconfigure(0, weight=1)
        image = self.card(image_container, '最新标注图 · 点击放大', 0, 0)
        picture = self.home_picture = self.picture(image, 'latest')
        def resize_image(_event=None):
            if self.home.winfo_width() > 1:
                available = max(1, self.home.winfo_width() - left.winfo_reqwidth())
                resize_home_picture(image_container, image, picture, max_width=available)
        image.bind('<Configure>', resize_image)
        picture.aspect_changed = resize_image
        logs = self.card(self.home, '异常日志 · 双击查看详情', 1, 0, columnspan=2)
        logs.grid_configure(columnspan=3)
        self.calibration_chain_labels = {}
        for tool in (1, 2):
            key = f'tool{tool}'
            label = self.label(logs.master, f'工具{tool}：等待标定状态', fg=MUTED, height=1, cursor='hand2')
            label.grid(row=0, column=tool, sticky='e', padx=(8, 12))
            label.bind('<Button-1>', lambda _event, key=key: self.show_calibration_chain_detail(key))
            self.calibration_chain_labels[key] = label
        cols = ('时间', '类别', 'Task_ID', '功能码', '现象', '位置', '排查建议')
        self.table = self.table_widget(logs, cols, (90, 70, 70, 70, 250, 200, 250), stretch=('现象', '排查建议'), height=4)
        layout_state = {}
        def resize_home(_event):
            if self.home.winfo_height() <= 1 or logs.master.winfo_reqheight() <= 1:
                return
            small = self.root.winfo_height() <= 800
            if layout_state.get('small') != small:
                for body in (device, pick, process, reply, logs):
                    body.master.grid_configure(pady=1 if small else 3)
                    body.master.title_label.grid_configure(pady=(0, 0) if small else (5, 0))
                    body.grid_configure(pady=(0, 0) if small else (2, 6))
                layout_state['small'] = small
            log_height = logs.master.winfo_reqheight() + 6
            current_row = layout_state.get('row_height', 30)
            natural_row = max(widget.winfo_reqheight() for widget in self.bits)
            full_height = left.winfo_reqheight() + 4 * (
                max(30, natural_row) - max(current_row, natural_row))
            shortage = max(0, full_height + log_height - self.home.winfo_height())
            row_height = 22 if small else max(22, 30 - (shortage + 3) // 4)
            if current_row != row_height:
                for index in range(4): device_content.rowconfigure(index, minsize=row_height)
                for index in range(4): pick_content.rowconfigure(index, minsize=row_height)
                layout_state['row_height'] = row_height
            compact = self.home.winfo_height() < left.winfo_reqheight() + log_height
            if layout_state.get('log_height') != log_height:
                self.home.rowconfigure(1, minsize=log_height)
                layout_state['log_height'] = log_height
            if layout_state.get('compact') != compact:
                self.home.rowconfigure(0, weight=int(compact))
                left.rowconfigure(0, weight=int(compact))
                layout_state['compact'] = compact
            resize_image()
        self.home.bind('<Configure>', resize_home)
        left.bind('<Configure>', resize_home)
        logs.master.bind('<Configure>', resize_home)
        for color in ('red', 'yellow', 'green'):
            for stripe, bg in (('even', WHITE), ('odd', '#f8fafc')):
                self.table.tag_configure(f'{color}_{stripe}', foreground=COLORS[color], background=bg)
        self.table.bind('<Double-1>', self.detail)
        scrollbar = ttk.Scrollbar(logs, orient='vertical', command=self.table.yview)
        scrollbar.grid(row=0, column=1, sticky='ns'); self.table.configure(yscrollcommand=scrollbar.set)

    def build_cam(self):
        self.cam.columnconfigure(0, weight=65, uniform='camcols'); self.cam.columnconfigure(1, weight=35, uniform='camcols')
        self.cam.rowconfigure(0, weight=1)
        self.cam_picture = self.picture(self.card(self.cam, '主相机实时标注 · 点击放大', 0, 0), 'camcal_latest')
        self.cam_picture.keep_on_missing = True
        container = tk.Frame(self.cam, bg=BG); container.grid(row=0, column=1, sticky='nsew')
        container.rowconfigure(0, weight=1); container.columnconfigure(0, weight=1)
        viewport = self.cam_viewport = tk.Canvas(container, bg=BG, highlightthickness=0)
        viewport.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(container, orient='vertical', command=viewport.yview)
        scroll.grid(row=0, column=1, sticky='ns'); viewport.configure(yscrollcommand=scroll.set)
        right = self.cam_right = tk.Frame(viewport, bg=BG)
        window = viewport.create_window((0, 0), window=right, anchor='nw', width=400)
        geometry = self.cam_scroll_geometry = ScrollGeometry(viewport, window)
        right.bind('<Configure>', geometry.content_changed)
        viewport.bind('<Configure>', geometry.viewport_changed)
        viewport.bind('<MouseWheel>', lambda event: viewport.yview_scroll(-int(event.delta / 120), 'units'))
        right.columnconfigure(0, weight=1)
        for row, weight in enumerate((3, 3, 3, 5, 2)): right.rowconfigure(row, weight=weight)
        progress = self.card(right, '标定进度', 0, 0)
        progress.rowconfigure(0, weight=1); progress.rowconfigure(1, weight=1)
        self.progress_text = self.label(progress, '无数据', font=self.theme.large)
        self.progress_text.grid(row=0, column=0, sticky='w')
        self.progress = ttk.Progressbar(progress, maximum=1)
        self.progress.grid(row=1, column=0, sticky='ew', pady=4)
        self.preview_button = ttk.Button(progress, text='打开相机预览', command=self.toggle_preview)
        self.preview_button.grid(row=2, column=0, sticky='w')
        self.focus_button = ttk.Button(progress, text='对焦/光圈辅助', command=lambda: self.toggle_preview('focus'))
        self.focus_button.grid(row=2, column=0, sticky='e')
        self.focus_panel = tk.Frame(right, bg=WHITE)
        self.focus_panel.grid(row=1, column=0, sticky='nsew', padx=3)
        self.focus_panel.columnconfigure(0, weight=1)
        self.focus_panel.rowconfigure(7, weight=1)
        headline = tk.Frame(self.focus_panel, bg=WHITE); headline.grid(row=0, column=0, sticky='ew')
        headline.columnconfigure(1, weight=1)
        self.focus_percent = self.label(headline, '—%', font=(self.theme.mono[0], -32))
        self.focus_percent.grid(row=0, column=0, sticky='w', padx=(3, 12))
        self.focus_summary = self.label(headline, '等待对焦数据', font=self.theme.table)
        self.focus_summary.config(justify='left')
        self.focus_summary.grid(row=0, column=1, sticky='ew')
        self.focus_bar = tk.Canvas(self.focus_panel, height=16, bg='#e4e7ec', highlightthickness=0)
        self.focus_bar.grid(row=1, column=0, sticky='ew')
        details_frame = tk.Frame(self.focus_panel, bg=WHITE); details_frame.grid(row=2, column=0, sticky='ew')
        self.focus_details = self.label(details_frame, '', font=self.theme.table)
        self.focus_details.config(justify='left', anchor='nw')
        self.focus_details.grid(row=0, column=0, sticky='ew')
        manual = tk.Frame(details_frame, bg=WHITE); manual.grid(row=1, column=0, sticky='ew')
        self.label(manual, '曝光 us').grid(row=0, column=0)
        self.temporary_entry = ttk.Entry(manual, width=8); self.temporary_entry.grid(row=0, column=1)
        self.temporary_set = ttk.Button(manual, text='设置曝光', command=lambda: self.change_temporary_exposure(False)); self.temporary_set.grid(row=0, column=2)
        self.temporary_restore = ttk.Button(manual, text='恢复配置曝光', command=lambda: self.change_temporary_exposure(True)); self.temporary_restore.grid(row=0, column=3)
        self.temporary_message = self.label(manual, '', font=self.theme.table); self.temporary_message.grid(row=1, column=0, columnspan=4, sticky='w')
        self.temporary_pending = False; self.sweep_pending = False
        self.focus_alert = self.label(self.focus_panel, '', font=self.theme.table)
        self.focus_alert.config(justify='left', anchor='nw', fg='#b54708', wraplength=430)
        self.focus_alert.grid(row=3, column=0, sticky='ew')
        tables = tk.Frame(self.focus_panel, bg=WHITE); tables.grid(row=4, column=0, sticky='ew')
        tables.columnconfigure(0, weight=3, uniform='focus_tables'); tables.columnconfigure(1, weight=1, uniform='focus_tables')
        score_frame = tk.Frame(tables, bg=WHITE); score_frame.grid(row=0, column=0, sticky='ew')
        mean_frame = tk.Frame(tables, bg=WHITE); mean_frame.grid(row=0, column=1, sticky='ew')
        self.label(score_frame, '各格 当前/峰值  %', font=self.theme.table).grid(row=0, column=0, columnspan=3, sticky='w')
        self.label(mean_frame, '灰度均值', font=self.theme.table).grid(row=0, column=0, columnspan=3, sticky='w')
        self.focus_score_cells, self.focus_mean_cells = [], []
        for col in range(3):
            score_frame.columnconfigure(col, weight=1, uniform='scores')
            mean_frame.columnconfigure(col, weight=1, uniform='means')
        for i in range(9):
            score = self.label(score_frame, '—', font=(self.theme.mono[0], -12), anchor='center', bg='#f3f5f8')
            mean = self.label(mean_frame, '—', font=(self.theme.mono[0], -12), anchor='center', bg='#f3f5f8')
            score.grid(row=1+i//3, column=i%3, sticky='ew', padx=1, pady=1)
            mean.grid(row=1+i//3, column=i%3, sticky='ew', padx=1, pady=1)
            self.focus_score_cells.append(score); self.focus_mean_cells.append(mean)
        self.focus_curve = tk.Canvas(self.focus_panel, height=120, bg='#f1f5f9', highlightthickness=0)
        self.focus_curve.grid(row=5, column=0, sticky='ew', pady=(3, 0))
        self.focus_record_title = self.label(self.focus_panel, '本次记录', font=self.theme.table)
        self.focus_record_title.grid(row=6, column=0, sticky='w')
        self.focus_table = ttk.Treeview(self.focus_panel, columns=('time','note','center','median','mean','sat'), show='headings', height=1)
        for col, title, width in [('time','时间',65),('note','备注',90),('center','中心',65),('median','中位数',65),('mean','均值',50),('sat','饱和%',55)]:
            self.focus_table.heading(col, text=title); self.focus_table.column(col, width=width, minwidth=30, stretch=True)
        self.focus_table.grid(row=7, column=0, sticky='nsew')
        self.exposure_panel = tk.Frame(self.focus_panel, bg=WHITE)
        self.exposure_panel.columnconfigure(0, weight=1); self.exposure_panel.rowconfigure(1, weight=1)
        self.exposure_message = self.label(self.exposure_panel, '曝光自测', font=self.theme.table)
        self.exposure_message.grid(row=0, column=0, sticky='ew')
        self.exposure_table = ttk.Treeview(self.exposure_panel, columns=('us','sat','p99','corners','sharp'), show='headings', height=4)
        for col, title, width in [('us','曝光 us',80),('sat','饱和%',65),('p99','P99',50),('corners','角点',50),('sharp','清晰度',65)]:
            self.exposure_table.heading(col, text=title); self.exposure_table.column(col, width=width, minwidth=30, stretch=True)
        self.exposure_table.tag_configure('recommended', background='#d1fadf', foreground='#067647')
        self.exposure_table.grid(row=1, column=0, sticky='nsew')
        exposure_actions = tk.Frame(self.exposure_panel, bg=WHITE); exposure_actions.grid(row=2, column=0, sticky='ew')
        self.exposure_apply = ttk.Button(exposure_actions, text='应用推荐曝光', command=self.apply_exposure)
        self.exposure_apply.grid(row=0, column=0, sticky='w')
        ttk.Button(exposure_actions, text='返回曲线', command=self.close_exposure_results).grid(row=0, column=1, sticky='e')
        exposure_actions.columnconfigure(1, weight=1)
        self.exposure_panel.grid(row=5, column=0, rowspan=3, sticky='nsew'); self.exposure_panel.grid_remove()
        self.exposure_visible = False; self.exposure_cache = None
        exposure_controls = tk.Frame(self.focus_panel, bg=WHITE); exposure_controls.grid(row=8, column=0, sticky='ew')
        self.exposure_mode = ttk.Combobox(exposure_controls, values=('标定用（角点最多）', '亮度目标'), state='readonly', width=18)
        self.exposure_mode.set('标定用（角点最多）'); self.exposure_mode.grid(row=0, column=0, sticky='ew')
        exposure_controls.columnconfigure(0, weight=1)
        self.exposure_button = ttk.Button(exposure_controls, text='曝光自测', command=self.toggle_exposure_sweep)
        self.exposure_button.grid(row=0, column=1, sticky='e')
        self.wb_button = ttk.Button(exposure_controls, text='白平衡', command=self.start_white_balance)
        self.wb_button.grid(row=0, column=2, sticky='e')
        self.wb_message = self.label(headline, '', font=self.theme.table)
        self.wb_message.config(justify='left', anchor='w', wraplength=350)
        self.wb_message.grid(row=1, column=0, columnspan=2, sticky='ew')
        self.wb_pending = False
        actions = tk.Frame(self.focus_panel, bg=WHITE); actions.grid(row=9, column=0, sticky='ew')
        ttk.Button(actions, text='重置峰值', command=self.reset_focus).grid(row=0, column=0)
        self.label(actions, '备注').grid(row=0, column=1, padx=(5, 2))
        self.focus_note = ttk.Entry(actions, width=8); self.focus_note.grid(row=0, column=2, sticky='ew'); actions.columnconfigure(2, weight=1)
        ttk.Button(actions, text='记录当前', command=self.record_focus).grid(row=0, column=3)
        self.focus_panel.grid_remove()
        self.focus_history = []
        self.focus_last_sample = None
        self.focus_was_on = False
        self.preview_status = self.label(progress, '已关闭')
        self.preview_status.grid(row=3, column=0, sticky='w')
        plan = self.card(right, '计划点 · XY 平面', 1, 0)
        self.plan = tk.Canvas(plan, bg=WHITE, highlightthickness=0, height=150)
        self.plan.grid(row=0, column=0, sticky='nsew')
        step = self.card(right, '当前步', 2, 0)
        self.cam_step = KeyValueGrid(step, ('步骤', '检出角点', '饱和比例', '亮斑'), self.theme)
        self.cam_step.grid(row=0, column=0, sticky='new')
        preview = self.card(right, '预览读数', 3, 0)
        self.preview_values = KeyValueGrid(preview, ('模组 XYZ', '清晰度', '检出角点', '板中心偏移 mm', '提示'), self.theme)
        self.preview_values.grid(row=0, column=0, sticky='new')
        result = self.card(right, '结果', 4, 0)
        self.cam_plan_card, self.cam_result_card = plan.master, result.master
        self.cam_other_cards = [plan.master, step.master, preview.master, result.master]
        self.cam_result = tk.Text(result, height=5, width=20, wrap='word', state='disabled', bg='#ecfdf3', fg=COLORS['green'],
                                  font=self.theme.body, padx=6, pady=4)
        self.cam_result.grid(row=0, column=0, sticky='nsew')
        result_scroll = ttk.Scrollbar(result, orient='vertical', command=self.cam_result.yview)
        result_scroll.grid(row=0, column=1, sticky='ns'); self.cam_result.configure(yscrollcommand=result_scroll.set)

    def build_offset(self):
        self.offset_dialog = None
        self.offset_pending = 0
        self.offset.columnconfigure(0, weight=58, uniform='offset_columns')
        self.offset.columnconfigure(1, weight=42, uniform='offset_columns')
        self.offset.rowconfigure(1, weight=1)

        header = self.card(self.offset, '工具偏移标定', 0, 0, columnspan=2)
        header.columnconfigure(0, weight=1)
        heading = tk.Frame(header, bg=WHITE)
        heading.grid(row=0, column=0, sticky='ew')
        heading.columnconfigure(3, weight=1)
        self.offset_heading = tk.Label(heading, text='当前：等待 PLC 指定', bg='#667085', fg=WHITE, font=(self.theme.title[0], 24, 'bold'), anchor='center', padx=16, pady=2)
        self.offset_heading.grid(row=0, column=0, sticky='w', padx=(0, 12))
        self.offset_plc_id = tk.Label(heading, text='40905=—', bg='#eef2f6', fg=INK, font=self.theme.body, padx=10, pady=4)
        self.offset_plc_id.grid(row=0, column=1, sticky='w', padx=(0, 12))
        self.offset_stage = tk.Label(heading, text='阶段：空闲', bg='#eef2f6', fg=INK, font=self.theme.title, padx=12, pady=3)
        self.offset_stage.grid(row=0, column=2, sticky='w')
        self.cone_depth_button = tk.Button(heading, text='标定尖下针标定模式：关', command=self.toggle_cone_depth_mode)
        self.cone_depth_button.grid(row=0, column=4, sticky='e', padx=(4, 8))
        self.offset_abort = ttk.Button(heading, text='放弃本次标定', command=lambda: self.offset_command('tooloffset_abort'))
        self.offset_abort.grid(row=0, column=5, sticky='e', padx=4)

        self.offset_cone_banner = tk.Label(
            header,
            text='标定尖下针标定模式已开启：90 扫锥尖清晰度 + 100/110 工具尖逼近外推接触 Z（仅显示记录，不写生产）',
            bg='#b45309', fg='white', font=self.theme.status, anchor='center', padx=8, pady=4,
        )
        self.offset_cone_banner.grid(row=5, column=0, sticky='ew', pady=(4, 2))
        self.offset_cone_banner.grid_remove()
        self.cone_depth_reason = tk.Label(header, text='', bg=WHITE, fg=MUTED, font=(self.theme.body[0], 9), anchor='e')
        self.cone_depth_reason.grid(row=6, column=0, sticky='ew')
        self.cone_depth_reason.grid_remove()

        self.offset_message = tk.Label(header, text='等待 PLC 90 (40905=1)', bg=WHITE, fg=INK, font=(self.theme.title[0], 17), anchor='w', justify='left', wraplength=1260)
        self.offset_message.grid(row=1, column=0, sticky='ew', pady=(4, 2))
        self.offset_failure_detail = tk.Label(header, text='', bg='#fff1f0', fg=COLORS['red'], font=self.theme.body, anchor='w', justify='left', wraplength=1260)
        self.offset_failure_detail.grid(row=2, column=0, sticky='ew')
        self.offset_failure_detail.grid_remove()
        self.offset_warning = tk.Label(header, text='', bg=WHITE, fg=COLORS['red'], font=self.theme.body, anchor='w', wraplength=1260)
        self.offset_warning.grid(row=3, column=0, sticky='ew')
        self.offset_warning.grid_remove()
        self.offset_caution = tk.Label(header, text='', bg=WHITE, fg=COLORS['yellow'], font=self.theme.body, anchor='w', wraplength=1260)
        self.offset_caution.grid(row=4, column=0, sticky='ew')
        self.offset_caution.grid_remove()

        left = tk.Frame(self.offset, bg=BG)
        left.grid(row=1, column=0, sticky='nsew')
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1, minsize=140)
        left.rowconfigure(1, weight=2, minsize=250)

        self.offset_image_rows = left
        self.offset_tri_title = '主相机三角定位视角叠加图 · 点击放大'
        tri_card = self.card(left, self.offset_tri_title, 0, 0)
        self.offset_tri_title_label = tri_card.master.title_label
        self.offset_cone_layout = False
        for col in range(6):
            tri_card.columnconfigure(col, weight=1, uniform='tri_thumbs')
        tri_card.rowconfigure(0, weight=1)
        tri_card.grid_propagate(False)
        self.offset_tri_pics = []
        self.offset_tri_labels = []
        self.offset_tri_slots = []
        for idx in range(6):
            slot = tk.Frame(tri_card, bg=WHITE)
            slot.grid(row=0, column=idx, sticky='nsew', padx=3)
            slot.columnconfigure(0, weight=1)
            slot.rowconfigure(0, weight=1)
            pic = self.picture(slot, f'tooloffset_tri_{idx + 1}')
            caption = tk.Label(slot, text=f'视角 {idx + 1}：—', bg=WHITE, fg=MUTED, font=(self.theme.body[0], 9), anchor='center')
            caption.grid(row=1, column=0, sticky='ew')
            self.offset_tri_slots.append(slot)
            self.offset_tri_pics.append(pic)
            self.offset_tri_labels.append(caption)

        self.offset_cone_curve = self.picture(tri_card, 'tooloffset_cone_curve')
        self.offset_cone_curve.grid_configure(column=1, columnspan=5, padx=3)
        self.offset_cone_curve.grid_remove()
        self.pictures.remove(self.offset_cone_curve)

        side_card = self.card(left, '对刀相机实时叠加（工具尖 + 标定尖 + 过工具尖 Z 方向线）', 1, 0)
        side_card.columnconfigure(0, weight=1, uniform='offset_side')
        side_card.columnconfigure(1, weight=1, uniform='offset_side')
        side_card.rowconfigure(0, weight=1)
        side_card.grid_propagate(False)
        front_box = tk.Frame(side_card, bg=WHITE)
        front_box.grid(row=0, column=0, sticky='nsew', padx=(0, 4))
        front_box.columnconfigure(0, weight=1)
        front_box.rowconfigure(0, weight=1)
        side_box = tk.Frame(side_card, bg=WHITE)
        side_box.grid(row=0, column=1, sticky='nsew', padx=(4, 0))
        side_box.columnconfigure(0, weight=1)
        side_box.rowconfigure(0, weight=1)
        self.offset_front_pic = self.picture(front_box, 'tooloffset_front_latest')
        self.offset_side_pic = self.picture(side_box, 'tooloffset_side_latest')
        for picture in (self.offset_front_pic, self.offset_side_pic):
            picture.tip_hold_enabled = True
        tk.Label(front_box, text='正面相机 (X / Z)', bg=WHITE, fg=MUTED, font=(self.theme.body[0], 10)).grid(row=1, column=0, sticky='ew')
        tk.Label(side_box, text='侧面相机 (Y / Z)', bg=WHITE, fg=MUTED, font=(self.theme.body[0], 10)).grid(row=1, column=0, sticky='ew')

        right = tk.Frame(self.offset, bg=BG)
        right.grid(row=1, column=1, sticky='nsew')
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=4)
        right.rowconfigure(1, weight=5)
        right.rowconfigure(2, weight=5)

        tri_info = self.card(right, '三角定位三维结果', 0, 0)
        self.offset_tri_grid = KeyValueGrid(
            tri_info,
            ('标定尖 XYZ', '目标机台 XY', '视角 / 夹角', 'XY 稳定性', '射线最大残差'),
            self.theme,
        )
        self.offset_tri_grid.grid(row=0, column=0, sticky='nsew')

        align_info = self.card(right, '对刀姿态、对准与防撞', 1, 0)
        self.offset_align_grid = KeyValueGrid(
            align_info,
            ('姿态测量', '对准 ΔX / ΔY', '安全间隙', 'P0 / P_final', '130 核对'),
            self.theme,
        )
        self.offset_align_grid.grid(row=0, column=0, sticky='nsew')

        cmp_info = self.card(right, '新旧偏移对比与档案', 2, 0)
        self.offset_compare_grid = KeyValueGrid(
            cmp_info,
            ('修正后 / 旧偏移', '差值 (新 - 旧)', '工具1 档案', '工具2 档案', '基准状态'),
            self.theme,
        )
        self.offset_compare_grid.grid(row=0, column=0, sticky='nsew')
        self.offset_cone_summary = tk.Label(
            cmp_info, text='', bg='#fffbeb', fg='#78350f',
            font=(self.theme.mono[0], 10), anchor='nw', justify='left', padx=6, pady=4, wraplength=460,
        )
        self.offset_cone_summary.grid(row=1, column=0, sticky='ew', pady=(4, 0))
        self.offset_cone_summary.grid_remove()
        for grid in (self.offset_tri_grid, self.offset_align_grid, self.offset_compare_grid):
            for widget in getattr(grid, 'winfo_children', lambda: ())():
                widget.configure(font=(self.theme.body[0], 10), pady=1)
                widget.grid_configure(pady=0)

    def build_baseline(self):
        self.baseline_pending = 0
        self.baseline_dialog = None
        self.baseline_scan_dialogs = {}
        small = (self.theme.body[0], 10)
        style = ttk.Style(self.root)
        style.configure('Baseline.TButton', font=small, padding=(5, 2))
        style.configure('Selected.Baseline.TButton', foreground=WHITE, background='#2563eb')
        style.map('Selected.Baseline.TButton', background=[('disabled', '#a9c9f8')], foreground=[('disabled', '#405575')])
        style.configure('Measure.Baseline.TButton', font=(small[0], 11, 'bold'), foreground=WHITE, background='#168448')
        style.map('Action.Baseline.TButton', foreground=[('disabled', '#9ca3af'), ('!disabled', INK)],
                  background=[('disabled', '#e5e7eb')])

        def label(parent, text='', **options):
            options.setdefault('font', small)
            options.setdefault('height', 1)
            return self.label(parent, text, **options)

        def button(parent, text, command, style='Baseline.TButton'):
            return ttk.Button(parent, text=text, command=command, style=style, width=0)

        for column in (0, 1):
            self.baseline.columnconfigure(column, weight=1, uniform='baseline')
        self.baseline.rowconfigure(1, weight=1)
        head = tk.Frame(self.baseline, bg=WHITE, highlightbackground=BORDER, highlightthickness=1, padx=5, pady=2)
        head.grid(row=0, column=0, columnspan=2, sticky='ew', padx=3, pady=3)
        head.columnconfigure(0, weight=1)
        bar = tk.Frame(head, bg=WHITE)
        bar.grid(row=0, column=0, sticky='ew')
        bar.columnconfigure(1, weight=2)
        bar.columnconfigure(3, weight=1)
        self.baseline_heading = label(bar, '当前：未选择', bg=MUTED, fg=WHITE, font=(small[0], 12, 'bold'), padx=7)
        self.baseline_heading.grid(row=0, column=0, sticky='w')
        self.baseline_message = label(bar, '请开始对刀基准建立', width=1)
        self.baseline_message.grid(row=0, column=1, sticky='ew', padx=6)
        self.baseline_live = label(bar, '中心偏差（参考）：等待针尖', fg=MUTED)
        self.baseline_live.grid(row=0, column=2, sticky='w')
        self.baseline_notice = label(bar, fg=COLORS['yellow'], width=1)
        self.baseline_notice.grid(row=0, column=3, sticky='ew', padx=6)
        for status in (self.baseline_message, self.baseline_notice):
            bind_text_tooltip(status, status)

        controls = tk.Frame(head, bg=WHITE)
        controls.grid(row=1, column=0, sticky='ew', pady=(2, 0))

        def action(column, text, command, *, params=None, style='Baseline.TButton', row=0):
            widget = button(controls, text, lambda: self.baseline_command(command, params), style)
            widget.grid(row=row, column=column, padx=(0, 3))
            return widget

        self.baseline_start = action(0, '开始对刀基准建立', 'baseline_start')
        self.baseline_tools = [action(i, f'工具{i}', 'baseline_select', params={'tool': i}) for i in (1, 2)]
        self.baseline_measure = action(3, '对刀基准', 'baseline_measure', style='Measure.Baseline.TButton')
        self.baseline_manual = action(4, '识别不准，手动确认', 'baseline_manual')
        self.baseline_aux = action(5, '辅助相机手动重设', 'baseline_aux')
        self.baseline_save = action(6, '保存基准', 'baseline_save')
        self.baseline_end = action(7, '结束/放弃', 'baseline_end')
        label(controls, '│', fg=MUTED).grid(row=0, column=8, padx=(0, 3))
        self.runout_start = action(9, '开始离心测试', 'tooltip_runout_start')
        self.runout_press = action(10, '记录并计算', 'tooltip_runout_press')
        self.runout_end = action(11, '结束', 'tooltip_runout_end')
        self.runout_detail = label(controls, '请打开两路预览并精定位', fg=MUTED, width=1, height=1, anchor='nw', justify='left')
        self.runout_detail.grid(row=0, column=13, sticky='ew')
        controls.columnconfigure(13, weight=1)
        self.runout_max = label(controls, '最大离心量 — µm')
        self.runout_max.grid(row=0, column=12, padx=(4, 7))
        bind_text_tooltip(self.runout_detail, self.runout_detail)

        subbar = tk.Frame(head, bg=WHITE)
        subbar.grid(row=2, column=0, sticky='ew', pady=(2, 0))
        subbar.columnconfigure(0, weight=2)
        subbar.columnconfigure(2, weight=1)
        self.baseline_overall_bar = tk.Frame(subbar, bg='#f1f5f9', highlightbackground='#cbd5e1', highlightthickness=1, padx=6, pady=1)
        self.baseline_overall_bar.grid(row=0, column=0, sticky='ew', padx=(0, 6))
        self.baseline_overall_bar.columnconfigure(0, weight=1)
        self.baseline_overall = label(self.baseline_overall_bar, '等待打开两路预览或开始对刀基准建立', bg='#f1f5f9', fg='#475569', font=(small[0], 10, 'bold'), width=1, anchor='w')
        self.baseline_overall.grid(row=0, column=0, sticky='ew')
        self.baseline_peak_reset = button(subbar, '清晰度峰值清零', lambda: self.baseline_command('tooltip_peak_reset', {'camera': 'all'}), 'Action.Baseline.TButton')
        self.baseline_peak_reset.grid(row=0, column=1, padx=(0, 6))
        self.baseline_measure_reason = label(subbar, '', fg=MUTED, width=1, anchor='w', justify='left')
        self.baseline_measure_reason.grid(row=0, column=2, sticky='ew')
        bind_text_tooltip(self.baseline_measure, self.baseline_measure_reason)
        bind_text_tooltip(self.baseline_measure_reason, self.baseline_measure_reason)
        bind_text_tooltip(self.baseline_overall, self.baseline_overall)

        self.baseline_views = {}
        self.baseline_exposure_pending = {}
        camera_cards = []
        for column, (name, title) in enumerate((('front', '主对刀相机（正面）'), ('side', '辅助对刀相机（侧面）'))):
            body = tk.Frame(self.baseline, bg=WHITE, highlightbackground=BORDER, highlightthickness=1, padx=4, pady=2)
            camera_cards.append(body)
            body.grid(row=1, column=column, sticky='nsew', padx=3, pady=(0, 3))
            body.columnconfigure(0, weight=1)
            body.rowconfigure(4, weight=1)

            focus_bar = tk.Frame(body, bg='#f1f5f9', highlightbackground='#cbd5e1', highlightthickness=1, padx=4, pady=2)
            focus_bar.grid(row=0, column=0, sticky='ew', pady=(0, 2))
            focus_bar.columnconfigure(1, weight=1)
            focus_badge = label(focus_bar, '未检出', bg='#e2e8f0', fg='#475569', font=(small[0], 10, 'bold'), padx=6)
            focus_badge.grid(row=0, column=0, sticky='w', padx=(0, 6))
            focus_summary = label(focus_bar, f'清晰度 —%（相对本次峰值）· 边缘 — px（— µm）· 对比度 — · 轴残差 — px（门限 {TRIDENT_MAX_AXIS_RMS_PX:g}）· 未检出', bg='#f1f5f9', fg='#475569', width=1)
            focus_summary.grid(row=0, column=1, sticky='ew')
            focus_graph = tk.Canvas(focus_bar, width=96, height=16, bg='#f1f5f9', highlightthickness=0)
            focus_graph.grid(row=0, column=2, sticky='e', padx=(4, 0))
            bind_text_tooltip(focus_summary, focus_summary)

            actions = tk.Frame(body, bg=WHITE)
            actions.grid(row=1, column=0, sticky='ew')
            actions.columnconfigure(4, weight=2)
            toggle = tk.Button(actions, text=title+'预览：关', font=small, padx=4, pady=0,
                               command=lambda n=name: self.baseline_toggle(n))
            toggle.grid(row=0, column=0, padx=(0, 3))
            exposure = button(actions, '重新测曝光', lambda n=name: self.baseline_retest_exposure(n), 'Action.Baseline.TButton')
            exposure.grid(row=0, column=1, padx=(0, 3))
            reset = button(actions, '本路峰值清零', lambda n=name: self.baseline_command('tooltip_peak_reset', {'camera': n}), 'Action.Baseline.TButton')
            reset.grid(row=0, column=2, padx=(0, 3))
            manual_confirm = button(actions, '人工点选', lambda n=name: self.baseline_command('baseline_manual_view', {'camera': n}), 'Action.Baseline.TButton')
            manual_confirm.grid(row=0, column=3, padx=(0, 3))
            path = label(actions, '未分配', fg=MUTED, width=1)
            path.grid(row=0, column=4, sticky='ew')
            reason = label(actions, fg=MUTED, width=1)
            reason.grid(row=0, column=5, sticky='ew')
            actions.columnconfigure(5, weight=1)
            bind_text_tooltip(path, path)
            bind_text_tooltip(toggle, reason)

            manual = tk.Frame(body, bg=WHITE)
            manual.grid(row=2, column=0, sticky='ew', pady=(2, 0))
            manual.columnconfigure(6, weight=1)
            label(manual, '曝光 ms').grid(row=0, column=0)
            entry = ttk.Spinbox(manual, from_=0.1, to=500, increment=0.1, width=6, font=small)
            entry.grid(row=0, column=1, padx=(2, 3))
            set_exposure = button(manual, '设置曝光', lambda n=name: self.baseline_exposure(n, False))
            set_exposure.grid(row=0, column=2, padx=(0, 3))
            restore = button(manual, '恢复曝光', lambda n=name: self.baseline_exposure(n, True))
            restore.grid(row=0, column=3, padx=(0, 3))
            save = button(manual, '设为实际曝光', lambda n=name: self.baseline_save_exposure(n))
            save.grid(row=0, column=4, padx=(0, 3))
            limits = label(manual, '范围 —')
            limits.grid(row=0, column=5, padx=(0, 3))
            saved = label(manual, '已存曝光：无', width=1)
            saved.grid(row=0, column=6, sticky='ew')
            save_reason = label(manual)
            bind_text_tooltip(save, save_reason)
            bind_text_tooltip(saved, saved)

            scan = tk.Frame(body, bg=WHITE)
            scan.grid(row=3, column=0, sticky='ew', pady=(2, 0))
            scan.columnconfigure(1, weight=2)
            scan.columnconfigure(2, weight=1)
            scan_button = button(scan, '扫描详情', lambda n=name: self.show_baseline_scan(n))
            scan_button.grid(row=0, column=0, padx=(0, 3))
            scan_status = label(scan, '扫描：—', fg=MUTED, width=1)
            scan_status.grid(row=0, column=1, sticky='ew')
            result = label(scan, width=1)
            result.grid(row=0, column=2, sticky='ew')
            label(scan, '点击画面放大', fg=MUTED).grid(row=0, column=3, padx=(3, 0))
            bind_text_tooltip(scan_status, scan_status)
            bind_text_tooltip(result, result)

            viewport = tk.Frame(body, bg='#eef1f5')
            viewport.grid(row=4, column=0, sticky='nsew', pady=(2, 0))
            # Place ignores the photo's requested size when sizing the viewport.
            pic = Picture(viewport, live_image_file(self.directory, 'baseline_'+name), self.theme)
            pic.min_mtime_ns = self.started_at_ns
            pic.plc_init_at = self._image_cutoff_at()
            pic.config(borderwidth=0, highlightthickness=0, padx=0, pady=0)
            self.pictures.append(pic)
            if not hasattr(self, 'all_pictures'):
                self.all_pictures = []
            self.all_pictures.append(pic)

            def fit_picture(_event=None, viewport=viewport, pic=pic):
                source_width, source_height = pic.image.size if pic.image is not None else (16, 9)
                width, height = viewport.winfo_width(), viewport.winfo_height()
                fitted_width = min(width, round(height * source_width / source_height))
                fitted_height = min(height, round(width * source_height / source_width))
                pic.place(relx=.5, rely=.5, anchor='center', width=max(1, fitted_width), height=max(1, fitted_height))

            viewport.bind('<Configure>', fit_picture)
            pic.aspect_changed = fit_picture

            readings = tk.Frame(body, bg=WHITE)
            readings.grid(row=5, column=0, sticky='ew')
            readings.columnconfigure(1, weight=1)
            info = label(readings, '预览关闭', fg=MUTED, font=(self.theme.large[0], 13))
            info.grid(row=0, column=0, sticky='w')
            hint = label(readings, fg=COLORS['red'], width=1)
            hint.grid(row=0, column=1, sticky='ew')
            graph = tk.Canvas(readings, width=100, height=16, bg=WHITE, highlightthickness=0)
            graph.grid(row=0, column=2, sticky='e', padx=(3, 0))
            detail = label(readings, width=1, height=2, anchor='nw', justify='left')
            detail.grid(row=1, column=0, columnspan=3, sticky='ew')
            bind_text_tooltip(info, info)
            bind_text_tooltip(hint, hint)
            bind_text_tooltip(detail, detail)
            self.baseline_views[name] = dict(
                title=title, focus_bar=focus_bar, focus_badge=focus_badge, focus_summary=focus_summary,
                focus_graph=focus_graph, manual_confirm=manual_confirm,
                path=path, toggle=toggle, exposure=exposure, reset=reset, reason=reason,
                info=info, hint=hint, detail=detail, graph=graph, picture=pic, exposure_entry=entry,
                exposure_set=set_exposure, exposure_restore=restore, exposure_save=save, exposure_saved=saved,
                exposure_save_reason=save_reason, exposure_limits=limits, exposure_result=result,
                scan_button=scan_button, scan_status=scan_status, scan_table_text='')

        footer = tk.Frame(self.baseline, bg=BG)
        footer.grid(row=2, column=0, columnspan=2, sticky='ew')
        footer.columnconfigure(0, weight=1)
        canvas = tk.Canvas(footer, height=96, highlightthickness=0, bg=BG)
        canvas.grid(row=0, column=0, sticky='ew')
        scroll = ttk.Scrollbar(footer, orient='vertical', command=canvas.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        canvas.configure(yscrollcommand=scroll.set)
        cards = tk.Frame(canvas, bg=BG)
        window = canvas.create_window(0, 0, window=cards, anchor='nw')
        geometry = ScrollGeometry(canvas, window)

        def fit_results(_event):
            # Camera cards request only their controls and readings, since the pictures use place.
            page_width = self.baseline.winfo_width()
            if page_width <= 1:
                return
            camera_height = max(card.winfo_reqheight() for card in camera_cards)
            picture_height = round((page_width // 2 - 16) * 9 / 16)
            spare = self.baseline.winfo_height() - head.winfo_reqheight() - camera_height - picture_height - 9
            height = min(cards.winfo_reqheight(), max(52, spare))
            if height != canvas.winfo_reqheight():
                canvas.configure(height=height)

        self.baseline.bind('<Configure>', fit_results)
        canvas.bind('<Configure>', geometry.viewport_changed)
        cards.bind('<Configure>', geometry.content_changed)
        cards.bind('<Configure>', fit_results, add='+')
        for column in (0, 1):
            cards.columnconfigure(column, weight=1, uniform='baseline_results')
        for column, (title, key, initial) in enumerate((
            ('本次结果', 'result', '等待测量'), ('现有基准与工具补偿', 'existing', '—')
        )):
            body = self.card(cards, title, 0, column)
            card = body.master
            card.title_label.config(font=(small[0], 11, 'bold'))
            value = label(body, initial, anchor='nw', justify='left', width=1, height=0, wraplength=600)
            value.grid(row=0, column=0, sticky='nsew')
            body.bind('<Configure>', lambda event, value=value: value.config(wraplength=max(100, event.width - 8)))
            for widget in (card, card.title_label, body, value):
                widget.bind('<Button-4>', lambda _: canvas.yview_scroll(-1, 'units'))
                widget.bind('<Button-5>', lambda _: canvas.yview_scroll(1, 'units'))
            setattr(self, 'baseline_' + key, value)
            setattr(self, 'baseline_' + ('results' if key == 'result' else key) + '_card', card)
        self.baseline_footer = footer

    def show_baseline_scan(self, name):
        if name in self.baseline_scan_dialogs:
            self.baseline_scan_dialogs[name]['window'].lift()
            return
        view = self.baseline_views[name]
        top = tk.Toplevel(self.root)
        top.title(view['title'] + ' · 扫描详情')
        top.transient(self.root)
        font = (self.theme.body[0], 11)
        status = self.label(top, view['scan_status'].cget('text'), font=font, fg=MUTED)
        status.pack(fill='x', padx=12, pady=(8, 0))
        table = self.label(top, view['scan_table_text'], font=font, justify='left')
        table.pack(fill='both', expand=True, padx=12, pady=(0, 8))
        self.baseline_scan_dialogs[name] = dict(window=top, status=status, table=table)
        top.bind('<Destroy>', lambda event: self.baseline_scan_dialogs.pop(name, None) if event.widget is top else None)

    def baseline_toggle(self, name):
        item = getattr(self, 'baseline_preview', {}).get(name) or {}
        self.baseline_command('tooltip_preview', {'camera':name, 'on':True if item.get('error') else not item.get('on', False)})

    def _send_page_command(self, page, name, params=None):
        from nest_clear.tooloffset.commands import send
        if getattr(self, page + '_pending', 0):
            setattr(self, page + '_command_message', '上一条命令处理中')
            getattr(self, page + '_message').config(text='上一条命令处理中', fg=COLORS['yellow'])
            return
        try:
            seq = send(self.directory, name, params, acknowledged=getattr(self, page + '_ack', 0))
        except OSError:
            logger.exception('写命令失败：%s', name)
            setattr(self, page + '_command_message', '命令写入失败，请重试')
            return
        setattr(self, page + '_pending', seq)
        setattr(self, page + '_pending_name', name)
        setattr(self, page + '_pending_since', time.monotonic())
        setattr(self, page + '_command_message', '')
        getattr(self, page + '_message').config(text='上一条命令处理中', fg=COLORS['yellow'])
        return seq

    def _check_page_command(self, page, ack, *, supervisor=None, main=None):
        pending = getattr(self, page + '_pending', 0)
        if not pending:
            return
        if ack >= pending:
            setattr(self, page + '_pending', 0)
            setattr(self, page + '_command_message', '')
        elif time.monotonic() - getattr(self, page + '_pending_since', time.monotonic()) >= 5:
            name = getattr(self, page + '_pending_name', '未知')
            sup_path = supervisor_state_file(self.directory)
            try:
                disk_sup_age = max(0, time.time() - sup_path.stat().st_mtime)
            except OSError:
                disk_sup_age = None
            use_file_data = 'file_data' in self.__dict__ or hasattr(self, 'files')
            if supervisor is None:
                supervisor = getattr(self, '_last_supervisor', None)
                supervisor_age = getattr(self, '_last_supervisor_age', None) if supervisor is not None else disk_sup_age
                if supervisor is None:
                    supervisor = self.file_data(sup_path) if use_file_data else read_json(sup_path)
            else:
                supervisor_age = disk_sup_age if disk_sup_age is not None else (0 if supervisor else None)
            if main is None:
                main = getattr(self, '_last_main', None)
                if main is None:
                    main_path = main_status_file(self.directory)
                    main = self.file_data(main_path) if use_file_data else read_json(main_path)
            try:
                main_alive_age = max(0, time.time() - main_alive_file(self.directory).stat().st_mtime)
            except OSError:
                main_alive_age = None
            message = command_timeout_message(name, supervisor, main, supervisor_age=supervisor_age, main_alive_age=main_alive_age)
            logger.warning(message)
            setattr(self, page + '_pending', 0)
            setattr(self, page + '_command_message', message)

    def baseline_command(self, name, params=None):
        return self._send_page_command('baseline', name, params)

    def baseline_exposure(self, name, restore):
        params = {'camera': name}
        if not restore:
            params['exposure_ms'] = self.baseline_views[name]['exposure_entry'].get()
        seq = self.baseline_command('tooltip_exposure_restore' if restore else 'tooltip_exposure_set', params)
        if seq:
            self.baseline_exposure_pending[name] = (seq, time.monotonic())
            self.baseline_views[name]['exposure_result'].config(text='设置中…', fg=INK)

    def baseline_retest_exposure(self, name):
        seq = self.baseline_command('tooltip_exposure_retest', {'camera': name})
        if seq:
            self.baseline_exposure_pending[name] = (seq, time.monotonic())
            self.baseline_views[name]['exposure_result'].config(text='等待扫描…', fg=INK)

    def baseline_save_exposure(self, name):
        view = self.baseline_views[name]
        current = view.get('current_exposure')
        if not isinstance(current, (int, float)):
            return
        saved = view.get('saved_exposure') or {}
        old = saved.get('exposure')
        old_text = f'{old/10:.1f} ms' if type(old) is int else '无'
        side = '正面' if name == 'front' else '侧面'
        if not messagebox.askyesno('设为实际曝光', f'将{side}相机曝光 {current:.1f} ms 设为实际参数（覆盖已存的 {old_text}）？', parent=self.root):
            return
        seq = self.baseline_command('tooltip_exposure_save', {'camera': name, 'expected_exposure': round(current * 10)})
        if seq:
            self.baseline_exposure_pending[name] = (seq, time.monotonic())
            view['exposure_result'].config(text='保存中…', fg=INK)

    def update_baseline(self, main, supervisor=None):
        data = main.get('baseline') or {}; phase = data.get('phase') or 'idle'
        self.baseline_ack = main.get('command_seq', 0)
        auto = main.get('auto_baseline') or {}
        auto_active = bool(auto.get('active'))
        runout = data.get('runout') or {}
        pending_name = getattr(self, 'baseline_pending_name', '')
        ack = (runout.get('reply_seq') or 0) if pending_name.startswith('tooltip_runout_') else self.baseline_ack
        self._check_page_command('baseline', ack, supervisor=supervisor, main=main)
        tool = data.get('tool'); candidate = data.get('candidate') or {}; existing = data.get('existing') or {}
        self.baseline_heading.config(text=f'当前：工具{tool}' if tool else '当前：未选择', bg='#2563eb' if tool == 1 else '#d56713' if tool == 2 else '#667085')
        no_main = supervisor is not None and not supervisor.get('child_pid')
        cmd_message = getattr(self, 'baseline_command_message', '')
        if auto.get('blocked_manual') and phase not in ('idle', 'done', 'prepare', 'unknown'):
            cmd_message = cmd_message or auto.get('message', '')
        message = cmd_message or ('上一条命令处理中' if self.baseline_pending else data.get('message') or '请开始对刀基准建立')
        if phase == 'unknown': message = '对刀状态未知或已过期'
        if no_main and not cmd_message.startswith('主程序未运行'):
            message = '主程序未运行（等待 PLC 初始化）　' + message
        msg_color = COLORS['red'] if phase == 'fail' or (phase == 'done' and any(word in message for word in ('失败', '异常'))) else COLORS['green'] if phase in ('success', 'saved') else INK
        self.baseline_message.config(text=message, fg=COLORS['red'] if getattr(self, 'baseline_command_message', '') else COLORS['yellow'] if self.baseline_pending else msg_color)
        live = data.get('live_delta')
        self.baseline_live.config(
            text=f'中心偏差（参考）：横向 {live[0]:+.3f} mm / 竖向 {live[1]:+.3f} mm' if isinstance(live, list) and len(live) == 2 else '中心偏差（参考）：等待针尖',
            fg=MUTED,
        )
        notice = data.get('notice') or ''
        if not notice and tool in (1, 2):
            selected_old = existing.get(f'tool{tool}') or {}
            if selected_old.get('upstream_reason'): notice = f"工具{tool}：{selected_old['upstream_reason']}"
            elif selected_old.get('offset_newer'): notice = f'提示：工具{tool} 的工具偏移标定结果比现有对刀基准新'
        camera_diffs = [f'工具{i}: ' + '、'.join((existing.get(f'tool{i}') or {}).get('camera_differences') or []) for i in (1,2) if (existing.get(f'tool{i}') or {}).get('camera_differences')]
        if camera_diffs: notice = '对刀相机设置已变更（' + '；'.join(camera_diffs) + '），基准需重建'
        self.baseline_notice.config(text=notice)
        def enable(widget, condition): widget.config(state='normal' if condition and not self.baseline_pending else 'disabled')
        enable(self.baseline_start, not auto_active and phase in ('idle', 'done', 'prepare') and (supervisor is None or bool(supervisor.get('child_pid'))))
        self.baseline_preview = data.get('preview') or {}; self.baseline_devices = data.get('detected_cameras') or []
        preparing = phase in ('idle', 'done', 'prepare') and any(
            (self.baseline_preview.get(n) or {}).get('on') or (self.baseline_preview.get(n) or {}).get('error')
            for n in ('front', 'side')
        )
        if preparing:
            self.baseline_footer.grid_remove()
            self.baseline_results_card.grid_remove()
            self.baseline_existing_card.grid_remove()
            self.baseline_live.grid_remove()
            self.baseline_notice.grid_remove()
        else:
            self.baseline_footer.grid()
            self.baseline_results_card.grid()
            self.baseline_existing_card.grid()
            self.baseline_live.grid()
            if notice: self.baseline_notice.grid()
            else: self.baseline_notice.grid_remove()
        if supervisor is None:  # Legacy callers without a supervisor snapshot.
            permissions = {n: (phase in ('idle', 'done', 'prepare') and main.get('mode', '空闲') in ('空闲', '对刀基准建立中'), None) for n in ('front', 'side')}
        else:
            from nest_clear.preview.eligibility import preview_eligibility
            try:
                age = max(0, time.time() - supervisor_state_file(self.directory).stat().st_mtime)
            except OSError:
                age = None
            permissions = {n: preview_eligibility(supervisor, age, main.get('mode'), n) for n in ('front', 'side')}
        preview_path = tooltip_preview_file(self.directory)
        preview_doc = self.file_data(preview_path)
        try:
            preview_age = max(0.0, time.time() - preview_path.stat().st_mtime)
        except OSError:
            preview_age = None
        ready_reason = ''
        for name, label in (('front', '正面'), ('side', '侧面')):
            camera = (data.get('preview') or {}).get(name) or {}
            live_cam = extract_tooltip_preview(preview_doc, name, file_age=preview_age)
            if not camera.get('on'):
                ready_reason = f'请打开{label}相机预览'; break
            if not live_cam or live_cam.get('detection_status') != '精定位':
                ready_reason = f'{label}针尖未精定位'; break
        active = bool(runout.get('active')); busy = bool(runout.get('busy'))
        enable(self.runout_start, not active and not ready_reason)
        enable(self.runout_press, active and not busy and not ready_reason)
        enable(self.runout_end, active and not busy)
        result = runout.get('result') or {}
        maximum = result.get('max_deviation_um')
        self.runout_max.config(text=f'最大离心量 {maximum:.1f} µm　{"合格" if result.get("pass") else "不合格"}' if maximum is not None else '最大离心量 — µm',
                               fg=(COLORS['green'] if result.get('pass') else COLORS['red']) if maximum is not None else INK)
        if result:
            diameter = result.get('circle_fit_diameter_um')
            noise = result.get('noise_um') or {}
            detail = (f"次数 {result['count']}　ΔX {result['delta_x_um']:+.1f} / ΔY {result['delta_y_um']:+.1f} µm　"
                      f"{'合格' if result['pass'] else '不合格'}　{'已稳定' if result['stable'] else '未稳定'}　"
                      f"拟合圆直径 {f'{diameter:.1f}' if diameter is not None else '—'} µm（参考）　"
                      f"噪声 正面 {noise.get('front', 0):.1f} / 侧面 {noise.get('side', 0):.1f} µm")
        else:
            detail = '次数 0　等待记录'
        message = runout.get('message') or ''
        if message and not (ready_reason and message == '请打开两路预览并精定位'):
            detail += '　' + message
        if ready_reason: detail += '　' + ready_reason
        if runout.get('rejected_reason'): detail += '\n最近一次作废：' + runout['rejected_reason']
        self.runout_detail.config(text=detail)
        focus_palettes = {
            'green': ('#dcfce7', '#166534', '#86efac', '#16a34a', WHITE),
            'yellow': ('#fef3c7', '#92400e', '#fcd34d', '#d97706', WHITE),
            'red': ('#fee2e2', '#b91c1c', '#fca5a5', '#dc2626', WHITE),
            'gray': ('#f1f5f9', '#475569', '#cbd5e1', '#e2e8f0', '#475569'),
        }
        cfg_ui = data.get('config') or {}
        manual_confirmed = data.get('manual_confirmed') or {}
        session_live = phase in ('live', 'fail') and bool(tool) and not no_main
        live_by_cam = {}
        held_cameras = []
        any_cam_active = session_live
        for name, widgets in self.baseline_views.items():
            may_prepare, blocked_reason = permissions[name]
            item = self.baseline_preview.get(name) or {}; on = item.get('on', False)
            if on:
                any_cam_active = True
            import re
            device = item.get('device') or '未分配'
            short = re.search(r'usb-[0-9]+:[0-9.]+', str(device))
            rule = '口号小=正面' if name == 'front' else '口号大=侧面'
            widgets['path'].config(text='设备：' + (short.group(0) if short else str(device)) + f'（自动：{rule}）')
            title = '主对刀相机（正面）' if name == 'front' else '辅助对刀相机（侧面）'
            live = extract_tooltip_preview(preview_doc, name, file_age=preview_age)
            display = baseline_preview_display(item, live=live, allow_inline=(preview_age is None and not preview_doc), session_live=session_live)
            button_text = title+'预览：'+('未知' if phase == 'unknown' else '开' if on else '关')
            widgets['reason'].config(text='' if may_prepare else '不可用：' + (blocked_reason or '会话进行中'))
            if phase == 'unknown': may_prepare = False
            if may_prepare: widgets['reason'].grid_remove()
            else: widgets['reason'].grid()
            widgets['toggle'].config(text=button_text, fg=COLORS['red'] if display['failed'] else INK, bg='#fee4e2' if display['failed'] else '#b7ebc6' if on else '#e5e7eb', state='normal' if may_prepare and not self.baseline_pending else 'disabled')
            scan_reason = ('请打开相机预览' if not on else '正在测曝光' if item.get('exposure_busy') else '请先精定位工具' if not live or live.get('detection_status') != '精定位' else '当前不可操作' if not may_prepare else '')
            enable(widgets['exposure'], not scan_reason and name not in self.baseline_exposure_pending); enable(widgets['reset'], (on and may_prepare) or session_live)
            enable(widgets['manual_confirm'], phase in ('live', 'fail', 'success', 'saved') and not no_main)
            widgets['manual_confirm'].config(text='人工点选 ✓' if manual_confirmed.get(name) else '人工点选')
            scan_status = item.get('exposure_progress') or scan_reason
            scan_rows = item.get('exposure_scan_rows') or []
            lines = []
            if scan_rows:
                ref = scan_rows[0].get('prong_ref', '—')
                lines = [f'曝光 ms　识别　齿数（参考 {ref}）　对比度　清晰度%　背景　背景饱和/工具发白　合格']
                for row in scan_rows:
                    lines.append(f"{row.get('exposure', 0)/10:g}　{'是' if row.get('recognized') else '否'}　{row.get('prongs', 0)}　{row.get('contrast', 0):.1f}　{row.get('sharpness_percent', 0):.0f}%　{row.get('background', 0):.0f}　{row.get('saturated_fraction', 0):.1%}/{row.get('tool_whiteness', 0):.1%}　{'是' if row.get('qualified') else '否'}{' ★' if row.get('selected') else ''}　{'、'.join(row.get('reasons') or [])}")
            selected = next((row for row in scan_rows if row.get('selected')), None)
            summary = f"选 {selected.get('exposure', 0)/10:g} ms ★" if selected is not None else ''
            if scan_rows and selected is None and not item.get('exposure_busy') and not any(row.get('qualified') for row in scan_rows):
                reasons = dict.fromkeys(reason for row in scan_rows for reason in (row.get('reasons') or []))
                summary = '无合格档'
                if reasons:
                    summary += '：' + '、'.join(reasons)
            parts = (scan_status, summary) if item.get('exposure_progress') else (summary, scan_status)
            status_text = '扫描：' + ('　'.join(text for text in parts if text) or '—')
            table_text = '\n'.join(lines)
            widgets['scan_status'].config(text=status_text)
            widgets['scan_table_text'] = table_text
            scan_dialog = self.baseline_scan_dialogs.get(name)
            if scan_dialog is not None:
                scan_dialog['status'].config(text=status_text)
                scan_dialog['table'].config(text=table_text)
            limits = item.get('exposure_limits') or {}
            valid_limits = all(type(limits.get(key)) is int for key in ('min', 'max', 'step')) and limits.get('step', 0) > 0
            if valid_limits:
                widgets['exposure_entry'].config(from_=limits['min']/10, to=limits['max']/10, increment=limits['step']/10)
                widgets['exposure_limits'].config(text=f"范围 {limits['min']/10:g}–{limits['max']/10:g} ms，步进 {limits['step']/10:g}")
            else:
                widgets['exposure_limits'].config(text='范围 —')
            pending = self.baseline_exposure_pending.get(name)
            result = item.get('exposure_result') or {}
            if pending and result.get('seq') == pending[0] and result.get('state') in ('done', 'error'):
                self.baseline_exposure_pending.pop(name, None)
                widgets['exposure_result'].config(text=result.get('message', ''), fg=COLORS['red'] if result['state'] == 'error' else INK)
                widgets['last_exposure_reply'] = result.get('seq')
            elif pending and time.monotonic() - pending[1] >= 5:
                self.baseline_exposure_pending.pop(name, None)
                widgets['exposure_result'].config(text='曝光操作未完成或未确认，请检查预览', fg=COLORS['red'])
            elif not pending and result.get('seq') is not None and result.get('seq') != widgets.get('last_exposure_reply') and result.get('state') in ('done', 'error'):
                widgets['last_exposure_reply'] = result['seq']
                widgets['exposure_result'].config(text=result.get('message', ''), fg=COLORS['red'] if result['state'] == 'error' else INK)
            pending = name in self.baseline_exposure_pending
            for key in ('exposure_entry', 'exposure_set', 'exposure_restore'):
                enable(widgets[key], on and may_prepare and valid_limits and not pending and not item.get('exposure_busy'))
            saved = item.get('exposure_saved') or {}
            widgets['saved_exposure'] = saved
            saved_value = saved.get('exposure')
            saved_text = f'{saved_value/10:.1f} ms　{saved.get("time") or "时间未知"}' if type(saved_value) is int else '无'
            widgets['exposure_saved'].config(text='已存曝光：' + saved_text)
            current = (live or {}).get('exposure_ms') if isinstance(live, dict) else None
            if current is None:
                current = item.get('exposure_ms')
            widgets['current_exposure'] = current
            save_reason = ('预览未打开' if not on else '曝光操作进行中' if item.get('exposure_busy') or pending else '当前曝光未读回' if not isinstance(current, (int, float)) else '当前不可操作' if not may_prepare else '')
            enable(widgets['exposure_save'], not save_reason)
            widgets['exposure_save_reason'].config(text='不可保存：' + save_reason if save_reason else '')
            def number(value): return f'{value:.2f}' if isinstance(value, (float,int)) else '—'
            delay_warning = False
            focus_live = None if (display['failed'] or (not display['on'] and not display.get('session_live')) or display['no_live_data']) else display['live']
            if focus_live is not None:
                live_by_cam[name] = focus_live
            hold = self.watch_tip_hold(widgets['picture'], (focus_live or {}).get('tip_hold'))
            if hold:
                held_cameras.append(title)
                focus_live = hold['values']
                if name == 'front' and focus_live.get('delta_uv'):
                    scale = float(cfg_ui.get('main_um_per_px', 12.7)) / 1000
                    dx, dy = (value * scale for value in focus_live['delta_uv'])
                    self.baseline_live.config(text=f'中心偏差（参考）：横向 {dx:+.3f} mm / 竖向 {dy:+.3f} mm',
                                              fg=HOLD_FG)
            good_px = (focus_live or {}).get('focus_good_px', cfg_ui.get('focus_good_px', 2.0))
            warn_px = (focus_live or {}).get('focus_warn_px', cfg_ui.get('focus_warn_px', 3.0))
            focus_info = baseline_focus_status(focus_live, good_px=good_px, warn_px=warn_px)
            cam_ready = evaluate_camera_readiness(
                name, focus_live, config=cfg_ui, manual_confirmed=bool(manual_confirmed.get(name))
            )
            bar_bg, bar_fg, bar_border, badge_bg, badge_fg = focus_palettes['gray' if hold else focus_info['color_key']]
            widgets['focus_bar'].config(bg=bar_bg, highlightbackground=bar_border)
            widgets['focus_badge'].config(text=HOLD_TEXT if hold else focus_info['badge'], bg=badge_bg, fg=badge_fg)
            summary_text = focus_info['summary']
            if focus_live is not None:
                summary_text += f" · {cam_ready['stage_text']}"
                if cam_ready.get('wide_edge_note'):
                    summary_text += f"（{cam_ready['wide_edge_note']}）"
                if cam_ready.get('peak_update_note'):
                    summary_text += f"（{cam_ready['peak_update_note']}）"
            widgets['focus_summary'].config(text=summary_text, bg=bar_bg, fg=bar_fg)
            widgets['focus_graph'].config(bg=bar_bg)
            hint_text = display.get('hint', '')
            hint_color = COLORS['red'] if display['failed'] else MUTED
            if display['failed']:
                text = display['message']; color = COLORS['red']
                detail = '清晰度 —　边缘 — µm / — px　对比度 —　识别来源 —　曝光 —'
            elif not display['on'] and not display.get('session_live'):
                text = '状态未知或已过期' if phase == 'unknown' else '预览关闭'; color = MUTED
                detail = f'边缘 — µm / — px　对比度 —　识别来源 —　曝光 — ms {item.get("exposure_source", "未测")}'
            elif display['no_live_data']:
                text = display['message']
                color = COLORS['red'] if item.get('exposure_error') else MUTED
                detail = (str(item.get('exposure_error')) + '　' if item.get('exposure_error') else '') + f'边缘 — µm / — px　对比度 —　识别来源 —　曝光 — ms {item.get("exposure_source", "未测")}'
                cameras = preview_doc.get('cameras') if isinstance(preview_doc, dict) else None
                stale = cameras.get(name, {}) if isinstance(cameras, dict) else {}
                try:
                    age = max(0, (datetime.now().astimezone() - datetime.fromisoformat(stale['captured_at'])).total_seconds() * 1000)
                    if age > 1000:
                        detail += f'　帧龄 {age:.0f} ms　画面延迟'
                        delay_warning = True
                except (KeyError, ValueError, TypeError):
                    pass
            else:
                src = focus_live
                pct = src.get('percent')
                percent_text = f'{pct:.0f}' if isinstance(pct, (int, float)) else '—'
                axis_hint = CAMERA_AXES[name]['jog_hint']
                stage_text = cam_ready['stage_text']
                wide_note = cam_ready.get('wide_edge_note') or ''
                peak_note = cam_ready.get('peak_update_note') or ''
                if cam_ready['edge_near']:
                    color = COLORS['red']
                    hint_text = hint_text or EDGE_MARGIN_MESSAGE
                    hint_color = COLORS['red']
                elif cam_ready['ready']:
                    color = COLORS['green']
                    hint_text = hint_text or wide_note or peak_note or stage_text
                    hint_color = '#b45309' if wide_note else COLORS['green']
                elif cam_ready.get('peak_confirmed') or (isinstance(pct, (int, float)) and pct >= 80):
                    color = COLORS['yellow']
                    hint_text = hint_text or (f"{stage_text}（{peak_note}）" if peak_note else stage_text)
                    hint_color = COLORS['yellow'] if color != COLORS['red'] else COLORS['red']
                else:
                    color = COLORS.get(focus_info['color_key'], COLORS['red'])
                    hint_text = hint_text or (f"{stage_text}（{peak_note}）" if peak_note else stage_text)
                if src.get('source') == 'band_gradient_p995':
                    text = f'清晰度 {percent_text}%（相对本次峰值）　当前 {number(src.get("band_gradient"))} / 本次最佳 {number(src.get("peak"))}　{axis_hint}'
                else:
                    text = f'清晰度 {percent_text}%（相对本次峰值）　当前 {number(src.get("edge_width_px"))} px / 本次最佳 {number(src.get("peak"))} px　{axis_hint}'
                if cam_ready['edge_near']:
                    text += f'　{EDGE_MARGIN_MESSAGE}'
                tip = src.get('tip_uv')
                delta = src.get('delta_uv')
                source = f'{src.get("detection_status", "—")} {str(src.get("detection_reason") or "")}　针尖 ' + (f'({number(tip[0])}, {number(tip[1])})' if tip else '—')
                if name == 'front' and delta:
                    source += f'　中心参考偏 Δu {number(delta[0])} Δv {number(delta[1])} px'
                if src.get('axis_rms_px') is not None:
                    source += f'　axis_rms {number(src.get("axis_rms_px"))} px'
                if src.get('focus_reason'):
                    source += '　清晰度无效：' + src['focus_reason']
                exposure_source = item.get('exposure_source') or src.get('exposure_source') or '未测'
                exposure_value = src.get('exposure_ms')
                exposure_text = f'{exposure_value:.1f}' if isinstance(exposure_value, (int, float)) else '—'
                detail = (str(item.get('exposure_error')) + '\n' if item.get('exposure_error') else '') + f'{source}\n边缘 {number(src.get("edge_width_um"))} µm / {number(src.get("edge_width_px"))} px　最佳 {number(src.get("peak_edge_width_um"))} µm　对比度 {number(src.get("contrast"))}　曝光 {exposure_text} ms（{exposure_source}）'
                age = src.get('frame_age_ms')
                if isinstance(age, (int, float)):
                    try:
                        age += max(0, (datetime.now().astimezone() - datetime.fromisoformat(src['updated_at'])).total_seconds() * 1000)
                    except (KeyError, ValueError, TypeError):
                        pass
                    detail += f'　帧龄 {age:.0f} ms' + ('　画面延迟' if age > 1000 else '')
                    delay_warning = age > 1000
            if hold:
                text, color = f'{HOLD_TEXT}　{text}', HOLD_FG
                hint_text, hint_color = HOLD_TEXT, HOLD_FG
            widgets['info'].config(text=text, fg=color)
            widgets['hint'].config(text=hint_text, fg=hint_color)
            if hint_text: widgets['hint'].grid()
            else: widgets['hint'].grid_remove()
            widgets['detail'].config(text=detail, fg=HOLD_FG if hold else COLORS['red'] if delay_warning else INK)
            values = (focus_live.get('history') if hold else display.get('history')) or []
            for graph in (widgets['graph'], widgets['focus_graph']):
                graph.delete('all')
                if len(values) > 1:
                    width = max(2, graph.winfo_width()); height = max(2, graph.winfo_height())
                    points = [coord for i, v in enumerate(values) for coord in (i*width/(len(values)-1), height-max(0, min(100, v))*height/100)]
                    graph.create_line(*points, fill=HOLD_FG if hold else COLORS['blue'], width=2)

        if live_by_cam:
            overall = evaluate_baseline_readiness(
                live_by_cam.get('front'), live_by_cam.get('side'), config=cfg_ui, manual_confirmed=manual_confirmed
            )
        elif isinstance(data.get('live_readiness'), dict):
            overall = data['live_readiness']
        else:
            overall = evaluate_baseline_readiness(None, None, config=cfg_ui, manual_confirmed=manual_confirmed)
        if not any_cam_active and phase in ('idle', 'done', 'unknown'):
            ob_bg, ob_fg, ob_bd = '#f1f5f9', '#475469', '#cbd5e1'
            ob_text = f'等待打开两路预览或开始对刀基准建立（{GEOMETRY_SUMMARY}）'
        else:
            ob_bg, ob_fg, ob_bd, _, _ = focus_palettes.get(overall.get('banner_color', 'gray'), focus_palettes['gray'])
            ob_text = overall.get('banner_text', '')
        if held_cameras:
            ob_bg, ob_fg, ob_bd, _, _ = focus_palettes['gray']
            ob_text = '、'.join(held_cameras) + f' {HOLD_TEXT}，显示上一次读数'
        self.baseline_overall_bar.config(bg=ob_bg, highlightbackground=ob_bd)
        self.baseline_overall.config(text=ob_text, bg=ob_bg, fg=ob_fg)

        def enable_main(widget, condition): enable(widget, condition and not no_main)
        for i, button in enumerate(self.baseline_tools, 1):
            enable_main(button, phase == 'select'); button.config(style='Selected.Baseline.TButton' if i == tool else 'Baseline.TButton')
        can_measure_phase = phase in ('live', 'fail', 'success', 'saved') and not no_main
        ready_to_measure = can_measure_phase and bool(overall.get('ready'))
        enable(self.baseline_measure, ready_to_measure and not auto_active)
        if ready_to_measure:
            self.baseline_measure_reason.config(text='')
        elif no_main:
            self.baseline_measure_reason.config(text='不可点：主程序未运行')
        elif phase not in ('live', 'fail', 'success', 'saved'):
            self.baseline_measure_reason.config(text='不可点：请先点击开始并选择工具')
        else:
            self.baseline_measure_reason.config(text='不可点：' + (overall.get('disabled_reason') or '两路针尖尚未都最清晰'))
        enable_main(self.baseline_manual, phase in ('live', 'fail', 'success', 'saved'))
        enable_main(self.baseline_aux, phase in ('success', 'saved') and bool(candidate.get('p0')))
        enable_main(self.baseline_save, phase == 'success')
        enable_main(self.baseline_end, phase not in ('idle', 'done'))
        any_prep_reset = any((self.baseline_preview.get(n) or {}).get('on') and permissions[n][0] for n in ('front', 'side'))
        enable(self.baseline_peak_reset, session_live or any_prep_reset)
        pixels = candidate.get('pixels') or {}; focus = candidate.get('focus') or {}; click = candidate.get('click') or {}
        def vector(value, digits=2):
            return '(' + ', '.join(f'{x:.{digits}f}' for x in value) + ')' if isinstance(value, (list,tuple)) else '—'
        lines = [f"主相机中心偏差（参考）mm：{vector(candidate.get('delta_mm'), 3)}",
                 f"主/辅针尖：{vector(pixels.get('front'))} / {vector(pixels.get('side'))}　P0：{vector(candidate.get('p0'), 3)}"]
        for key, title in (('front','主'), ('side','辅助')):
            item = focus.get(key) or {}
            conf = item.get('confidence'); conf = f'{conf:.2f}' if isinstance(conf, (int, float)) else '—'
            focused = item.get('focused'); focused_text = ('清晰' if focused else '模糊') if isinstance(focused, bool) else '—'
            edge = item.get('edge_width_px'); edge = f'{edge:.2f}' if isinstance(edge, (int,float)) else '—'
            fpct = item.get('focus_percent'); fpct_text = f'{fpct:.0f}%' if isinstance(fpct, (int, float)) else '—'
            coarse = '（粗定位）' if item.get('coarse') else ''
            override = f"　{item['override_note']}" if item.get('override_note') else ('　人工确认' if item.get('manual_override') else '')
            lines.append(f"{title}相机：清晰度 {fpct_text}　可靠度 {conf}　{focused_text}{coarse}　边缘 {edge}px　人工 {'是' if key in click else '否'}{override}")
        self.baseline_result.config(text='\n'.join(lines))
        lines = []
        for i in (1, 2):
            old = existing.get(f'tool{i}') or {}
            override_flag = '；'.join(old.get('override_notes') or []) if old.get('override_notes') else ('人工确认' if old.get('manual_override') else '')
            flags = ' '.join(x for x in ('雅可比待定' if old.get('jacobian_pending') else '', '基准过时' if old.get('stale') else '', override_flag) if x)
            offset_note = '工具偏移不存在' if old.get('tool_offset_missing') else '工具偏移比基准新' if old.get('offset_newer') else ''
            comp = vector(old.get('offset_xyz'), 3)
            lines.append(f"工具{i}：{display_time(old.get('time'))}　P0 {vector(old.get('p0'), 3)}　补偿 {comp}　{flags}".rstrip())
            lines.append(f"　主/辅 {vector(old.get('pixels',{}).get('front'))} / {vector(old.get('pixels',{}).get('side'))}　{offset_note}".rstrip())
        cfg = data.get('config') or {}; selected_comp = data.get('offset_xyz')
        lines.append(f"当前所选补偿：{vector(selected_comp, 3)}　主/辅比例：{cfg.get('main_um_per_px',12.7)} / {cfg.get('aux_um_per_px',13.5)} μm/px（参考）")
        self.baseline_existing.config(text='\n'.join(lines))
        if phase == 'confirm' and self.baseline_dialog is None: self.baseline_confirm(data)
        elif phase != 'confirm' and self.baseline_dialog is not None: self.baseline_dialog.destroy(); self.baseline_dialog = None
        self.auto_baseline_panel.update_state(auto, self.baseline_pending)

    def baseline_confirm(self, data):
        tool = data.get('tool'); candidate = data.get('candidate') or {}; old = (data.get('existing') or {}).get(f'tool{tool}') or {}
        top = tk.Toplevel(self.root); self.baseline_dialog = top; top.title(f'确认覆盖【工具{tool}】的对刀基准')
        modal_window(top, self.root)
        tk.Label(top, text=f'确认覆盖【工具{tool}】的对刀基准', bg='#2563eb' if tool == 1 else '#d56713', fg=WHITE, font=(self.theme.title[0], 20, 'bold'), padx=20, pady=8).pack(fill='x')
        def difference(a, b):
            return [round(x-y, 4) for x,y in zip(a,b)] if isinstance(a, (tuple,list)) and isinstance(b, (tuple,list)) and len(a)==len(b) else '—'
        def vec(a):
            return '(' + ', '.join(f'{v:.3f}' for v in a) + ')' if isinstance(a, (tuple,list)) else '—'
        op = old.get('pixels') or {}; npix = candidate.get('pixels') or {}
        text = f"旧：{old.get('time','无')}  P0 {vec(old.get('p0'))}  主 {vec(op.get('front'))}  辅 {vec(op.get('side'))}\n新：待保存  P0 {vec(candidate.get('p0'))}  主 {vec(npix.get('front'))}  辅 {vec(npix.get('side'))}\n差值：P0 {vec(difference(candidate.get('p0'),old.get('p0')))}  主 {vec(difference(npix.get('front'),op.get('front')))}  辅 {vec(difference(npix.get('side'),op.get('side')))}"
        tk.Label(top, text=text, justify='left', font=self.theme.body, padx=20, pady=16).pack()
        row=tk.Frame(top); row.pack()
        ttk.Button(row, text='覆盖保存', command=lambda:self.baseline_command('baseline_confirm', {'accept':True})).pack(side='left', padx=15, pady=10)
        ttk.Button(row, text='不保存', command=lambda:self.baseline_command('baseline_confirm', {'accept':False})).pack(side='left', padx=15, pady=10)
        if hasattr(top, 'protocol'): top.protocol('WM_DELETE_WINDOW', lambda:self.baseline_command('baseline_confirm', {'accept':False}))
        if hasattr(top, 'winfo_reqwidth'):
            top.update_idletasks()
            x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - top.winfo_reqwidth()) // 2)
            y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - top.winfo_reqheight()) // 2)
            top.geometry(f'+{x}+{y}')

    def build_pickacc(self):
        self.pickacc_pending = 0; self.pickacc_dialog = None
        self.pickacc.columnconfigure(0, weight=1); self.pickacc.columnconfigure(1, weight=1)
        self.pickacc.rowconfigure(1, weight=3, uniform='pickacc'); self.pickacc.rowconfigure(2, weight=2, uniform='pickacc')
        head = self.card(self.pickacc, '挑取精度标定', 0, 0, columnspan=2)
        bar = tk.Frame(head, bg=WHITE); bar.grid(row=0, column=0, sticky='ew'); bar.columnconfigure(2, weight=1)
        self.pickacc_heading = tk.Label(bar, text='当前：等待 PLC 指定', bg='#667085', fg=WHITE, font=(self.theme.title[0],20,'bold'), padx=12)
        self.pickacc_heading.grid(row=0,column=0,padx=4)
        self.pickacc_message = tk.Label(bar, text='等待 PLC 请求', bg=WHITE, fg=INK, font=(self.theme.title[0],16), anchor='w')
        self.pickacc_plc_id = tk.Label(bar, text='40906=—', bg=WHITE, fg=INK, font=self.theme.body)
        self.pickacc_plc_id.grid(row=0, column=1, padx=8)
        self.pickacc_message.grid(row=0,column=2,sticky='ew',padx=8)
        controls=tk.Frame(head,bg=WHITE); controls.grid(row=1,column=0,sticky='ew'); controls.columnconfigure(4,weight=1)
        self.pickacc_calculate=ttk.Button(controls,text='计算补偿',style='OffsetPlace.TButton',command=lambda:self.pickacc_command('pickacc_calculate')); self.pickacc_calculate.grid(row=0,column=5,padx=4)
        self.pickacc_record_z=ttk.Button(controls,text='记录下针 Z',style='OffsetPlace.TButton',command=lambda:self.pickacc_command('pickacc_record_z')); self.pickacc_record_z.grid(row=0,column=6,padx=4)
        self.pickacc_discard=ttk.Button(controls,text='本点作废重测',command=lambda:self.pickacc_command('pickacc_discard')); self.pickacc_discard.grid(row=0,column=7,padx=4)
        self.pickacc_abort=ttk.Button(controls,text='放弃本次标定',command=lambda:self.pickacc_command('abort')); self.pickacc_abort.grid(row=0,column=8,padx=4)
        self.pickacc_existing=tk.Label(head,text='',bg=WHITE,fg=COLORS['yellow'],font=self.theme.body,anchor='w',justify='left'); self.pickacc_existing.grid(row=2,column=0,sticky='ew')
        self.pickacc_z_info=tk.Label(head,text='',bg=WHITE,fg=INK,font=self.theme.body,anchor='w',justify='left'); self.pickacc_z_info.grid(row=3,column=0,sticky='ew')
        self.pickacc_progress=tk.Label(head,text='',bg=WHITE,fg=INK,font=self.theme.body,anchor='w'); self.pickacc_progress.grid(row=4,column=0,sticky='ew')
        images=tk.Frame(self.pickacc,bg=BG); images.grid(row=1,column=0,sticky='nsew'); images.columnconfigure(0,weight=3); images.columnconfigure(1,weight=2); images.rowconfigure(0,weight=1)
        self.pickacc_picture = self.picture(self.card(images,'相机画面 · 点击放大',0,0),'pickacc_latest')
        self.pickacc_crop_picture = self.picture(self.card(images,'当前目标放大图',0,1),'pickacc_crop')
        tray=self.card(self.pickacc,'料盘示意',1,1)
        self.pickacc_tray_title=tray.master.title_label
        self.pickacc_tray=tk.Canvas(tray,bg=WHITE,highlightthickness=0); self.pickacc_tray.grid(row=0,column=0,sticky='nsew')
        table=self.card(self.pickacc,'测点记录',2,0,columnspan=2)
        columns=('序号','目标','阶段','下发 XY','实到 XY','dx','dy','|r|','下针 Z','备注')
        self.pickacc_table=self.table_widget(table,columns,(50,55,90,155,155,70,70,70,80,175))
        scroll=ttk.Scrollbar(table,orient='vertical',command=self.pickacc_table.yview); scroll.grid(row=0,column=1,sticky='ns'); self.pickacc_table.configure(yscrollcommand=scroll.set,style='Offset.Treeview')
        self.pickacc_stats=tk.Label(table,text='',bg=WHITE,fg=INK,font=self.theme.body,anchor='w'); self.pickacc_stats.grid(row=1,column=0,sticky='ew')

    def pickacc_command(self, name, params=None):
        self._send_page_command('pickacc', name, params)

    def update_pickacc(self,main):
        data=main.get('pickacc') or {}; phase=data.get('phase'); self.pickacc_ack=main.get('command_seq',0)
        self._check_page_command('pickacc', self.pickacc_ack)
        tool=data.get('tool')
        raw_tool = data.get('pickacc_tool_id')
        self.pickacc_plc_id.config(text=f"40906={raw_tool if raw_tool is not None else '—'}")
        self.pickacc_heading.config(text=f'当前：工具{tool}（PLC 指定）' if tool in (1, 2) else '当前：等待 PLC 指定',bg='#2563eb' if tool==1 else '#d56713' if tool==2 else '#667085')
        self.pickacc_message.config(text=getattr(self, 'pickacc_command_message', '') or ('上一条命令处理中' if self.pickacc_pending else data.get('message')) or '等待 PLC 请求', fg=COLORS['red'] if getattr(self, 'pickacc_command_message', '') else COLORS['blue'] if phase=='z_step' else INK)
        self.pickacc_calculate.config(state='normal' if phase=='tool_in_place' and not self.pickacc_pending else 'disabled')
        sheet = data.get('sheet')
        v3 = sheet in ('v3', 'v4', 'v5', 'v6')
        if v3:
            self.pickacc_record_z.grid_remove()
        else:
            self.pickacc_record_z.grid()
        self.pickacc_record_z.config(state='normal' if phase=='z_step' and not self.pickacc_pending else 'disabled')
        self.pickacc_discard.config(state='normal' if phase in ('tool_in_place','z_step') and not self.pickacc_pending else 'disabled')
        self.pickacc_abort.config(state='normal' if phase not in (None,'idle','done','failed') and not self.pickacc_pending else 'disabled')
        summaries=[]
        for i in (1,2):
            old=(data.get('existing') or {}).get(f'tool{i}') or {}
            z_type=old.get('z_type')
            if z_type=='constant' and isinstance(old.get('z_mm'), (int, float)):
                z_label=f"Z=全盘 {old['z_mm']:.3f}mm"
            elif z_type=='table':
                z_label=f"Z=Z表({len(old.get('z_nodes') or [])}点)"
            elif z_type=='plane':
                z_label='Z=平面'
            else:
                z_label='Z=—'
            summaries.append(f"工具{i}：{pickacc_type(old.get('type'))} {z_label} {display_time(old.get('time'))} 验证 {len(old.get('verification') or [])}点" + (f"　{old['chain_reason']}" if old.get('chain_reason') else ''))
        self.pickacc_existing.config(text='　｜　'.join(summaries))
        jitter=data.get('z_jitter_mm')
        self.pickacc_z_info.config(text=pickacc_z_summary_text(data), fg=COLORS['red'] if isinstance(jitter, (int, float)) and jitter > 0.02 else COLORS['blue'] if phase=='z_step' else INK)
        progress = f'标定纸 {sheet.upper()}' if sheet else ''
        if v3 and data.get('round_number'):
            progress += (f"　第 {data['round_number']} 轮　已测 {data['measured_count']} / {data['planned_count']} 点"
                         f"　下一目标 {data.get('next_target') or '—'}")
        self.pickacc_progress.config(text=progress)
        self.pickacc_table.delete(*self.pickacc_table.get_children())
        import math
        rows_to_show=list(data.get('samples') or [])
        if phase=='z_step' and isinstance(data.get('pending_sample'), dict):
            rows_to_show.append(data['pending_sample'])
        for i,s in enumerate(rows_to_show,1):
            r=s.get('residual_xy_mm'); sent=s.get('sent_xyz_mm'); actual=s.get('actual_xyz_mm')
            xy=lambda v: f'{v[0]:.3f}, {v[1]:.3f}' if v and len(v)>=2 else '—'
            pz=s.get('pick_z_mm')
            z_text=f'{pz:.3f}' if isinstance(pz,(int,float)) else ('待测' if s is data.get('pending_sample') else '—')
            self.pickacc_table.insert('','end',values=(i,s.get('target'),pickacc_stage(s.get('stage')),xy(sent),xy(actual),f'{r[0]:.3f}' if r else '—',f'{r[1]:.3f}' if r else '—',f'{math.hypot(*r):.3f}' if r else '—',z_text,pickacc_note(s)))
        decision=data.get('decision') or {}; candidate=data.get('candidate') or {}; z_src=candidate if candidate.get('z_type') else (data.get('z_summary') or {})
        mode=pickacc_type(candidate['type']) if candidate.get('type') else '待判定'
        z_mode=pickacc_z_type(z_src.get('z_type'))
        if z_src.get('z_type')=='constant' and isinstance(z_src.get('z_mm'),(int,float)):
            z_mode+=f" {z_src['z_mm']:.3f}mm"
        elif z_src.get('z_type')=='table':
            z_dec=z_src.get('z_decision') or {}
            z_mode+=f" ({len(z_src.get('z_nodes') or [])}点 {z_dec.get('min_z_mm',0):.3f}~{z_dec.get('max_z_mm',0):.3f}mm)"
        validation=[math.hypot(*s['residual_xy_mm']) for s in data.get('samples',[]) if s.get('verification') and s.get('residual_xy_mm') and not s.get('superseded')]
        validation_text=f'验证：{len(validation)} 点，最大 {max(validation):.3f} mm' if validation else '验证：未开始'
        stats = ' / '.join(f'{decision[k]:.3f} mm' if k in decision else '—' for k in ('max_dev_mm', 'std_mm'))
        if v3:
            if not candidate and 'fixed' in decision:
                mode = '固定补偿' if decision['fixed'] else '未通过固定值判定，继续加点'
            self.pickacc_stats.config(text=f'XY 判定：{mode}　最大偏差 / 标准差 {stats}')
        else:
            self.pickacc_stats.config(text=f"XY 判定：{mode}　最大偏差 / 标准差 {stats}　|　下针 Z：{z_mode}　|　{pickacc_infield(data.get('infield') or [])}　{validation_text}")
        self.draw_pickacc_tray(data)
        if phase=='confirm' and self.pickacc_dialog is None: self.pickacc_confirm(data)
        elif phase!='confirm' and self.pickacc_dialog is not None: self.pickacc_dialog.destroy(); self.pickacc_dialog=None

    def draw_pickacc_tray(self,data):
        import math
        c=self.pickacc_tray; c.delete('all'); w=max(c.winfo_width(),200); h=max(c.winfo_height(),120)
        (xmin, xmax), (ymin, ymax) = data.get('travel') or ((80, 180), (-10, 150))
        dx, dy = (xmax - xmin) / 20, (ymax - ymin) / 20
        left,bottom,scale,multiplier=pickacc_tray_geometry(w,h,xmax-xmin,ymax-ymin)
        self.pickacc_tray_title.config(text=f'料盘示意 · 残差箭头 ×{multiplier}  绿≤0.03 黄≤0.05 红>0.05 mm')
        def pos(x,y): return (left+(x-xmin)*scale, bottom-(y-ymin)*scale)
        a=pos(xmin,ymin); b=pos(xmax,ymax); c.create_rectangle(a[0],b[1],b[0],a[1],outline='#667085')
        samples=[s for s in data.get('samples') or [] if s.get('target_xy_mm') and s.get('residual_xy_mm') and not s.get('verification')]
        candidate=data.get('candidate') or {}; nodes=candidate.get('nodes') or []
        if candidate.get('type')=='table' and len(nodes)>=3:
            cells=[(xmin+(gx+.5)*dx,ymin+(gy+.5)*dy) for gx in range(20) for gy in range(20)]
            magnitudes=[]
            for px,py in cells:
                nearest=min(nodes,key=lambda n:(n['x']-px)**2+(n['y']-py)**2)
                magnitudes.append(math.hypot(nearest['dx'],nearest['dy']))
            for gx in range(20):
                for gy in range(20):
                    value=magnitudes[gx*20+gy]
                    color='#f1f9f3' if value<=.03 else '#fffae9' if value<=.05 else '#fdf1ef'
                    x0,y0=pos(xmin+gx*dx,ymin+gy*dy); x1,y1=pos(xmin+(gx+1)*dx,ymin+(gy+1)*dy)
                    c.create_rectangle(x0,y1,x1,y0,fill=color,outline=color)
            c.create_rectangle(a[0],b[1],b[0],a[1],outline='#667085')
        planned=set()
        planned.update(x.get('target') for x in data.get('queue',[]))
        planned.update(x.get('target') for x in data.get('samples',[]))
        planned.add(data.get('target'))
        verification={x.get('target') for x in data.get('queue',[]) if x.get('stage')=='verify'}
        skipped={x.get('target') for x in data.get('skipped',[])}
        planned.update(skipped)
        for label,xy in (data.get('predicted') or {}).items():
            if label not in planned or not (xmin<=xy[0]<=xmax and ymin<=xy[1]<=ymax): continue
            x,y=pos(*xy)
            if label in skipped:
                c.create_line(x-4,y-4,x+4,y+4,fill='#b42318',width=2); c.create_line(x-4,y+4,x+4,y-4,fill='#b42318',width=2)
            elif label in verification: c.create_polygon(x,y-5,x+5,y,x,y+5,x-5,y,fill=WHITE,outline='#667085')
            else: c.create_oval(x-3,y-3,x+3,y+3,outline='#98a2b3')
            c.create_text(x+5,y-5,text=label,anchor='sw',fill='#667085',font=(self.theme.body[0],8))
        for s in data.get('samples') or []:
            xy=s.get('target_xy_mm'); r=s.get('residual_xy_mm')
            if not xy: continue
            if s.get('discarded') and not r:
                x,y=pos(*xy); c.create_line(x-5,y-5,x+5,y+5,fill='#b42318',width=2); c.create_line(x-5,y+5,x+5,y-5,fill='#b42318',width=2); continue
            if not r: continue
            x,y=pos(*xy); d=math.hypot(*r); color='#168448' if d<=.03 else '#d69e00' if d<=.05 else '#b42318'
            if s.get('verification'): c.create_polygon(x,y-5,x+5,y,x,y+5,x-5,y,fill=color)
            else: c.create_oval(x-4,y-4,x+4,y+4,fill=color,outline=color)
            c.create_line(x,y,x+r[0]*multiplier*scale,y-r[1]*multiplier*scale,fill=color,width=2,arrow='last',arrowshape=(8,10,4))
        x_start = int(math.ceil(xmin / 20.0) * 20)
        x_end = int(math.floor(xmax / 20.0) * 20)
        for xval in range(x_start, x_end + 1, 20):
            x,y=pos(xval,ymin); c.create_line(x,y,x,y+4,fill=INK); c.create_text(x,y+6,text=str(xval),anchor='n',fill=INK,font=(self.theme.body[0],8))
        y_start = int(math.ceil(ymin / 20.0) * 20)
        y_end = int(math.floor(ymax / 20.0) * 20)
        for yval in range(y_start, y_end + 1, 20):
            x,y=pos(xmin,yval); c.create_line(x-4,y,x,y,fill=INK); c.create_text(x-7,y,text=str(yval),anchor='e',fill=INK,font=(self.theme.body[0],8))
        c.create_text(b[0]+20,a[1]+6,text='X mm',anchor='nw',fill=INK,font=(self.theme.body[0],8))
        c.create_text(a[0]-8,b[1]-2,text='Y mm',anchor='se',fill=INK,font=(self.theme.body[0],8))
        target=(data.get('predicted') or {}).get(data.get('target'))
        if target:
            x,y=pos(*target); c.create_oval(x-8,y-8,x+8,y+8,outline='#2563eb',width=2)

    def pickacc_confirm(self,data):
        tool=data.get('tool'); candidate=data.get('candidate') or {}; old=(data.get('existing') or {}).get(f'tool{tool}') or {}
        top=tk.Toplevel(self.root); self.pickacc_dialog=top; top.title(f'确认覆盖【工具{tool}】挑取补偿'); modal_window(top, self.root)
        tk.Label(top,text=f'确认覆盖【工具{tool}】挑取补偿',bg='#2563eb' if tool==1 else '#d56713',fg=WHITE,font=self.theme.large,padx=16).pack(fill='x')
        prior=old.get('constant_xy'); current=candidate.get('constant_xy')
        def mean_value(value,nodes):
            if isinstance(value,list) and len(value)==2: return value
            if nodes: return [sum(n[k] for n in nodes)/len(nodes) for k in ('dx','dy')]
            return None
        old_mean=mean_value(prior,old.get('nodes',[])); new_mean=mean_value(current,candidate.get('nodes',[]))
        delta=[round(new_mean[i]-old_mean[i],4) for i in range(2)] if old_mean is not None and new_mean is not None else '无旧结果'
        import math
        valid=[math.hypot(*s['residual_xy_mm']) for s in candidate.get('verification',[]) if s.get('residual_xy_mm')]
        def z_desc(entry):
            if not isinstance(entry, dict) or not entry.get('z_type'): return '未标定'
            if entry['z_type']=='constant' and isinstance(entry.get('z_mm'),(int,float)):
                return f"全盘最大值 {entry['z_mm']:.3f} mm (Z_ref={entry.get('z_ref',0.0):.3f})"
            if entry['z_type']=='plane':
                return f"平面 {pickacc_plane_text(entry['z_plane'])} (Z_ref={entry.get('z_ref',0.0):.3f})"
            nodes=entry.get('z_nodes') or []; zs=[n['z'] for n in nodes if isinstance(n.get('z'),(int,float))]
            rng=f"{min(zs):.3f}~{max(zs):.3f} mm" if zs else '—'
            return f"Z 表 {len(nodes)} 节点 ({rng}, Z_ref={entry.get('z_ref',0.0):.3f})"
        verification = '' if candidate.get('sheet') in ('v3', 'v4', 'v5', 'v6') else f"\n验证：{len(valid)} 点通过，最大 {max(valid,default=0):.3f} mm"
        tk.Label(top,text=f"旧 XY：{pickacc_type(old.get('type'))} {prior or str(len(old.get('nodes',[])))+' 节点'}\n新 XY：{pickacc_type(candidate.get('type'))} {current or str(len(candidate.get('nodes',[])))+' 节点'}\n均值差：{delta}\n旧 Z：{z_desc(old)}\n新 Z：{z_desc(candidate)}{verification}",justify='left',font=self.theme.body,padx=25,pady=15).pack()
        row=tk.Frame(top); row.pack(); ttk.Button(row,text='覆盖保存',command=lambda:self.pickacc_command('pickacc_confirm',{'accept':True})).pack(side='left',padx=15,pady=10); ttk.Button(row,text='不保存',command=lambda:self.pickacc_command('pickacc_confirm',{'accept':False})).pack(side='left',padx=15,pady=10)
        top.protocol('WM_DELETE_WINDOW',lambda:self.pickacc_command('pickacc_confirm',{'accept':False}))
        top.update_idletasks()
        x=self.root.winfo_rootx()+max(0,(self.root.winfo_width()-top.winfo_reqwidth())//2)
        y=self.root.winfo_rooty()+max(0,(self.root.winfo_height()-top.winfo_reqheight())//2)
        top.geometry(f'+{x}+{y}')

    def offset_command(self, name, params=None):
        self._send_page_command('offset', name, params)

    def update_offset_cone_layout(self, enabled):
        if self.offset_cone_layout == enabled:
            return
        self.offset_cone_layout = enabled
        self.offset_tri_title_label.config(
            text='锥尖实时图 + 清晰度曲线 / 逼近外推 · 点击放大' if enabled else self.offset_tri_title,
        )
        self.offset_image_rows.rowconfigure(0, minsize=250 if enabled else 140, weight=2 if enabled else 1)
        self.offset_image_rows.rowconfigure(1, minsize=190 if enabled else 250)
        if enabled:
            for slot in self.offset_tri_slots[1:]:
                slot.grid_remove()
            self.offset_cone_curve.grid()
            self.pictures.append(self.offset_cone_curve)
        else:
            self.offset_cone_curve.grid_remove()
            self.pictures.remove(self.offset_cone_curve)
            for slot in self.offset_tri_slots[1:]:
                slot.grid()

    def update_offset(self, main):
        data = main.get('tooloffset') or {}
        phase = data.get('phase') or 'idle'
        self.offset_ack = main.get('command_seq', 0)
        self._check_page_command('offset', self.offset_ack)

        tool = data.get('tool')
        plc_tool_id = data.get('plc_tool_id', main.get('plc_tool_id'))
        self.offset_heading.config(
            text=f"当前：{'工具' + str(tool) + '（PLC 100/110 指定）' if tool in (1, 2) else '等待 PLC 100/110 指定'}",
            bg='#2563eb' if tool == 1 else '#d56713' if tool == 2 else '#667085',
        )
        self.offset_plc_id.config(text=f"40905={plc_tool_id if plc_tool_id is not None else '—'}")

        tri = data.get('triangulation') or {}
        tri_views = tri.get('views') or []
        view_index = tri.get('view_index', len(tri_views) or 1)
        view_total = tri.get('view_total', 6)
        align = data.get('alignment') or {}
        probe_step = align.get('probe_step') or 0
        align_iter = align.get('align_iteration') or 0

        stage_map = {
            'idle': ('空闲（等待 PLC 90）', '#eef2f6', INK),
            'triangulate': (f"三角定位 第 {view_index}/{view_total} 视角", '#dbeafe', '#1d4ed8'),
            'cone_focus': ('标定尖清晰度 Z 扫描', '#fef3c7', '#92400e'),
            'wait_tool_start': ('90 完成 · 等待 100/110', '#e0f2fe', '#0369a1'),
            'prefocus': ('预对焦', '#fef3c7', '#92400e'),
            'z_center': ('Z 居中', '#fef3c7', '#92400e'),
            'probing': (f"姿态测量 第 {max(1, probe_step)}/4 步", '#fef3c7', '#92400e'),
            'aligning': (f"对准 第 {max(1, align_iter)} 轮", '#fef3c7', '#92400e'),
            'approaching': ('工具尖 Z 逼近外推', '#fef3c7', '#92400e'),
            'wait_130': ('已到位 · 等待 PLC 130 核对', '#dcfce7', '#166534'),
            'done': ('完成（仅记录）' if data.get('cone_depth_mode') else '完成并已保存', '#dcfce7', '#166534'),
            'failed': ('失败（已回 99/131/999）', '#fee2e2', '#b91c1c'),
        }
        stage_text, stage_bg, stage_fg = stage_map.get(phase, (f'阶段：{phase}', '#eef2f6', INK))
        self.offset_stage.config(text=f"阶段：{stage_text}", bg=stage_bg, fg=stage_fg)

        msg = getattr(self, 'offset_command_message', '') or ('上一条命令处理中' if self.offset_pending else data.get('message')) or '等待 PLC 请求 90 (40905=1)'
        msg_fg = COLORS['red'] if getattr(self, 'offset_command_message', '') or phase == 'failed' else '#168448' if phase == 'done' else INK
        self.offset_message.config(text=msg, fg=msg_fg)

        if phase == 'failed' and any(data.get(k) for k in ('failure_code', 'failure_what', 'failure_where', 'failure_hint')):
            detail_lines = []
            if data.get('failure_code'):
                detail_lines.append(f"错误码：{data['failure_code']}    位置：{data.get('failure_where') or '工具偏移标定'}")
            detail_lines.append(f"现象：{data.get('failure_what') or data.get('message') or '—'}")
            detail_lines.append(f"建议：{data.get('failure_hint') or '检查标定尖、相机视野与 PLC 坐标。'}")
            self.offset_failure_detail.config(text='\n'.join(detail_lines))
            self.offset_failure_detail.grid()
            if not data.get('failure_what') or data['failure_what'] == msg:
                self.offset_message.grid_remove()
            else:
                self.offset_message.grid()
        else:
            self.offset_failure_detail.config(text='')
            self.offset_failure_detail.grid_remove()
            self.offset_message.grid()

        active = phase in ('triangulate', 'cone_focus', 'wait_tool_start', 'prefocus', 'z_center', 'probing', 'aligning', 'approaching', 'wait_130') and not self.offset_pending and not data.get('abort_requested')
        self.offset_abort.config(state='normal' if active else 'disabled')

        for idx, lbl in enumerate(self.offset_tri_labels, 1):
            if getattr(self, 'offset_cone_layout', False):
                if idx == 1:
                    self.offset_tri_pics[0].grid()
                    lbl.config(text='锥尖实时图', fg=INK)
                continue
            view = tri_views[idx - 1] if idx - 1 < len(tri_views) else None
            if view:
                self.offset_tri_pics[idx - 1].grid()
            else:
                self.offset_tri_pics[idx - 1].grid_remove()
            if view and not view.get('ok', True):
                status = '抖动大' if view.get('reason', '').startswith('抖动大') else '未采用'
                lbl.config(text=f"视角{idx} {status} {view.get('success_count', 0)}/{view.get('frame_count', 0)}帧", fg=COLORS['red'])
            elif view and view.get('uv'):
                uv = view['uv']
                lbl.config(text=f"视角{idx} ({uv[0]:.1f},{uv[1]:.1f}) 质={view.get('quality', 0):.2f}", fg=INK)
            else:
                lbl.config(text=f"视角{idx}：—", fg=MUTED)

        xyz = tri.get('xyz')
        target_xy = tri.get('target_xy')
        max_res = tri.get('max_residual_mm')
        ratio = tri.get('max_baseline_ratio')
        angle_deg = tri.get('max_angle_deg')
        views_geom = f"{tri.get('effective_views', len(tri_views))}/{len(tri_views)} 有效"
        loo = tri.get('xy_loo_max_mm')
        if loo is not None:
            xy_conclusion = '稳定' if tri.get('xy_stable') else '不稳定'
            xy_status = f"{loo:.4f} / {tri.get('xy_loo_tol_mm', 0.08):.3f} mm · {xy_conclusion}"
        else:
            xy_status = '无法评估' if tri.get('xy_stable') is False else '—'
        if ratio is not None and angle_deg is not None:
            views_geom += f"  (基线比 {ratio:.3f} / {angle_deg:.1f}°)"
        self.offset_tri_grid.set({
            '标定尖 XYZ': f"({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) mm" if xyz else '—',
            '目标机台 XY': f"({target_xy[0]:.4f}, {target_xy[1]:.4f}) mm" if target_xy else '—',
            '视角 / 夹角': views_geom if tri_views else '—',
            'XY 稳定性': xy_status,
            '射线最大残差': f"{max_res:.4f} mm" if max_res is not None else '—',
        })

        dxy = align.get('delta_xy_mm')
        gap_mm = align.get('gap_mm')
        pred_gap = align.get('predicted_gap_mm')
        p0 = data.get('p0')
        p_final = data.get('p_final')
        plc_final = data.get('plc_final')
        jacs = align.get('jacobians') or {}
        if jacs:
            f_rms = (jacs.get('front') or {}).get('rms_px')
            s_rms = (jacs.get('side') or {}).get('rms_px')
            pose_text = f"4/4 完成  RMS {f_rms:.2f} / {s_rms:.2f} px" if f_rms is not None and s_rms is not None else '4/4 完成'
        elif probe_step:
            pose_text = f"第 {probe_step}/4 步进行中"
        else:
            pose_text = '未开始'
        gap_str = f"当前 {gap_mm:.2f} mm" if gap_mm is not None else '—'
        if pred_gap is not None:
            gap_str += f"  (预测 {pred_gap:.2f})"
        verify_str = '—'
        if plc_final and p_final:
            diff_max = max(abs(a - b) for a, b in zip(plc_final, p_final))
            verify_str = f"已核对，最大轴差 {diff_max:.4f} mm"
        elif p_final:
            verify_str = '等待 PLC 130'
        p0_s = f"({p0[0]:.2f},{p0[1]:.2f},{p0[2]:.2f})" if p0 else '—'
        pf_s = f"({p_final[0]:.2f},{p_final[1]:.2f},{p_final[2]:.2f})" if p_final else '—'
        self.offset_align_grid.set({
            '姿态测量': pose_text,
            '对准 ΔX / ΔY': (f"第{align_iter}轮  {dxy[0]:+.4f}, {dxy[1]:+.4f} mm" if dxy else f"第{align_iter}轮" if align_iter else '—'),
            '安全间隙': gap_str,
            'P0 / P_final': f"{p0_s}  /  {pf_s}" if (p0 or p_final) else '—',
            '130 核对': verify_str,
        })

        existing = data.get('existing') or {}
        new_off = data.get('offset_xy')
        old_off = data.get('old_offset_xy')
        if new_off and old_off:
            cmp_text = f"({new_off[0]:+.3f},{new_off[1]:+.3f}) / ({old_off[0]:+.3f},{old_off[1]:+.3f})"
            diff_text = f"({new_off[0] - old_off[0]:+.4f}, {new_off[1] - old_off[1]:+.4f}) mm"
        elif new_off:
            cmp_text = f"({new_off[0]:+.4f}, {new_off[1]:+.4f}) mm"
            diff_text = '—'
        else:
            cmp_text = '—'
            diff_text = '—'
        warnings = []
        stale_flags = []
        tool_summaries = {}
        for i in (1, 2):
            rec = existing.get(f'tool{i}') or {}
            xy = rec.get('offset_xy_mm')
            cxy = rec.get('current_tools_xy')
            valid_xy = isinstance(xy, (list, tuple)) and len(xy) == 2 and all(type(value) in (int, float) for value in xy)
            xy_s = f"{xy[0]:+.3f},{xy[1]:+.3f}" if valid_xy else '未标'
            cxy_s = f"{cxy[0]:+.3f},{cxy[1]:+.3f}" if cxy else '—'
            tool_summaries[i] = f"off=({xy_s})  tools=({cxy_s})"
            if rec.get('chain_reason'):
                warnings.append(f"工具{i}：{rec['chain_reason']}")
            if rec.get('baseline_stale'):
                stale_flags.append(f'工具{i} 需重建基准')
        self.offset_compare_grid.set({
            '修正后 / 旧偏移': cmp_text,
            '差值 (新 - 旧)': diff_text,
            '工具1 档案': tool_summaries[1],
            '工具2 档案': tool_summaries[2],
            '基准状态': '；'.join(stale_flags) if stale_flags else '均有效',
        })
        if stale_flags:
            self.offset_warning.config(text='；'.join(stale_flags))
            self.offset_warning.grid()
        else:
            self.offset_warning.config(text='')
            self.offset_warning.grid_remove()
        if warnings:
            self.offset_caution.config(text='；'.join(warnings))
            self.offset_caution.grid()
        else:
            self.offset_caution.config(text='')
            self.offset_caution.grid_remove()

        cone_summary_widget = getattr(self, 'offset_cone_summary', None)
        cone_depth = data.get('cone_depth') or {}
        if cone_summary_widget is not None:
            if data.get('cone_depth_mode') or cone_depth:
                lines = ['【标定尖下针标定结果（仅记录不写生产）】']
                focus = cone_depth.get('focus') or {}
                z_cam = cone_depth.get('z_cone_cam_mm')
                if z_cam is not None:
                    sigma = focus.get('z_uncertainty_mm')
                    uncertainty = f" ± {sigma:.4f}" if sigma is not None else ''
                    lines.append(f"Z_cone_cam={z_cam:.4f}{uncertainty} mm（Tenengrad）")
                    erf_peak = focus.get('erf_z_peak')
                    if erf_peak is not None:
                        lines.append(f"ERF 峰 Z={erf_peak:.4f} mm（仅参考）")
                elif focus:
                    lines.append(f"清晰度扫描：搜峰 {focus.get('search_count', 0)} 点 · "
                                 f"中扫 {focus.get('medium_count', 0)} 点 · 细扫 {focus.get('fine_count', 0)} 点")
                exposure = focus.get('exposure_us')
                saturation = focus.get('saturated_fraction')
                if exposure is not None and saturation is not None:
                    lines.append(f"主相机扫描曝光 {exposure:g} µs · 起始 ROI 饱和 {saturation:.2%}")
                fit = cone_depth.get('approach_fit') or {}
                if fit.get('z_touch_mm') is not None:
                    lines.append(
                        f"Z_touch={fit['z_touch_mm']:.4f} mm "
                        f"(正 {fit['z_touch_front_mm']:.4f} / 侧 {fit['z_touch_side_mm']:.4f}, 差 {fit['view_diff_mm']:+.4f})"
                    )
                summary = cone_depth.get('summary') or {}
                if summary.get('available') and summary.get('points'):
                    pts = '  '.join(f"{pt['label']}:{pt['z_pick_mm']:.3f}" for pt in summary['points'])
                    lines.append(f"推算下针 Z (mm): {pts}")
                elif summary.get('reason'):
                    lines.append(f"160 汇总：{summary['reason']}")
                cone_summary_widget.config(text='\n'.join(lines))
                cone_summary_widget.grid()
            else:
                cone_summary_widget.config(text='')
                cone_summary_widget.grid_remove()
        if hasattr(self, 'tip_stale'):
            self.tip_stale.config(text='；'.join(w + '，需重建对刀基准后才能换针对刀' for w in stale_flags))
        if self.offset_dialog is not None:
            self.offset_dialog.destroy()
            self.offset_dialog = None

    def build_tip(self):
        self.tip.columnconfigure(0, weight=1, uniform='tipcols'); self.tip.columnconfigure(1, weight=1, uniform='tipcols')
        self.tip.rowconfigure(1, weight=6); self.tip.rowconfigure(2, weight=3)
        head = tk.Frame(self.tip, bg=WHITE); head.grid(row=0, column=0, columnspan=2, sticky='ew')
        self.tip_heading = tk.Label(head, text='等待 PLC 100/110', bg=COLORS['gray'], fg=WHITE, font=self.theme.large, padx=12)
        self.tip_heading.grid(row=0, column=0, padx=4, pady=4)
        self.tip_message = tk.Label(head, text='等待 PLC 100/110', bg=WHITE, fg=INK, font=self.theme.large, wraplength=850, justify='left')
        self.tip_plc_id = tk.Label(head, text='40905=—', bg=WHITE, fg=INK, font=self.theme.body)
        self.tip_plc_id.grid(row=0, column=1, padx=8)
        self.tip_message.grid(row=0, column=2, columnspan=3, padx=8, sticky='w')
        self.tip_buttons = {}
        for column, (text, name) in enumerate((('确认移动','tooltip_confirm_move'), ('确认对刀结果','tooltip_confirm_result'), ('识别不准，手动点击','tooltip_click'), ('放弃对刀','tooltip_abort'))):
            button = ttk.Button(head, text=text, style='OffsetPlace.TButton' if name in ('tooltip_confirm_move','tooltip_confirm_result') else 'TButton', command=lambda n=name:self.tip_command(n))
            button.grid(row=1, column=column, padx=3, pady=2, sticky='w'); self.tip_buttons[name] = button
        self.tip_pending = 0; self.tip_ack = 0
        self.tip_pictures, self.tip_readouts = {}, {}
        for column, (name, title) in enumerate((('front', '主相机'), ('side', '辅助相机'))):
            camera = self.card(self.tip, title + ' · 点击放大', 1, column)
            self.tip_pictures[name] = self.picture(camera, f'calib_{name}_latest')
            self.tip_readouts[name] = self.label(camera, '等待针尖')
            self.tip_readouts[name].grid(row=1, column=0, sticky='ew', pady=(5, 0))
        iterations = self.card(self.tip, '本次会话迭代', 2, 0)
        cols = ('轮次', '阶段', '主/辅针尖像素', '偏差 mm', 'Δxyz', '下发坐标', '点击', '确认时间')
        self.tiptable = self.table_widget(iterations, cols, (55, 55, 180, 295, 220, 225, 55, 105), stretch=('主/辅针尖像素', '偏差 mm', 'Δxyz', '下发坐标'))
        ttk.Style(self.root).configure('Tip.Treeview', font=self.theme.body)
        ttk.Style(self.root).configure('Tip.Treeview.Heading', font=self.theme.body)
        self.tiptable.configure(style='Tip.Treeview')
        tip_scroll = ttk.Scrollbar(iterations, orient='horizontal', command=lambda *args: self.tiptable.xview(*args))
        tip_scroll.grid(row=1, column=0, sticky='ew'); self.tiptable.configure(xscrollcommand=tip_scroll.set)
        result = self.card(self.tip, '本次计算与补偿', 2, 1)
        self.tip_details = tk.Label(result, text='等待 PLC 请求', bg=WHITE, fg=INK, anchor='nw', justify='left', font=self.theme.body, wraplength=620)
        self.tip_details.grid(row=0, column=0, sticky='nsew')

    def tip_command(self, name):
        self._send_page_command('tip', name)

    def build_depth(self):
        self.depth_pending = 0
        self.depth_ack = 0
        self._depth_zoom = None
        family = self.theme.body[0]
        mono = self.theme.mono[0]
        bold = 'bold' if len(self.theme.title) > 2 and self.theme.title[2] == 'bold' else 'normal'
        d_body = (family, 10)
        d_title = (family, 11, bold)
        d_small = (family, 9)
        d_mono = (mono, 10)
        d_mono_sm = (mono, 9)
        self._depth_fonts = {'body': d_body, 'title': d_title, 'small': d_small, 'mono': d_mono, 'mono_sm': d_mono_sm}
        try:
            style = ttk.Style(self.root)
            style.configure('Depth.TButton', font=d_body, padding=(6, 2))
            style.configure('Depth.Treeview', font=d_mono_sm, rowheight=21, background=WHITE,
                            fieldbackground=WHITE, foreground=INK, bordercolor=BORDER, borderwidth=1)
            style.configure('Depth.Treeview.Heading', font=d_small, background='#eaecf0', foreground=INK, relief='flat')
            style.map('Depth.Treeview', background=[('selected', '#dbeafe')], foreground=[('selected', INK)])
        except Exception:
            pass

        def depth_card(parent, title, row, column, **options):
            card = Card(parent, title, self.theme)
            card.grid(row=row, column=column, sticky='nsew', padx=2, pady=2, **options)
            title_lbl = getattr(card, 'title_label', None)
            if title_lbl is not None:
                title_lbl.configure(font=d_title)
                title_lbl.grid_configure(padx=6, pady=(2, 0))
            card.body.grid_configure(padx=6, pady=(1, 4))
            return card.body

        self.depth.columnconfigure(0, weight=68, uniform='depthcols')
        self.depth.columnconfigure(1, weight=32, uniform='depthcols')
        self.depth.rowconfigure(0, weight=0)
        self.depth.rowconfigure(1, weight=70, uniform='depthrows')
        self.depth.rowconfigure(2, weight=30, uniform='depthrows')

        head = depth_card(self.depth, '下针深度标定 · 料盘多点对焦测试', 0, 0, columnspan=2)
        head.columnconfigure(0, weight=1)

        bar = tk.Frame(head, bg=WHITE)
        bar.grid(row=0, column=0, sticky='ew')
        bar.columnconfigure(6, weight=1)
        self.depth_stage = tk.Label(bar, text='阶段：空闲（等待 PLC 160）', bg='#eef2f6', fg=INK,
                                    font=d_title, padx=8, pady=2)
        self.depth_stage.grid(row=0, column=0, sticky='w', padx=(0, 6))
        self.depth_target = tk.Label(bar, text='靶点：—', bg='#eef2f6', fg=INK, font=d_mono, padx=7, pady=2)
        self.depth_target.grid(row=0, column=1, sticky='w', padx=(0, 6))
        self.depth_z = tk.Label(bar, text='PLC Z：— mm', bg='#eef2f6', fg=INK, font=d_mono, padx=7, pady=2)
        self.depth_z.grid(row=0, column=2, sticky='w', padx=(0, 6))
        self.depth_dof = tk.Label(bar, text='景深：—（FWHM —）', bg='#eef2f6', fg=INK, font=d_mono, padx=7, pady=2)
        self.depth_dof.grid(row=0, column=3, sticky='w', padx=(0, 8))
        self.depth_metric = tk.Label(bar, text='指标：tenengrad · gauss', bg=WHITE, fg=MUTED, font=d_small)
        self.depth_metric.grid(row=0, column=4, sticky='w', padx=(0, 8))
        self.depth_fine_info = tk.Label(bar, text='细扫：等待粗扫完成后确定', bg='#eef2f6', fg=INK,
                                        font=d_mono_sm, padx=6, pady=2)
        self.depth_fine_info.grid(row=0, column=5, sticky='w')
        self.depth_abort = ttk.Button(bar, text='放弃本次标定', style='Depth.TButton',
                                      command=lambda: self.depth_command('depthcal_abort'))
        self.depth_abort.grid(row=0, column=7, sticky='e', padx=2)

        expbar = tk.Frame(head, bg=WHITE)
        expbar.grid(row=1, column=0, sticky='ew', pady=(2, 0))
        expbar.columnconfigure(7, weight=1)
        tk.Label(expbar, text='曝光：', bg=WHITE, fg=MUTED, font=d_body).grid(row=0, column=0, sticky='w')
        self.depth_exp_mode = 'auto'
        self.depth_exp_user_dirty = False
        self._depth_exp_synced = None
        self.depth_exp_auto_btn = tk.Button(
            expbar, text='◉ 自动', command=lambda: self.select_depth_exposure_mode('auto'),
            bg='#dbeafe', fg='#1d4ed8', font=d_body, bd=1, relief='sunken', padx=6, pady=0,
        )
        self.depth_exp_auto_btn.grid(row=0, column=1, sticky='w', padx=(2, 3))
        self.depth_exp_manual_btn = tk.Button(
            expbar, text='○ 手动', command=lambda: self.select_depth_exposure_mode('manual'),
            bg='#f8fafc', fg=INK, font=d_body, bd=1, relief='raised', padx=6, pady=0,
        )
        self.depth_exp_manual_btn.grid(row=0, column=2, sticky='w', padx=(0, 6))
        tk.Label(expbar, text='手动(µs):', bg=WHITE, fg=MUTED, font=d_body).grid(row=0, column=3, sticky='w')
        self.depth_exp_entry = ttk.Entry(expbar, width=8, font=d_mono)
        self.depth_exp_entry.grid(row=0, column=4, sticky='w', padx=(3, 3))
        self.depth_exp_apply = ttk.Button(expbar, text='应用', style='Depth.TButton', command=self.apply_depth_exposure)
        self.depth_exp_apply.grid(row=0, column=5, sticky='w', padx=(0, 8))
        self.depth_exp_live = tk.Label(
            expbar, text='当前曝光：— µs  |  ROI 均值 — / p99 —',
            bg='#eef2f6', fg=INK, font=d_mono, padx=7, pady=1,
        )
        self.depth_exp_live.grid(row=0, column=6, sticky='w', padx=(0, 8))
        self.depth_exp_status = tk.Label(expbar, text='', bg=WHITE, fg=MUTED, font=d_body, anchor='w')
        self.depth_exp_status.grid(row=0, column=7, sticky='ew')
        self.depth_surface = tk.Label(
            expbar, text='测量面：自动检测（菲林 / ChArUco）',
            bg='#eef2f6', fg=INK, font=d_mono_sm, padx=7, pady=1,
        )
        self.depth_surface.grid(row=0, column=8, sticky='e', padx=(8, 4))
        self.depth_board_pose = tk.Label(
            expbar, text='',
            bg='#eef2f6', fg='#1d4ed8', font=d_mono_sm, padx=7, pady=1,
        )
        self.depth_board_pose.grid(row=0, column=9, sticky='e')
        self.depth_board_pose.grid_remove()

        self.depth_message = tk.Label(head, text='等待 PLC 160 发起料盘多点对焦测试', bg=WHITE, fg=INK,
                                      font=d_body, anchor='w', justify='left', wraplength=1800)
        self.depth_message.grid(row=2, column=0, sticky='ew', pady=(2, 1))
        self.depth_failure_detail = tk.Label(head, text='', bg='#fff1f0', fg=COLORS['red'],
                                             font=d_small, anchor='w', justify='left', padx=6, pady=2, wraplength=1800)
        self.depth_failure_detail.grid(row=3, column=0, sticky='ew', pady=(0, 1))
        self.depth_failure_detail.grid_remove()
        self.depth_notice = tk.Label(head, text='', bg='#fff7ed', fg=COLORS['yellow'],
                                     font=d_small, anchor='w', justify='left', padx=6, pady=2, wraplength=1800)
        self.depth_notice.grid(row=4, column=0, sticky='ew', pady=(0, 1))
        self.depth_notice.grid_remove()

        sum_row = tk.Frame(head, bg=WHITE)
        sum_row.grid(row=5, column=0, sticky='ew', pady=(1, 0))
        sum_row.columnconfigure(0, weight=3)
        sum_row.columnconfigure(1, weight=2)
        self.depth_feasibility = tk.Label(sum_row, text='可行性结论：等待测点完成后评估（总误差预算 0.05mm，对焦环节约 0.02mm）',
                                          bg='#f8fafc', fg=MUTED, font=(family, 10, bold),
                                          anchor='w', justify='left', padx=6, pady=2, wraplength=1100)
        self.depth_feasibility.grid(row=0, column=0, sticky='ew', padx=(0, 4))
        self.depth_dof_summary = tk.Label(sum_row, text='全盘景深（dof_ratio=0.80）：等待测点完成后汇总',
                                          bg='#f8fafc', fg=MUTED, font=(family, 9, bold),
                                          anchor='w', justify='left', padx=6, pady=2, wraplength=720)
        self.depth_dof_summary.grid(row=0, column=1, sticky='ew')

        curves_body = depth_card(self.depth, '清晰度曲线（粗扫灰线 · 细扫彩线 · 竖线=峰位 · 浅蓝=DOF 区间）', 1, 0)
        curves_body.grid_propagate(False)
        self.depth_curves = tk.Canvas(curves_body, bg=WHITE, highlightthickness=0)
        self.depth_curves.grid(row=0, column=0, sticky='nsew')

        roi_body = depth_card(self.depth, 'ROI 实时图 · 点击放大（支持切看整幅居中图）', 1, 1)
        roi_body.grid_propagate(False)
        self.depth_roi_zoom_btn = ttk.Button(roi_body.master, text='放大查看', style='Depth.TButton',
                                             command=self.open_depth_zoom)
        self.depth_roi_zoom_btn.grid(row=0, column=0, sticky='e', padx=(0, 6), pady=(1, 0))
        roi_stage = self.depth_roi_stage = tk.Frame(roi_body, bg='#eef1f5')
        roi_stage.grid(row=0, column=0)
        roi_stage.grid_propagate(False)
        roi_stage.rowconfigure(0, weight=1)
        roi_stage.columnconfigure(0, weight=1)
        self.depth_roi_pic = self.picture(roi_stage, 'depthcal_roi')
        self.depth_roi_pic.configure(font=d_body)
        self.depth_roi_pic.on_enlarge = self.open_depth_zoom
        roi_size_cache = [0]

        def resize_depth_roi(event):
            side = max(1, min(event.width, event.height) - 2)
            if abs(side - roi_size_cache[0]) >= 2:
                roi_size_cache[0] = side
                roi_stage.configure(width=side, height=side)

        roi_body.bind('<Configure>', resize_depth_roi)

        table_body = depth_card(self.depth, '各测点对焦重复性结果', 2, 0)
        table_body.columnconfigure(0, weight=1)
        table_body.rowconfigure(0, weight=0)
        table_body.rowconfigure(1, weight=1)
        table_sum = tk.Frame(table_body, bg=WHITE)
        table_sum.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 2))
        table_sum.columnconfigure(0, weight=1)
        table_sum.columnconfigure(1, weight=1)
        self.depth_arrival_summary = tk.Label(
            table_sum, text='到位：等待测点到位数据（详见 arrivals.csv）',
            bg='#f8fafc', fg=MUTED, font=(family, 9, bold),
            anchor='w', justify='left', padx=6, pady=2, wraplength=620,
        )
        self.depth_arrival_summary.grid(row=0, column=0, sticky='ew', padx=(0, 4))
        self.depth_skip_summary = tk.Label(
            table_sum, text='跳过/补测：无失败点',
            bg='#f8fafc', fg='#475467', font=(family, 9, bold),
            anchor='w', justify='left', padx=6, pady=2, wraplength=620,
        )
        self.depth_skip_summary.grid(row=0, column=1, sticky='ew')
        cols = ('靶点', '模组 XY (mm)', '细扫1 Z', '细扫2 Z', '细扫3 Z', '均值 Z_peak', '极差', '标准差', 'FWHM', 'DOF 均值', 'DOF 极差', 'R²', '到位超差')
        widths = (108, 108, 70, 70, 70, 78, 54, 54, 50, 80, 58, 52, 160)
        self.depth_table = self.table_widget(
            table_body, cols, widths, stretch=cols, height=6,
            anchor='center', heading_anchor='center',
        )
        try:
            self.depth_table.configure(style='Depth.Treeview')
        except Exception:
            pass
        self.depth_table.grid(row=1, column=0, sticky='nsew')
        self.depth_table.tag_configure('arrival_warn', background='#fef3c7', foreground='#916300')
        self.depth_table.tag_configure('point_failed', background='#fee2e2', foreground='#b42318')
        depth_scroll = ttk.Scrollbar(table_body, orient='vertical', command=self.depth_table.yview)
        depth_scroll.grid(row=1, column=1, sticky='ns')
        self.depth_table.configure(yscrollcommand=depth_scroll.set)

        plane_body = depth_card(self.depth, '平面拟合结果', 2, 1)
        self.depth_plane_grid = KeyValueGrid(
            plane_body,
            ('测量面 / 板面', '平面方程', '最大 |残差| / 倾斜', '加测判定', '各点残差 (mm)'),
            self.theme,
        )
        self.depth_plane_grid.grid(row=0, column=0, sticky='nsew')
        for idx, widget in enumerate(getattr(self.depth_plane_grid, 'winfo_children', lambda: ())()):
            widget.configure(font=d_mono_sm if idx % 2 else d_small, pady=1)
            widget.grid_configure(pady=1)

    def _depth_zoom_source(self, mode):
        """解析放大窗口要显示的图片源路径、内存图回退与状态键。"""
        data = (getattr(self, '_last_main', None) or {}).get('depthcal') or {}
        plc_init_at = self._image_cutoff_at()
        if mode == 'center':
            candidates = []
            raw_path = data.get('center_image_path')
            if isinstance(raw_path, str) and raw_path:
                candidates.append(Path(raw_path))
            candidates.append(live_image_file(self.directory, 'depthcal_center'))
            for path in candidates:
                try:
                    st = path.stat()
                    stamp = st.st_mtime_ns
                    mtime_s = st.st_mtime
                except OSError:
                    continue
                if (not self.started_at_ns or stamp >= self.started_at_ns) and image_is_current(mtime_s, plc_init_at):
                    return path, stamp, None
            return None, None, None

        roi_path = getattr(self.depth_roi_pic, 'path', live_image_file(self.directory, 'depthcal_roi'))
        try:
            st = roi_path.stat()
            stamp = st.st_mtime_ns
            mtime_s = st.st_mtime
        except OSError:
            stamp = None
            mtime_s = None
        if stamp is not None and (not self.started_at_ns or stamp >= self.started_at_ns) and image_is_current(mtime_s, plc_init_at):
            return roi_path, stamp, None
        mem_img = getattr(self.depth_roi_pic, 'image', None)
        if mem_img is not None:
            return None, id(mem_img), mem_img
        return None, None, None

    def set_depth_zoom_mode(self, mode):
        state = getattr(self, '_depth_zoom', None)
        if not state or mode not in ('roi', 'center'):
            return
        state['mode'] = mode
        state['sig'] = None
        roi_on = mode == 'roi'
        state['roi_btn'].config(
            bg='#dbeafe' if roi_on else '#f8fafc',
            fg='#1d4ed8' if roi_on else INK,
            relief='sunken' if roi_on else 'raised',
        )
        state['center_btn'].config(
            bg='#f8fafc' if roi_on else '#dbeafe',
            fg=INK if roi_on else '#1d4ed8',
            relief='raised' if roi_on else 'sunken',
        )
        self._refresh_depth_zoom(reschedule=False)

    def _refresh_depth_zoom(self, reschedule=True):
        state = getattr(self, '_depth_zoom', None)
        if not state:
            return
        top = state['top']
        exists = getattr(top, 'winfo_exists', lambda: not getattr(top, 'destroyed', False))
        try:
            if not exists():
                self._depth_zoom = None
                return
        except Exception:
            self._depth_zoom = None
            return

        mode = state['mode']
        data = (getattr(self, '_last_main', None) or {}).get('depthcal') or {}
        path, stamp, mem_img = self._depth_zoom_source(mode)
        canvas = state['canvas']
        try:
            cw = max(200, int(canvas.winfo_width()))
            ch = max(200, int(canvas.winfo_height()))
        except Exception:
            cw, ch = 800, 680
        if cw <= 10 or ch <= 10:
            cw, ch = 800, 680

        if stamp != state.get('img_sig'):
            pil_img = None
            if mem_img is not None:
                pil_img = mem_img.copy()
            elif path is not None:
                try:
                    with Image.open(path) as src:
                        pil_img = src.copy()
                except Exception:
                    pil_img = None
            state['img_sig'] = stamp
            state['pil_image'] = pil_img
            state['draw_sig'] = None

        pil_img = state.get('pil_image')
        draw_sig = (state.get('img_sig'), cw, ch, mode)
        if draw_sig != state.get('draw_sig'):
            state['draw_sig'] = draw_sig
            canvas.delete('all')
            if pil_img is not None:
                iw, ih = pil_img.size
                scale = min((cw - 16) / max(1, iw), (ch - 16) / max(1, ih))
                nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
                resized = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
                try:
                    photo = ImageTk.PhotoImage(resized, master=top)
                except TypeError:
                    photo = ImageTk.PhotoImage(resized)
                canvas.create_image(cw / 2, ch / 2, image=photo, anchor='center')
                canvas.image = photo
                dim_txt = f'{iw}×{ih}'
            else:
                canvas.image = None
                if self._image_cutoff_at() is not None:
                    msg = WAITING_IMAGE_TEXT
                else:
                    msg = '暂无最近一次整幅居中图，等待测点居中采图…' if mode == 'center' else '暂无 ROI 图像，等待采图…'
                canvas.create_text(cw / 2, ch / 2, text=msg, fill='#cbd5e1', font=self._depth_fonts['body'])
                dim_txt = '—'

            lbl = data.get('label') or '—'
            pos = depthcal_point_position(lbl, data)
            lbl_full = f'{lbl}({pos})' if pos else lbl
            z_val = data.get('z')
            z_txt = f'{z_val:.3f}mm' if isinstance(z_val, (int, float)) else '—'
            exp_txt = depthcal_exposure_display(data).replace('当前曝光：', '曝光 ').replace('  |  ', ' | ')
            mode_name = '最新 ROI' if mode == 'roi' else '整幅居中图'
            state['info'].config(text=f'{mode_name}({dim_txt}) | {lbl_full} Z={z_txt} | {exp_txt}')

        if reschedule:
            state['after_id'] = top.after(150, self._refresh_depth_zoom)

    def open_depth_zoom(self, _event=None):
        """打开可实时刷新的深度标定放大窗口，支持在最新 ROI 与最近整幅居中图之间切换。"""
        existing = getattr(self, '_depth_zoom', None)
        if existing is not None:
            top = existing['top']
            exists = getattr(top, 'winfo_exists', lambda: not getattr(top, 'destroyed', False))
            try:
                if exists():
                    top.lift()
                    top.focus_force()
                    self._refresh_depth_zoom(reschedule=False)
                    return top
            except Exception:
                pass
            self._depth_zoom = None

        top = tk.Toplevel(self.root)
        modal_window(top, self.root)
        top.title('下针深度标定 · ROI 与整幅居中图放大')
        try:
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            ww, wh = min(1060, max(680, sw - 120)), min(820, max(540, sh - 120))
            px, py = max(0, (sw - ww) // 2), max(0, (sh - wh) // 2)
            top.geometry(f'{ww}x{wh}+{px}+{py}')
        except Exception:
            pass
        top.rowconfigure(1, weight=1)
        top.columnconfigure(0, weight=1)

        toolbar = tk.Frame(top, bg=WHITE)
        toolbar.grid(row=0, column=0, sticky='ew', padx=6, pady=4)
        toolbar.columnconfigure(2, weight=1)
        fonts = getattr(self, '_depth_fonts', {'body': self.theme.body, 'mono': self.theme.mono})
        roi_btn = tk.Button(toolbar, text='最新 ROI', font=fonts['body'], bd=1, padx=8, pady=2,
                            bg='#dbeafe', fg='#1d4ed8', relief='sunken',
                            command=lambda: self.set_depth_zoom_mode('roi'))
        roi_btn.grid(row=0, column=0, padx=(0, 4))
        center_btn = tk.Button(toolbar, text='最近整幅居中图', font=fonts['body'], bd=1, padx=8, pady=2,
                               bg='#f8fafc', fg=INK, relief='raised',
                               command=lambda: self.set_depth_zoom_mode('center'))
        center_btn.grid(row=0, column=1, padx=(0, 10))
        info = tk.Label(toolbar, text='', bg=WHITE, fg=INK, font=fonts['mono'], anchor='w')
        info.grid(row=0, column=2, sticky='ew')
        close_btn = ttk.Button(toolbar, text='关闭', style='Depth.TButton', command=top.destroy)
        close_btn.grid(row=0, column=3, padx=(8, 0))

        canvas = tk.Canvas(top, width=860, height=700, bg='#1e293b', highlightthickness=0)
        canvas.grid(row=1, column=0, sticky='nsew')

        self._depth_zoom = {
            'top': top, 'canvas': canvas, 'info': info,
            'roi_btn': roi_btn, 'center_btn': center_btn,
            'mode': 'roi', 'img_sig': None, 'draw_sig': None, 'pil_image': None, 'after_id': None,
        }

        def on_close(_event=None):
            st = getattr(self, '_depth_zoom', None)
            if st and st.get('top') is top:
                aid = st.get('after_id')
                if aid is not None and hasattr(top, 'after_cancel'):
                    try:
                        top.after_cancel(aid)
                    except Exception:
                        pass
                self._depth_zoom = None

        top.protocol('WM_DELETE_WINDOW', lambda: (on_close(), top.destroy()))
        canvas.bind('<Configure>', lambda _e: self._refresh_depth_zoom(reschedule=False))
        self._refresh_depth_zoom(reschedule=True)
        return top

    def depth_command(self, name, params=None):
        return self._send_page_command('depth', name, params)

    def select_depth_exposure_mode(self, mode, *, user=True):
        if mode not in ('auto', 'manual'):
            return
        self.depth_exp_mode = mode
        if user:
            self.depth_exp_user_dirty = True
        auto_on = mode == 'auto'
        self.depth_exp_auto_btn.config(
            text='◉ 自动' if auto_on else '○ 自动',
            bg='#dbeafe' if auto_on else '#f8fafc',
            fg='#1d4ed8' if auto_on else INK,
            relief='sunken' if auto_on else 'raised',
        )
        self.depth_exp_manual_btn.config(
            text='○ 手动' if auto_on else '◉ 手动',
            bg='#f8fafc' if auto_on else '#dbeafe',
            fg=INK if auto_on else '#1d4ed8',
            relief='raised' if auto_on else 'sunken',
        )

    def apply_depth_exposure(self):
        raw = self.depth_exp_entry.get().strip() if hasattr(self.depth_exp_entry, 'get') else ''
        try:
            mode, manual_val = validate_depthcal_exposure(self.depth_exp_mode, raw or None)
        except ValueError as exc:
            self.depth_exp_status.config(text=str(exc), fg=COLORS['red'])
            return None
        self.depth_exp_user_dirty = False
        self.depth_exp_status.config(text='正在应用曝光设置…', fg=INK)
        return self.depth_command('depthcal_exposure', {'mode': mode, 'manual_exposure_us': manual_val})

    def update_depthcal(self, main):
        data = main.get('depthcal') or {}
        phase = data.get('phase') or 'idle'
        self.depth_ack = main.get('command_seq', 0)
        self._check_page_command('depth', self.depth_ack)

        stage_text, stage_bg, stage_fg = depthcal_stage_info(data)
        self.depth_stage.config(text=stage_text, bg=stage_bg, fg=stage_fg)

        label = data.get('label')
        pos = depthcal_point_position(label, data) if label else ''
        point = data.get('point')
        total = data.get('total')
        label_disp = f'{label}({pos})' if (label and pos) else (label or '—')
        target_text = f"靶点：{label_disp}" + (f" ({point}/{total})" if point and total else '')
        self.depth_target.config(text=target_text)

        self.depth_surface.config(text=depthcal_surface_text(data))
        board_fit_txt = depthcal_board_fit_text(data)
        if board_fit_txt:
            self.depth_board_pose.config(text=board_fit_txt)
            self.depth_board_pose.grid()
        else:
            self.depth_board_pose.config(text='')
            self.depth_board_pose.grid_remove()

        z_val = data.get('z')
        self.depth_z.config(text=f"PLC Z：{z_val:.4f} mm" if isinstance(z_val, (int, float)) else 'PLC Z：— mm')
        self.depth_dof.config(text=depthcal_latest_dof_text(data))

        metric = data.get('metric') or 'tenengrad'
        method = data.get('method') or 'gauss'
        ratio = float(data.get('dof_ratio') or 0.8)
        self.depth_metric.config(text=f'指标：{metric} · {method} · dof_ratio={ratio:.2f}')
        fine_text, fine_notice = depthcal_fine_plan_text(data)
        self.depth_fine_info.config(text=fine_text)

        active = phase in ('center', 'exposure', 'coarse_up', 'coarse_overshoot', 'coarse', 'overshoot', 'fine', 'peak', 'plane') and not self.depth_pending and not data.get('abort_requested')
        self.depth_abort.config(state='normal' if active else 'disabled')

        exp_mode = data.get('exposure_mode') or 'auto'
        manual_us = data.get('manual_exposure_us')
        if not self.depth_exp_user_dirty and (exp_mode, manual_us) != self._depth_exp_synced:
            self._depth_exp_synced = (exp_mode, manual_us)
            self.select_depth_exposure_mode(exp_mode, user=False)
            if isinstance(manual_us, (int, float)):
                self.depth_exp_entry.delete(0, 'end')
                self.depth_exp_entry.insert(0, f'{float(manual_us):g}')
        self.depth_exp_live.config(text=depthcal_exposure_display(data))
        exp_err = data.get('exposure_error') or ''
        exp_warn = data.get('exposure_warning') or ''
        exp_msg = data.get('exposure_command_message') or ''
        if exp_err:
            self.depth_exp_status.config(text=exp_err, fg=COLORS['red'])
        elif exp_warn:
            self.depth_exp_status.config(text=exp_warn, fg=COLORS['yellow'])
        elif exp_msg:
            self.depth_exp_status.config(text=exp_msg, fg=COLORS['green'])
        elif not self.depth_pending:
            self.depth_exp_status.config(text='', fg=MUTED)

        default_msg = {
            'idle': '等待 PLC 160 发起料盘多点对焦测试',
            'done': '料盘多点对焦测试完成（已回 161）',
        }.get(phase, stage_text.replace('阶段：', ''))
        msg = getattr(self, 'depth_command_message', '') or ('上一条命令处理中' if self.depth_pending else data.get('message')) or default_msg
        if phase == 'done' and data.get('feasibility'):
            msg = '料盘多点对焦测试完成（已回 161）'
        msg_fg = COLORS['red'] if getattr(self, 'depth_command_message', '') or phase == 'failed' else COLORS['green'] if phase == 'done' else INK
        self.depth_message.config(text=msg, fg=msg_fg)

        if phase == 'failed' and any(data.get(k) for k in ('reason_code', 'what', 'where', 'hint')):
            lines = [f"错误码：{data.get('reason_code') or 'DEPTH-FAILED'}    位置：{data.get('where') or '下针深度标定'}"]
            lines.append(f"现象：{data.get('what') or data.get('message') or '—'}")
            lines.append(f"建议：{data.get('hint') or '检查菲林、相机和 PLC 实时坐标。'}")
            self.depth_failure_detail.config(text='\n'.join(lines))
            self.depth_failure_detail.grid()
        else:
            self.depth_failure_detail.config(text='')
            self.depth_failure_detail.grid_remove()

        notices = [n for n in (fine_notice, exp_warn) if n]
        if notices:
            self.depth_notice.config(text='提示：' + '；'.join(notices))
            self.depth_notice.grid()
        else:
            self.depth_notice.config(text='')
            self.depth_notice.grid_remove()

        feas_text, feas_bg, feas_fg = depthcal_feasibility_text(data)
        self.depth_feasibility.config(text=feas_text, bg=feas_bg, fg=feas_fg)
        dof_sum_text, dof_sum_bg, dof_sum_fg = depthcal_dof_summary_text(data)
        self.depth_dof_summary.config(text=dof_sum_text, bg=dof_sum_bg, fg=dof_sum_fg)
        arr_text, arr_bg, arr_fg = depthcal_arrival_summary_text(data)
        self.depth_arrival_summary.config(text=arr_text, bg=arr_bg, fg=arr_fg)
        skip_text, skip_bg, skip_fg = depthcal_skip_summary_text(data)
        self.depth_skip_summary.config(text=skip_text, bg=skip_bg, fg=skip_fg)

        plane = data.get('plane') or {}
        initial_plane = data.get('initial_plane') or {}
        surface_label = depthcal_surface_text(data).replace('测量面：', '')
        plane_note = plane.get('plane_note')
        surface_plane_text = f'{surface_label} · {plane_note}' if plane_note else surface_label
        if plane and 'a' in plane:
            eq_text = f"z = {plane['a']:+.5f}x {plane['b']:+.5f}y {plane['c']:+.4f}"
            res_tilt = f"{plane.get('max_residual', 0):.4f} mm  /  倾斜 {plane.get('tilt_mm_per_100mm', 0):.4f} mm/100mm"
            if plane.get('after_extra') and initial_plane:
                extra_text = f"{plane['after_extra']}（{initial_plane.get('max_residual', 0):.4f} → {plane.get('max_residual', 0):.4f} mm）"
            else:
                extra_text = '未触发加测（≤ 0.02 mm）'
            residuals = plane.get('residuals') or {}
            res_text = '  '.join(f'{k}:{v:+.4f}' for k, v in residuals.items()) or '—'
        else:
            eq_text = res_tilt = extra_text = res_text = '—'
        self.depth_plane_grid.set({
            '测量面 / 板面': surface_plane_text,
            '平面方程': eq_text,
            '最大 |残差| / 倾斜': res_tilt,
            '加测判定': extra_text,
            '各点残差 (mm)': res_text,
        })

        results = data.get('results') or []
        failed_points = data.get('failed_points') or []
        table_key = json.dumps([results, failed_points], ensure_ascii=False, default=str)
        if table_key != self.cache.get('depth_table'):
            self.cache['depth_table'] = table_key
            self.depth_table.delete(*self.depth_table.get_children())
            for item in results:
                xy = item.get('xy') or []
                xy_text = f'({xy[0]:.2f}, {xy[1]:.2f})' if len(xy) >= 2 else '—'
                fits = item.get('fits') or []
                p_vals = []
                for i in range(3):
                    if i < len(fits):
                        if fits[i].get('failed'):
                            p_vals.append('失败')
                        elif isinstance(fits[i].get('z_peak'), (int, float)):
                            suffix = '(点不足)' if fits[i].get('quality_ok') is False else ''
                            p_vals.append(f"{fits[i]['z_peak']:.4f}{suffix}")
                        else:
                            p_vals.append('—')
                    else:
                        p_vals.append('—')
                if len(fits) > 3:
                    p_vals[2] += f' (+{len(fits) - 3})'
                fwhms = [f['fwhm'] for f in fits if not f.get('failed') and isinstance(f.get('fwhm'), (int, float))]
                r2s = [f['r2'] for f in fits if not f.get('failed') and isinstance(f.get('r2'), (int, float))]
                z_mean = item.get('z_peak')
                z_rng = item.get('range')
                z_std = item.get('std')
                dof_mean = item.get('dof_mm')
                dof_rng = item.get('dof_range_mm')
                dof_uncov = int(item.get('dof_uncovered') or 0)
                if isinstance(dof_mean, (int, float)):
                    dof_mean_txt = f'{dof_mean:.3f}' + (f' ({dof_uncov}未覆盖)' if dof_uncov else '')
                elif dof_uncov > 0 or [f for f in fits if not f.get('failed')]:
                    dof_mean_txt = '未覆盖'
                else:
                    dof_mean_txt = '—'
                dof_rng_txt = f'{dof_rng:.4f}' if isinstance(dof_rng, (int, float)) else '—'
                arr_cell, arr_warn = depthcal_point_arrival_text(item)
                raw_lbl = item.get('label') or '—'
                pos_name = depthcal_point_position(raw_lbl, data, item)
                lbl_text = f'{raw_lbl}({pos_name})' if pos_name else raw_lbl
                if item.get('retest_of'):
                    lbl_text = f"{lbl_text}(补测 {item['retest_of']})"
                self.depth_table.insert('', 'end', values=(
                    lbl_text,
                    xy_text,
                    *p_vals,
                    f'{z_mean:.4f}' if isinstance(z_mean, (int, float)) else '—',
                    f'{z_rng:.4f}' if isinstance(z_rng, (int, float)) else '—',
                    f'{z_std:.4f}' if isinstance(z_std, (int, float)) else '—',
                    f'{sum(fwhms)/len(fwhms):.3f}' if fwhms else '—',
                    dof_mean_txt,
                    dof_rng_txt,
                    f'{sum(r2s)/len(r2s):.4f}' if r2s else '—',
                    arr_cell,
                ), tags=('arrival_warn',) if arr_warn else ())
            for fp in failed_points:
                xy = fp.get('xy') or []
                xy_text = f'({xy[0]:.2f}, {xy[1]:.2f})' if len(xy) >= 2 else '—'
                raw_fp_lbl = fp.get('label') or '—'
                fp_pos = depthcal_point_position(raw_fp_lbl, data, fp)
                fp_disp = f'{raw_fp_lbl}({fp_pos})' if fp_pos else raw_fp_lbl
                lbl_text = f"{fp_disp}(失败)"
                if fp.get('retest_of'):
                    lbl_text = f"{fp_disp}(补测 {fp['retest_of']} 失败)"
                retest_lbl = fp.get('retest_label')
                if retest_lbl and fp.get('retest_status') == 'success':
                    action_txt = f'由{retest_lbl}补测'
                elif retest_lbl and fp.get('retest_status') == 'failed':
                    action_txt = f'补测{retest_lbl}失败'
                else:
                    action_txt = '已跳过'
                arr_cell, _ = depthcal_point_arrival_text(fp)
                reason_short = str(fp.get('error_code') or 'FAILED')
                self.depth_table.insert('', 'end', values=(
                    lbl_text, xy_text, reason_short, action_txt, '—',
                    '失败', '—', '—', '—', '—', '—', '—', arr_cell,
                ), tags=('point_failed',))

        self.draw_depthcal_curves(data)
        if getattr(self, '_depth_zoom', None) is not None:
            self._refresh_depth_zoom(reschedule=False)

    def draw_depthcal_curves(self, data):
        c = self.depth_curves
        w = max(240, c.winfo_width())
        h = max(160, c.winfo_height())
        curves = data.get('curves') or {}
        plan = list(data.get('plan') or [])
        for lbl in curves:
            if lbl not in plan:
                plan.append(lbl)
        results_by_label = {r.get('label'): r for r in (data.get('results') or []) if r.get('label')}
        failed_by_label = {fp.get('label'): fp for fp in (data.get('failed_points') or []) if fp.get('label')}
        current_label = data.get('label')
        dof_ratio = float(data.get('dof_ratio') or 0.8)
        current_fits = data.get('current_fits') or []
        key = (json.dumps([curves, plan, current_label, data.get('results'), data.get('failed_points'), current_fits, dof_ratio],
                          ensure_ascii=False, default=str), w, h)
        if self.cache.get('depth_curves') == key:
            return
        self.cache['depth_curves'] = key
        c.delete('all')

        # 顶部图例
        legend_items = [('粗扫(灰)', '#98a2b3', ()), ('细扫1', '#2563eb', ()), ('细扫2', '#168448', ()),
                        ('细扫3', '#d97706', ()), ('明显模糊', '#9333ea', ()),
                        ('峰位(竖线)', '#b42318', (4, 2)), (f'DOF({dof_ratio:.0%})', '#0284c7', (3, 2))]
        lx = 12
        for text, color, dash in legend_items:
            c.create_line(lx, 12, lx + 14, 12, fill=color, width=2, dash=dash)
            c.create_text(lx + 18, 12, text=text, anchor='w', fill=INK, font=(self.theme.body[0], 9))
            lx += 78 if '粗扫' in text else 84 if '模糊' in text else 88 if '竖线' in text else 86 if 'DOF' in text else 60

        if not plan:
            c.create_text(w / 2, h / 2, text='暂无清晰度扫描曲线，等待 PLC 160 发起测试',
                          fill=MUTED, font=self.theme.body)
            return

        pass_colors = {'1': '#2563eb', '2': '#168448', '3': '#d97706', '4': '#7c3aed', '5': '#0891b2'}
        for label, (x0, y0, x1, y1) in depthcal_subplot_layout(plan, w, h):
            is_current = (label == current_label) and data.get('phase') not in ('idle', 'done', 'failed')
            fp = failed_by_label.get(label)
            res = results_by_label.get(label)
            border = '#b42318' if fp and not res else '#2563eb' if is_current else BORDER
            c.create_rectangle(x0, y0, x1, y1, outline=border, width=2 if (is_current or (fp and not res)) else 1,
                               fill='#fff5f5' if (fp and not res) else '#fcfcfd')
            title = f'{label}'
            if res and res.get('retest_of'):
                title += f"(补测 {res['retest_of']})"
            if fp and not res:
                title += f" 失败({fp.get('error_code') or ''})"
            elif res and isinstance(res.get('z_peak'), (int, float)):
                dof_part = (f" DOF={res['dof_mm']:.2f}" if isinstance(res.get('dof_mm'), (int, float))
                            else ' DOF=未覆盖')
                title += f" 峰={res['z_peak']:.4f} Δ={res.get('range', 0):.4f}{dof_part}"
            elif is_current:
                title += '  (扫描中)'
            title_color = '#b42318' if (fp and not res) else '#1d4ed8' if is_current else INK
            c.create_text(x0 + 8, y0 + 5, text=title, anchor='nw',
                          fill=title_color, font=(self.theme.body[0], 9, 'bold'))

            series = curves.get(label) or {}
            all_pts = [pt for pts in series.values() for pt in pts if len(pt) >= 2]
            if not all_pts:
                c.create_text((x0 + x1) / 2, (y0 + y1) / 2 + 6, text='等待扫描', fill=MUTED, font=(self.theme.body[0], 9))
                continue

            px0, py0, px1, py1 = x0 + 36, y0 + 24, x1 - 10, y1 - 20
            if px1 <= px0 + 10 or py1 <= py0 + 10:
                continue
            zs = [pt[0] for pt in all_pts]
            ys = [pt[1] for pt in all_pts]
            z_lo, z_hi = min(zs), max(zs)
            if z_hi - z_lo < 1e-6:
                z_lo -= 0.1
                z_hi += 0.1
            y_lo, y_hi = 0.0, max(max(ys) * 1.08, 1e-9)

            def to_px(zv, yv):
                sx = px0 + (px1 - px0) * (zv - z_lo) / (z_hi - z_lo)
                sy = py1 - (py1 - py0) * (yv - y_lo) / (y_hi - y_lo)
                return sx, sy

            fine_keys = sorted([k for k in series if k != 'coarse' and len(series.get(k) or []) >= 3],
                               key=lambda k: int(k) if k.isdigit() else 999)
            ref_pts = series.get(fine_keys[-1]) if fine_keys else series.get('coarse')
            curve_dof = depthcal_curve_dof(ref_pts, dof_ratio) if ref_pts else None
            y_thresh = curve_dof['threshold'] if curve_dof else (max(ys) * dof_ratio)
            z_dof_lo = curve_dof['dof_z_lower'] if curve_dof else None
            z_dof_hi = curve_dof['dof_z_upper'] if curve_dof else None
            fit_pool = (res.get('fits') if res else None) or (current_fits if label == current_label else None) or []
            covered_fits = [f for f in fit_pool if f.get('dof_covered') and isinstance(f.get('dof_z_lower'), (int, float))
                            and isinstance(f.get('dof_z_upper'), (int, float))]
            if covered_fits:
                latest_fit = covered_fits[-1]
                z_dof_lo = latest_fit['dof_z_lower']
                z_dof_hi = latest_fit['dof_z_upper']
                fit_pts = series.get(str(latest_fit.get('repeat', '')), ref_pts)
                if fit_pts:
                    y_thresh = max(pt[1] for pt in fit_pts if len(pt) >= 2) * dof_ratio
            elif fit_pool:
                latest_fit = fit_pool[-1]
                if latest_fit.get('dof_covered') is False:
                    z_dof_lo = latest_fit.get('dof_z_lower')
                    z_dof_hi = latest_fit.get('dof_z_upper')

            sy_thr = None
            if y_lo <= y_thresh <= y_hi:
                _, sy_thr = to_px(z_lo, y_thresh)
                if (z_dof_lo is not None and z_dof_hi is not None
                        and z_lo <= z_dof_lo < z_dof_hi <= z_hi):
                    sx_lo, _ = to_px(z_dof_lo, y_lo)
                    sx_hi, _ = to_px(z_dof_hi, y_lo)
                    c.create_rectangle(sx_lo, sy_thr, sx_hi, py1, fill='#e0f2fe', outline='')

            c.create_line(px0, py0, px0, py1, fill='#cbd5e1')
            c.create_line(px0, py1, px1, py1, fill='#cbd5e1')
            c.create_text(px0 - 3, py0, text=f'{y_hi:.2f}', anchor='ne', fill=MUTED, font=(self.theme.body[0], 8))
            c.create_text(px0 - 3, py1, text='0', anchor='se', fill=MUTED, font=(self.theme.body[0], 8))
            c.create_text(px0, py1 + 3, text=f'{z_lo:.2f}', anchor='nw', fill=MUTED, font=(self.theme.body[0], 8))
            c.create_text(px1, py1 + 3, text=f'{z_hi:.2f}', anchor='ne', fill=MUTED, font=(self.theme.body[0], 8))

            ordered_passes = ['coarse'] + sorted([k for k in series if k != 'coarse'])
            for p_name in ordered_passes:
                pts = sorted((pt for pt in series.get(p_name, []) if len(pt) >= 2), key=lambda item: item[0])
                if not pts:
                    continue
                color = '#98a2b3' if p_name == 'coarse' else pass_colors.get(p_name, '#2563eb')
                width_px = 1.5 if p_name == 'coarse' else 2.0
                coords = []
                for zv, yv in pts:
                    sx, sy = to_px(zv, yv)
                    coords.extend((sx, sy))
                    if p_name == 'coarse':
                        c.create_oval(sx - 2, sy - 2, sx + 2, sy + 2, fill=color, outline=color)
                if len(coords) >= 4:
                    c.create_line(*coords, fill=color, width=width_px)

            if sy_thr is not None:
                c.create_line(px0, sy_thr, px1, sy_thr, fill='#38bdf8', dash=(4, 2), width=1.5)
                for z_cross in (z_dof_lo, z_dof_hi):
                    if isinstance(z_cross, (int, float)) and z_lo <= z_cross <= z_hi:
                        sx_c, _ = to_px(z_cross, y_lo)
                        c.create_line(sx_c, max(py0, sy_thr - 8), sx_c, py1, fill='#0284c7', width=1.5, dash=(2, 2))
                        c.create_oval(sx_c - 2.5, sy_thr - 2.5, sx_c + 2.5, sy_thr + 2.5,
                                      fill='#0284c7', outline='#0284c7')

            bounds = (res.get('coarse_bounds') if res else None) or (
                data.get('coarse_bounds') if label == current_label else None
            ) or (res.get('fine_plan') if res else None) or (
                data.get('fine_plan') if label == current_label else None
            )
            if isinstance(bounds, dict):
                coarse_pts = series.get('coarse') or []
                for z_key, flag_key in (('blur_low_z', 'blur_low_reached'), ('blur_high_z', 'blur_high_reached')):
                    bz = bounds.get(z_key)
                    if bounds.get(flag_key) and isinstance(bz, (int, float)) and z_lo <= bz <= z_hi:
                        if coarse_pts:
                            nearest = min(coarse_pts, key=lambda pt: abs(pt[0] - bz))
                            sx_b, sy_b = to_px(nearest[0], nearest[1])
                            c.create_polygon(sx_b, sy_b - 4.5, sx_b + 4.5, sy_b, sx_b, sy_b + 4.5, sx_b - 4.5, sy_b,
                                             fill='#9333ea', outline='#ffffff', width=1)
                        else:
                            sx_b, _ = to_px(bz, y_lo)
                            c.create_line(sx_b, py0, sx_b, py1, fill='#9333ea', dash=(2, 2), width=1)

            if res:
                for idx, fit in enumerate(res.get('fits') or [], 1):
                    pk = fit.get('z_peak')
                    if isinstance(pk, (int, float)) and z_lo <= pk <= z_hi:
                        sx, _ = to_px(pk, y_lo)
                        c.create_line(sx, py0, sx, py1, fill=pass_colors.get(str(idx), '#b42318'), dash=(3, 2), width=1.5)
                mean_pk = res.get('z_peak')
                if isinstance(mean_pk, (int, float)) and z_lo <= mean_pk <= z_hi:
                    sx, _ = to_px(mean_pk, y_lo)
                    c.create_line(sx, py0, sx, py1, fill='#b42318', width=2)

    def build_placeholder(self, parent, title):
        parent.columnconfigure(0, weight=1); parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        for col, label in enumerate(('图像窗', '步骤列表')):
            body = self.card(parent, title + ' · ' + label, 0, col)
            tk.Label(body, text='流程待定', bg=WHITE, fg=MUTED, font=self.theme.title).grid(row=0, column=0)

    def show_status(self, name):
        top = tk.Toplevel(self.root); top.title(name + ' 状态详情'); modal_window(top, self.root)
        top.rowconfigure(0, weight=1); top.columnconfigure(0, weight=1)
        text = tk.Text(top, width=90, height=20, font=self.theme.mono)
        text.grid(row=0, column=0, sticky='nsew')
        path = main_status_file(self.directory) if name == '主程序' else supervisor_state_file(self.directory)
        text.insert('1.0', json.dumps(self.file_data(path), ensure_ascii=False, indent=2))
        text.config(state='disabled')

    def show_calibration_chain_detail(self, key):
        chain = self._last_main.get('calibration_chain') or {}
        message = (chain.get(key) or {}).get('message')
        if message:
            messagebox.showinfo('标定链状态', message, parent=self.root)

    def detail(self, _event):
        selected = self.table.selection()
        if not selected: return
        row = self.events[int(selected[0])]['raw']
        top = tk.Toplevel(self.root); top.title('异常详情'); modal_window(top, self.root)
        top.rowconfigure(0, weight=1); top.columnconfigure(0, weight=1)
        text = tk.Text(top, width=100, height=24, font=self.theme.mono)
        text.grid(row=0, column=0, sticky='nsew')
        text.insert('1.0', json.dumps(row, ensure_ascii=False, indent=2)); text.config(state='disabled')
        index = 1
        for key, value in row.items():
            if isinstance(value, str) and 'path' in key:
                path = Path(value) if Path(value).is_absolute() else self.directory / value
                if path.is_file():
                    ttk.Button(top, text='查看 ' + key, command=lambda image_path=path, owner=top: self.open_image(image_path, parent=owner)).grid(row=index, column=0, sticky='w')
                    index += 1

    def reply_detail(self, _event=None):
        selected = self.reply_table.selection()
        if not selected: return
        values = self.reply_table.item(selected[0], 'values')
        if not values: return
        top = tk.Toplevel(self.root); top.title('应答详情'); modal_window(top, self.root)
        top.rowconfigure(0, weight=1); top.columnconfigure(0, weight=1)
        text = tk.Text(top, width=80, height=16, wrap='word', font=self.theme.mono)
        text.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(top, orient='vertical', command=text.yview)
        scroll.grid(row=0, column=1, sticky='ns'); text.configure(yscrollcommand=scroll.set)
        text.insert('1.0', '\n'.join(f'{name}：{value}' for name, value in zip(('时间', 'Task_ID', '功能码', '原因'), values)))
        text.config(state='disabled')

    def reply_hover_close(self, _event=None):
        tip = getattr(self, '_reply_tip', None)
        if tip is not None: tip.destroy()
        self._reply_tip = None; self._reply_tip_row = None

    def reply_hover(self, event):
        row = self.reply_table.identify_row(event.y)
        if not row or self.reply_table.identify_column(event.x) != '#4':
            self.reply_hover_close(); return
        if row == getattr(self, '_reply_tip_row', None): return
        self.reply_hover_close()
        values = self.reply_table.item(row, 'values')
        if len(values) < 4: return
        tip = self._reply_tip = tk.Label(self.root, text=str(values[3]), justify='left',
                                         wraplength=600, bg='#fffbe6', relief='solid', borderwidth=1)
        self._reply_tip_row = row
        tip.place(x=event.x_root - self.root.winfo_rootx() + 12,
                  y=event.y_root - self.root.winfo_rooty() + 16)
        tip.lift()

    def open_image(self, path, parent=None):
        try:
            owner = parent or self.root
            widget = Picture(owner, Path(path), self.theme)
            with Image.open(path) as source: widget.image = source.copy()
            top = widget.enlarge()
            widget.destroy()
            return top
        except OSError:
            return None

    def file_data(self, path):
        try:
            stamp = path.stat().st_mtime_ns
            if path not in self.files or self.files[path][0] != stamp:
                value = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(value, dict):
                    raise ValueError('状态必须是字典')
                self.files[path] = (stamp, value)
        except (OSError, ValueError, UnicodeError):
            pass
        return self.files.get(path, (None, {}))[1]

    @staticmethod
    def val(data, *keys, default='—'):
        return next((data[key] for key in keys if data.get(key) is not None), default)

    def toggle_film_mode(self):
        from nest_clear import film_mode
        self._toggle_tray_mode(film_mode, 'film_mode_change')

    def toggle_repeat_position(self):
        from nest_clear import repeat_position_mode
        self._toggle_tray_mode(repeat_position_mode, 'repeat_position_mode_change')

    def show_repeat_position_records(self):
        from nest_clear.record.repeat_position import actual_xyz, direction, read_results, statistics, vector

        window = tk.Toplevel(self.root)
        window.title('重复定位记录')
        window.geometry('960x420')
        window.columnconfigure(0, weight=1)
        window.rowconfigure(1, weight=1)
        summary = tk.Label(window, anchor='w')
        summary.grid(row=0, column=0, sticky='ew', padx=8, pady=6)
        tree = ttk.Treeview(window, show='headings')
        tree.grid(row=1, column=0, sticky='nsew')
        vertical = ttk.Scrollbar(window, orient='vertical', command=tree.yview)
        vertical.grid(row=1, column=1, sticky='ns')
        horizontal = ttk.Scrollbar(window, orient='horizontal', command=tree.xview)
        horizontal.grid(row=2, column=0, sticky='ew')
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)

        def refresh_records():
            day = date.today()
            try:
                data = statistics(read_results(self.directory, day))
            except OSError as exc:
                messagebox.showerror('读取重复定位记录失败', f'请检查记录目录。{exc}', parent=window)
                return
            summary.config(text=f'{day}   PLC 实时 X/Y/Z（mm）' if data.rounds else f'{day}   当天暂无重复定位记录')
            columns = ['标签', *(f'第 {number} 轮 X/Y/Z' for number in data.rounds), '极差 X/Y/Z']
            tree.delete(*tree.get_children())
            tree.configure(columns=columns)
            for column in columns:
                tree.heading(column, text=column)
                tree.column(column, width=180 if column != '标签' else 65, stretch=False)
            for label, rounds in data.by_label.items():
                values = []
                for number, column in zip(data.rounds, columns[1:-1]):
                    results = rounds.get(number, [])
                    cell = '    '.join(f'{direction(row)}  {vector(xyz) if (xyz := actual_xyz(row)) is not None else row["outcome"]}'
                                       for row in results) or '—'
                    if len(results) > 1:
                        tree.column(column, width=180 * len(results), stretch=False)
                    values.append(cell)
                tree.insert('', 'end', values=(label, *values, vector(data.ranges[label])))

        tk.Button(window, text='刷新', command=refresh_records).grid(row=3, column=0, sticky='e', padx=8, pady=6)
        refresh_records()

    def toggle_exposure_gate(self):
        from nest_clear import exposure_gate_mode
        self._toggle_tray_mode(exposure_gate_mode, 'exposure_gate_change')

    def toggle_hair_mode(self):
        from nest_clear import hair_mode
        self._toggle_tray_mode(hair_mode, 'hair_mode_change')

    def _toggle_tray_mode(self, mode, event):
        from nest_clear.record.events import EventRecorder
        try:
            with mode.mode_lock(self.directory):
                supervisor = read_json(supervisor_state_file(self.directory))
                main = read_json(main_status_file(self.directory))
                busy = mode.tray_active(self.directory, supervisor.get('child_pid'))
                allowed = not busy and mode.may_change_mode(supervisor, main, busy)
                if allowed:
                    previous = mode.read_mode(self.directory)
                    mode.write_mode(self.directory, not previous)
            if not allowed:
                messagebox.showwarning('无法切换', '请等待本盘或当前任务结束后再切换。', parent=self.root)
                return
            EventRecorder(self.directory, process='ui').emit(event, previous_enabled=previous, enabled=not previous)
        except (OSError, ValueError) as exc:
            messagebox.showerror('切换失败', str(exc), parent=self.root)
        self.refresh()

    def toggle_cone_depth_mode(self):
        try:
            from nest_clear.cone_depth_mode import mode_lock, read_mode, session_active, write_mode
            from nest_clear.record.events import EventRecorder
            with mode_lock(self.directory):
                supervisor = read_json(supervisor_state_file(self.directory))
                main = read_json(main_status_file(self.directory))
                busy = session_active(self.directory, supervisor.get('child_pid'))
                reason = cone_mode_block_reason(supervisor, main, busy)
                if reason is None:
                    previous = read_mode(self.directory)
                    write_mode(self.directory, not previous)
            if reason is not None:
                messagebox.showwarning('无法切换', reason, parent=self.root)
                return
            EventRecorder(self.directory, process='ui').emit(
                'cone_depth_mode_change', previous_enabled=previous, enabled=not previous,
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror('切换失败', str(exc), parent=self.root)
        except Exception as exc:
            logger.exception('切换标定尖下针标定模式失败')
            messagebox.showerror('切换失败', f'{type(exc).__name__}: {exc}', parent=self.root)
        self.refresh()

    def refresh(self):
        self._tip_hold_deadlines = []
        supervisor = self.file_data(supervisor_state_file(self.directory))
        main = self.file_data(main_status_file(self.directory))
        self.check_plc_init(supervisor)
        self.check_tray_change(main)
        try:
            supervisor_age = max(0, time.time() - supervisor_state_file(self.directory).stat().st_mtime)
        except OSError:
            supervisor_age = None
        self._last_supervisor = supervisor
        self._last_supervisor_age = supervisor_age
        self._last_main = main
        chain = main.get('calibration_chain') or {}
        for key, label in getattr(self, "calibration_chain_labels", {}).items():
            item = chain.get(key) or {}
            message = item.get('message') or f'工具{key[-1]}：等待标定状态'
            # 详细文件诊断可点击查看。标题行只显示需处理的步骤。
            summary = message.partition('（')[0].partition('\n')[0]
            label.config(text=summary,
                         fg=COLORS['green'] if item.get('ok') else COLORS['red'] if item else MUTED)
        from nest_clear.film_mode import may_change_mode, read_mode, tray_active
        from nest_clear.exposure_gate_mode import read_mode as read_exposure_gate
        from nest_clear.hair_mode import read_mode as read_big_hair
        from nest_clear.repeat_position_mode import read_mode as read_repeat_position
        try:
            enabled = read_mode(self.directory)
        except (OSError, ValueError):
            enabled = False
        try:
            repeat_enabled = enabled and read_repeat_position(self.directory)
        except (OSError, ValueError):
            repeat_enabled = False
        if enabled:
            banner = '主流程测试模式（菲林片）已开启：识别菲林片目标，非燕窝挑毛'
            if repeat_enabled:
                banner += '；重复定位测试：只对准记录，不下针'
            self.film_banner.config(text=banner)
            self.film_banner.grid(row=0, column=0, sticky='ew', padx=6, pady=(4, 0))
        else:
            self.film_banner.grid_remove()
        z_notice = pickacc_z_banner_text(main.get('mode'), main.get('pickacc') or {})
        if z_notice:
            self.pick_z_banner.config(text=z_notice)
            self.pick_z_banner.grid(row=3, column=0, sticky='ew', padx=6, pady=(0, 4))
        else:
            self.pick_z_banner.grid_remove()
        busy = tray_active(self.directory, supervisor.get('child_pid'))
        allowed = may_change_mode(supervisor, main, busy) and not busy
        self.film_button.config(text='主流程测试模式（菲林片）：' + ('开' if enabled else '关'),
                                fg='#b00020' if enabled else '#222222',
                                disabledforeground='#b00020' if enabled else '#777777',
                                state='normal' if allowed else 'disabled')
        self.repeat_position_button.config(text='重复定位测试：' + ('开' if repeat_enabled else '关'),
                                           state='normal' if allowed and enabled else 'disabled')
        try:
            exposure_enabled = read_exposure_gate(self.directory)
        except (OSError, ValueError):
            exposure_enabled = False
        self.exposure_gate_button.config(
            text='裸露筛选（层下/难挑不挑）：' + ('开' if exposure_enabled else '关'),
            bg='#fef0c7' if exposure_enabled else WHITE,
            fg='#b00020' if exposure_enabled else '#222222',
            disabledforeground='#b00020' if exposure_enabled else '#777777',
            state='normal' if allowed else 'disabled',
        )
        try:
            big_hair = read_big_hair(self.directory)
        except (OSError, ValueError):
            big_hair = False
        self.hair_mode_button.config(
            text='当前：' + ('大毛' if big_hair else '小毛'),
            bg='#fef0c7' if big_hair else WHITE,
            fg='#b00020' if big_hair else '#222222',
            disabledforeground='#b00020' if big_hair else '#777777',
            state='normal' if allowed else 'disabled',
        )
        if allowed:
            reason = ''
        elif busy:
            reason = '挑毛进行中，本盘结束后可切换'
        elif supervisor.get('child_pid') and main.get('mode'):
            reason = '主程序正在执行其他任务，空闲后可切换'
        else:
            reason = '主程序状态未就绪或正在运行，空闲后可切换'
        self.film_reason.config(text=reason)
        from nest_clear.cone_depth_mode import (
            read_mode as read_cone_mode,
            session_active as cone_session_active,
        )
        try:
            cone_enabled = read_cone_mode(self.directory)
        except (OSError, ValueError):
            cone_enabled = False
        self.update_offset_cone_layout(cone_enabled)
        if cone_enabled:
            if getattr(self, 'cone_depth_banner', None) is not None:
                self.cone_depth_banner.grid(row=4, column=0, sticky='ew', padx=6, pady=(0, 4))
            if getattr(self, 'offset_cone_banner', None) is not None:
                self.offset_cone_banner.grid()
        else:
            if getattr(self, 'cone_depth_banner', None) is not None:
                self.cone_depth_banner.grid_remove()
            if getattr(self, 'offset_cone_banner', None) is not None:
                self.offset_cone_banner.grid_remove()
        cone_busy = cone_session_active(self.directory, supervisor.get('child_pid'))
        cone_reason = cone_mode_block_reason(supervisor, main, cone_busy)
        cone_allowed = cone_reason is None
        if getattr(self, 'cone_depth_button', None) is not None:
            cone_label = '标定尖下针标定模式：' + ('开' if cone_enabled else '关')
            if not cone_allowed:
                cone_label += '（暂不可切换）'
            self.cone_depth_button.config(
                text=cone_label,
                fg=('#b45309' if cone_enabled else '#222222') if cone_allowed else '#777777',
                state='normal',
            )
        if getattr(self, 'cone_depth_reason', None) is not None:
            if cone_allowed:
                self.cone_depth_reason.config(text='')
                self.cone_depth_reason.grid_remove()
            else:
                self.cone_depth_reason.config(text=cone_reason)
                self.cone_depth_reason.grid()
        page, self.last_mode, self.last_depth_session = next_auto_page(
            main, self.last_mode, getattr(self, 'last_depth_session', None),
        )
        auto_session = auto_session_key(main)
        previous_auto_session = getattr(self, 'last_auto_baseline_session', None)
        if auto_session and auto_session != previous_auto_session and page in (None, '对刀基准建立') and main.get('mode') in ('空闲', '对刀基准自动建立中'):
            page = '对刀基准建立'
        self.last_auto_baseline_session = auto_session
        if page is not None:
            self.select_page(page)
        for name, (color, value) in status_indicators(supervisor, main, supervisor_age=supervisor_age).items():
            dot, label = self.lights[name]; dot.config(fg=COLORS[color]); label.config(text=str(value))
        for label, item in zip(self.bits, decode_status(supervisor.get('word'))):
            label.config(text=f"● {item['name']}", fg=COLORS[item['color']])
        self.process_table.item('parent', values=parent_process_row(supervisor, supervisor_age))
        self.process_table.item('child', values=child_process_row(supervisor, supervisor_age))
        picking = main.get('picking') if isinstance(main.get('picking'), dict) else {}
        view = self.val(picking, 'view_index', 'view')
        if isinstance(view, int) and 'view_index' in picking: view += 1
        view_text = '定位标定框' if locating_film_window(picking) else f"{view}/{self.val(picking, 'total_views', 'total')}"
        pick_fields = {'盘号': self.val(picking, 'tray_id', 'tray'), '视野': view_text,
                       '粗拍次数': self.val(picking, 'coarse_shots'), '可去数量': self.val(picking, 'removable_count', 'n0'),
                       '红框数量': self.val(picking, 'red_count'), '已下发': self.val(picking, 'sent_count', 'attempts'),
                       '不可去': self.val(picking, 'non_pickable_count'), '失败': self.val(picking, 'failed_count')}
        for name, value in pick_fields.items(): self.pick_values[name].config(text=str(value))
        if picking.get('exposure_gate'):
            self.covered_count_label.config(text=f"层下 {self.val(picking, 'covered_count', default=0)}"
                                            f" · 难挑 {self.val(picking, 'hard_count', default=0)}")
            self.covered_count_label.grid()
        else:
            self.covered_count_label.grid_remove()
        rows = self.tail.poll()
        self.update_reply(main, rows)
        self.update_cam(camcal_progress(main))
        self.update_preview(supervisor, main)
        self.tip_ack = main.get('command_seq', 0)
        self._check_page_command('tip', self.tip_ack)
        tip_data = tooltip_progress(main)
        self.update_tip(tip_data)
        self.update_offset(main)
        self.update_pickacc(main)
        self.update_depthcal(main)
        from nest_clear.ui.model import supervisor_tooltip_main
        tooltip = self.file_data(self.directory / 'state' / 'supervisor_tooltip_status.json')
        self.update_baseline(supervisor_tooltip_main(main, supervisor, tooltip, supervisor_age=supervisor_age), supervisor)
        key = (date.today(), json.dumps(rows, ensure_ascii=False, default=str))
        if key != self.cache.get('events'):
            self.events = list(rows); self.table.delete(*self.table.get_children())
            for i, row in enumerate(rows):
                values = [display_time(row.get('time'))] + [row.get(k) for k in ('category', 'task_id', 'func', 'phenomenon', 'location', 'suggestion')]
                self.table.insert('', 'end', iid=str(i), values=values, tags=(f"{row['color']}_{'odd' if i % 2 else 'even'}",))
            self.cache['events'] = key
        wait = self.interval
        if self._tip_hold_deadlines:
            wait = min(wait, max(1, math.ceil((min(self._tip_hold_deadlines) - time.time()) * 1000)))
        self.root.after(wait, self.refresh)

    def poll_pictures(self):
        for picture in self.pictures:
            picture.poll()
        self.root.after(50, self.poll_pictures)

    def update_reply(self, main, rows):
        replies = main.get('recent_replies')
        if replies is None:
            replies = [{'time': main.get('last_reply_time'), 'task_id': main.get('last_reply_task_id'),
                        'request_func': main.get('last_reply_request_func', '—'), 'reply_func': main.get('last_reply_func')}]
        values = []
        for reply in replies[:5]:
            code = reply.get('reply_func')
            if code is None: continue
            task = reply.get('task_id')
            matching = next((r for r in rows if r.get('task_id') == task and r.get('func') == code), None)
            reason = matching['phenomenon'] if matching else ('正常应答' if code not in (999, 131, 82) else '原因无数据')
            values.append((display_time(reply.get('time')), task, f"{reply.get('request_func', '—')} → {code}", reason))
        key = tuple(values)
        if key == self.cache.get('replies'): return
        self.reply_table.delete(*self.reply_table.get_children())
        for value in values: self.reply_table.insert('', 'end', values=value)
        self.cache['replies'] = key

    def update_cam(self, data):
        points = data.get('plan') or []; count = data.get('sequence') or 0
        total = len(points) + 1 if points else 0
        self.progress.config(maximum=max(1, total), value=count)
        self.progress_text.config(text=f'第 {count}/{total or "—"} 张')
        detail = data.get('detail') if isinstance(data.get('detail'), dict) else {}
        fraction = detail.get('saturated_fraction')
        saturation = f'{fraction:.2%}' if isinstance(fraction, (float, int)) else '—'
        bbox = detail.get('bbox')
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            glare = f'({x1},{y1})–({x2},{y2})'
            if detail.get('area_px') is not None:
                glare += f"，面积 {detail['area_px']} px"
        else:
            glare = '无'
        kind = data.get('kind') or '—'
        step = '前往起始位' if data.get('event') == 'camcal_goto_start' else {'move': '移动拍照', 'done': '完成', 'fail': '失败'}.get(kind, kind)
        code = data.get('code')
        self.cam_step.set({'步骤': f'{step}  {code}' if code else step, '检出角点': f"{detail.get('detected_corners', '—')}/{detail.get('predicted_corners', '—')}", '饱和比例': saturation, '亮斑': glare})

        failed = data.get('event') in ('camcal_failed', 'camcal_aborted') or data.get('kind') == 'fail'
        done = data.get('event') == 'camcal_done' or data.get('kind') == 'done'
        if failed != getattr(self, '_cam_failed', False):
            self.cam_result_card.grid_configure(row=1 if failed else 4)
            self.cam_plan_card.grid_configure(row=4 if failed else 1)
            if failed: self.cam_viewport.yview_moveto(0)
            self._cam_failed = failed
        if failed:
            reason = data.get('reason') or '标定失败'
            hint = data.get('hint') or ('请' + reason.rsplit('请', 1)[1] if '请' in reason else '检查标定板、光照和相机连接。')
            text = f"失败：{data.get('code') or 'CAMCAL-FAILED'}\n{reason}\n建议：{hint}"
            color, background = COLORS['red'], '#fff1f0'
        elif done:
            report = data.get('report') if isinstance(data.get('report'), dict) else detail
            text = (f"标定成功  RMS：{report.get('rms_px', '—')} px\n"
                    f"中心重拍：{report.get('repeat_shift_mm', '—')} mm / 上限 {report.get('repeat_limit_mm', '—')} mm\n"
                    f"主点尺度：{report.get('um_per_px_at_principal', '—')} µm/px  "
                    f"轴比例：{report.get('axis_scale', '—')}\n倾角：{report.get('camera_tilt_deg', '—')}°\n"
                    f"文件：{data.get('calibration_path') or '—'}  备份：{data.get('backup_path') or '—'}")
            color, background = COLORS['green'], '#ecfdf3'
        else:
            text = '标定进行中' if data else '无数据'
            color, background = COLORS['green'], '#ecfdf3'
        if not failed:
            text = f'当前步骤：{step}' + (f'  {code}' if code else '') + '\n' + text
        if (text, color, background) != getattr(self, '_cam_result_cache', None):
            self.cam_result.config(state='normal', bg=background, fg=color)
            self.cam_result.delete('1.0', 'end'); self.cam_result.insert('1.0', text)
            self.cam_result.config(state='disabled')
            self._cam_result_cache = (text, color, background)
        start = data.get('start_xyz')
        origin_z = start[2] if isinstance(start, (list, tuple)) and len(start) == 3 else None
        self.draw_plan(points, count, origin_z)

    def toggle_preview(self, mode="preview"):
        path = ui_command_file(self.directory)
        try:
            old = read_json(path)
            seq = max(time.time_ns(), int(old.get('seq', 0)) + 1, int(self.preview_data.get('seq', 0)) + 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps({'preview': not self.preview_data.get('on', False), 'mode': mode, 'seq': seq,
                                       'time': datetime.now().astimezone().isoformat()}), encoding='utf-8')
            os.replace(tmp, path)
        except (OSError, ValueError, TypeError):
            logger.exception('写预览命令失败')

    def update_preview(self, supervisor, main=None):
        try:
            age = max(0, time.time() - supervisor_state_file(self.directory).stat().st_mtime)
        except OSError:
            age = None
        controls = preview_controls(supervisor, age, (main or {}).get('mode'))
        self.preview_data = supervisor.get('preview') if isinstance(supervisor.get('preview'), dict) else {}
        self.preview_button.config(text='关闭相机预览' if controls['on'] and controls['mode'] == 'preview' else '打开相机预览',
                                   state='normal' if controls['preview_enabled'] else 'disabled')
        focus_on = controls['on'] and controls['mode'] == 'focus'
        self.focus_button.config(text='关闭对焦/光圈辅助' if focus_on else '对焦/光圈辅助', state='normal' if controls['focus_enabled'] else 'disabled')
        if focus_on != self.focus_was_on:
            if focus_on:
                self.focus_history.clear(); self.focus_last_sample = None
                self.exposure_cache = None
                self.close_exposure_results()
                self.focus_table.delete(*self.focus_table.get_children())
                for card in self.cam_other_cards: card.grid_remove()
                self.progress_text.grid_remove(); self.progress.grid_remove()
                for row in range(5): self.cam_right.rowconfigure(row, weight=1 if row == 1 else 0)
                self.focus_panel.grid(); self.focus_panel.tkraise()
            else:
                self.focus_panel.grid_remove()
                for card in self.cam_other_cards: card.grid()
                self.progress_text.grid(); self.progress.grid()
                for row, weight in enumerate((3, 3, 3, 5, 2)): self.cam_right.rowconfigure(row, weight=weight)
        if focus_on:
            self.update_focus(self.preview_data)
            if not controls['white_balance_enabled']:
                self.wb_button.config(state='disabled')
        self.focus_was_on = focus_on
        text = ('不可用：' + controls['reason'] if controls['reason'] else
                f"预览中 {self.preview_data.get('fps', 0)} fps" if controls['on'] else
                '不可用：' + str(self.preview_data['error']) if self.preview_data.get('error') else '已关闭')
        self.preview_status.config(text=text)
        path = live_image_file(self.directory, 'preview_latest' if controls['on'] else 'camcal_latest')
        if getattr(self.cam_picture, 'path', None) != path:
            self.cam_picture.path = path
            self.cam_picture.mtime = None
            self.cam_picture.image = self.cam_picture.photo = None
            self.cam_picture.config(image='', text=getattr(self.cam_picture, 'empty_text', '暂无图像'))
        p = self.preview_data
        def vector(value):
            if not isinstance(value, (list, tuple)): return '—'
            try: return '[' + ', '.join(f'{float(v):.3f}' for v in value) + ']'
            except (TypeError, ValueError): return str(value)
        self.preview_values.set({'模组 XYZ': vector(p.get('actual_xyz')), '清晰度': p.get('sharpness'),
                           '检出角点': p.get('corners'), '板中心偏移 mm': vector(p.get('board_offset_mm')),
                           '提示': '偏移接近 0 且清晰度最大处即为推荐起始位'})

    def focus_action(self, action, **fields):
        path = self.directory / 'state' / 'focus_action.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'seq': time.time_ns(), 'action': action, **fields}), encoding='utf-8')
        os.replace(tmp, path)
        return json.loads(path.read_text(encoding='utf-8'))['seq']

    def change_temporary_exposure(self, restore):
        self.temporary_pending = True
        self.temporary_timeout_message = ''
        self.temporary_pending_since = time.monotonic()
        self.temporary_set.config(state='disabled'); self.temporary_restore.config(state='disabled')
        self.temporary_message.config(text='设置中…')
        self.temporary_request = self.focus_action('restore_exposure' if restore else 'set_exposure', exposure_us=self.temporary_entry.get())

    def _expire_focus_request(self, name, label):
        if getattr(self, name + '_pending', False) and time.monotonic() - getattr(self, name + '_pending_since', time.monotonic()) >= 5:
            setattr(self, name + '_pending', False)
            message = '上一条命令未被确认（主程序/父程序可能未运行），已放弃，可重新操作'
            logger.warning('%s：%s', name, message)
            setattr(self, name + '_timeout_message', message)
            label.config(text=message, fg=COLORS['red'])
            return True
        return False

    def update_temporary_exposure(self, p):
        result = p.get('temporary_exposure') or {}
        if result.get('request_seq') == getattr(self, 'temporary_request', None) and result.get('state'):
            self.temporary_pending = False
            self.temporary_timeout_message = ''
        expired = self._expire_focus_request('temporary', self.temporary_message)
        busy = (p.get('white_balance') or {}).get('state') == 'running' or (p.get('exposure_sweep') or {}).get('state') == 'running' or self.wb_pending or self.sweep_pending or self.temporary_pending
        self.temporary_set.config(state='disabled' if busy else 'normal')
        self.temporary_restore.config(state='disabled' if busy else 'normal')
        if result.get('state') and not self.temporary_pending and not expired and not getattr(self, 'temporary_timeout_message', ''):
            self.temporary_message.config(text=result.get('message', ''), fg=COLORS['red'] if result['state'] == 'error' else INK)

    def start_white_balance(self):
        from tkinter import messagebox
        if messagebox.askokcancel('白平衡', '请在视野中央放置 18% 灰卡并保持光源与标定/挑毛时一致', parent=self.root):
            self.wb_pending = True
            self.wb_timeout_message = ''
            self.wb_pending_since = time.monotonic()
            self.wb_button.config(state='disabled', text='白平衡中…')
            self.temporary_set.config(state='disabled'); self.temporary_restore.config(state='disabled')
            self.wb_message.config(text='白平衡中…', fg=INK)
            self.wb_request = self.focus_action('white_balance')

    def update_white_balance(self, p):
        wb = p.get('white_balance') or {}
        state = wb.get('state')
        if wb.get('request_seq') == getattr(self, 'wb_request', None) and state:
            self.wb_pending = False
            self.wb_timeout_message = ''
        expired = self._expire_focus_request('wb', self.wb_message)
        running = state == 'running' or self.wb_pending
        sweep_running = (p.get('exposure_sweep') or {}).get('state') == 'running'
        self.wb_button.config(state='disabled' if running or sweep_running else 'normal', text='白平衡中…' if running else '白平衡')
        if expired or getattr(self, 'wb_timeout_message', ''):
            return
        if running:
            self.wb_message.config(text='白平衡中…', fg=INK)
        elif state == 'success':
            r, g, b = wb['balance_ratio']; m = wb['metrics']
            message = f"白平衡成功 R={r:.3f} G={g:.3f} B={b:.3f}，偏色 R/G {m['r_g']:.3f} B/G {m['b_g']:.3f}，已保存，主程序下次启动生效"
            warnings = m.get('warnings') or []
            self.wb_message.config(text=message + ('\n警告：' + '；'.join(warnings) if warnings else ''), fg='#b54708' if warnings else '#168448')
        elif state == 'fail':
            self.wb_message.config(text='白平衡失败：' + wb.get('reason', ''), fg=COLORS['red'])

    def toggle_exposure_sweep(self):
        sweep = self.preview_data.get('exposure_sweep') or {}
        if sweep.get('state') == 'running':
            self.focus_action('cancel_sweep')
        else:
            mode = 'brightness' if self.exposure_mode.get() == '亮度目标' else 'calibration'
            self.exposure_cache = None
            self.sweep_pending = True
            self.sweep_timeout_message = ''
            self.sweep_pending_since = time.monotonic()
            self.temporary_set.config(state='disabled'); self.temporary_restore.config(state='disabled')
            self.sweep_request = self.focus_action('exposure_sweep', mode=mode)
            self.exposure_message.config(text='正在启动曝光自测…')
            self.show_exposure_results()

    def show_exposure_results(self):
        self.exposure_visible = True
        self.focus_curve.grid_remove(); self.focus_record_title.grid_remove(); self.focus_table.grid_remove()
        self.exposure_panel.grid(); self.exposure_panel.tkraise()

    def close_exposure_results(self):
        self.exposure_visible = False
        self.exposure_panel.grid_remove()
        self.focus_curve.grid(); self.focus_record_title.grid(); self.focus_table.grid()

    def apply_exposure(self):
        sweep = self.preview_data.get('exposure_sweep') or {}
        recommendation = sweep.get('recommendation')
        if sweep.get('state') != 'done' or not recommendation:
            return
        old, new = sweep.get('original_us'), recommendation['exposure_us']
        if messagebox.askyesno('应用推荐曝光', f'当前曝光 {old} us → 推荐曝光 {new:.1f} us\n写入覆盖文件，主程序下次启动生效。确定应用？', parent=self.root):
            self.focus_action('apply_exposure')
            self.exposure_message.config(text='正在保存曝光覆盖文件…')

    def update_exposure(self, p):
        sweep = p.get('exposure_sweep') or {}
        running = sweep.get('state') == 'running'
        if sweep.get('request_seq') == getattr(self, 'sweep_request', None) and sweep.get('state'):
            self.sweep_pending = False
            self.sweep_timeout_message = ''
        expired = self._expire_focus_request('sweep', self.exposure_message)
        self.exposure_button.config(text='取消' if running else '曝光自测', state='disabled' if (p.get('white_balance') or {}).get('state') == 'running' or self.wb_pending else 'normal')
        self.exposure_mode.config(state='disabled' if running else 'readonly')
        if (running or (p.get('demo_exposure') and self.exposure_cache is None)) and not self.exposure_visible: self.show_exposure_results()
        if expired or getattr(self, 'sweep_timeout_message', '') or not sweep: return
        key = json.dumps([sweep, p.get('exposure_apply')], ensure_ascii=False, sort_keys=True)
        if key == self.exposure_cache: return
        self.exposure_cache = key
        self.exposure_table.delete(*self.exposure_table.get_children())
        recommendation = sweep.get('recommendation') or {}
        for row in sweep.get('rows', []):
            selected = row['exposure_us'] == recommendation.get('exposure_us')
            self.exposure_table.insert('', 'end', values=(f"{row['exposure_us']:.1f}", f"{row['saturated_fraction']*100:.2f}", row['p99'], row['corners'], f"{row['sharpness']:.3f}"), tags=('recommended',) if selected else ())
        self.exposure_apply.config(state='normal' if sweep.get('state') == 'done' and recommendation and not p.get('demo_exposure') else 'disabled')
        reason = sweep.get('reason') or ''
        status = f"第 {sweep.get('index', 0)}/{sweep.get('total', 0)} 档" if running else '扫描完成' if sweep.get('state') == 'done' else '已取消' if sweep.get('state') == 'cancelled' else '自测失败'
        old = sweep.get('original_us')
        suggested = recommendation.get('exposure_us')
        configured = sweep.get('configured_us', old)
        text = f"{status}  当前配置曝光 {configured if configured is not None else '未指定'} us"
        if configured is None and old is not None: text += f"（相机回读 {old:.1f} us）"
        if suggested is not None: text += f"  推荐 {suggested:.1f} us"
        if p.get('demo_exposure'): text += '\n演示结果（不可应用）'
        if reason: text += '\n' + reason
        applied = p.get('exposure_apply') or {}
        if applied.get('message'): text += '\n' + applied['message']
        self.exposure_message.config(text=text, fg=COLORS['red'] if reason or applied.get('state') == 'error' else INK)

    def reset_focus(self):
        path = self.directory / 'state' / 'focus_action.json'
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps({'seq': time.time_ns(), 'action': 'reset'}), encoding='utf-8')
            os.replace(tmp, path)
        except OSError:
            logger.exception('重置峰值失败')

    def record_focus(self):
        p = self.preview_data
        if not p.get('scores') or p.get('mode') != 'focus' or not p.get('on'):
            return
        try:
            from nest_clear.preview.focus_record import write_record
            record = write_record(self.directory, p, live_image_file(self.directory, 'preview_latest').read_bytes(), self.focus_note.get())
            self.focus_table.insert('', 'end', values=(record['time'][11:19], record['note'], f"{p['center']:.4f}", f"{p['median']:.4f}", f"{p['mean']:.1f}", f"{p['saturated_pct']:.2f}"))
        except OSError:
            logger.exception('记录对焦数据失败')

    def update_focus(self, p):
        if not p.get('scores'):
            return
        pct = p['percent'][4]
        color = '#168448' if pct >= 98 else '#916300' if pct >= 90 else '#b42318'
        self.focus_percent.config(text=f'{pct:.0f}%', fg=color)
        self.focus_summary.config(text=f"中心 {p['center']:.4f} / 峰值 {p['peaks'][4]:.4f}\n九格中位 {p['median']:.4f}   Laplacian {p['laplacian'][4]:.1f}")
        self.focus_bar.delete('all'); w = max(self.focus_bar.winfo_width(), 100)
        self.focus_bar.create_rectangle(0, 0, w * min(pct, 100) / 100, 16, fill=color, outline='')
        self.update_exposure(p)
        self.update_white_balance(p)
        self.update_temporary_exposure(p)
        self.focus_details.config(text=(f"曝光 {p.get('exposure_us')} us（{p.get('exposure_source', '配置')}）  增益 {p.get('gain_db')} dB  白平衡 {p.get('white_balance_source', '配置')}\n"
            f"均值 {p['mean']:.1f}  P1/P99 {p['p1']:.0f}/{p['p99']:.0f}  饱和 {p['saturated_pct']:.2f}%  过暗 {p['dark_pct']:.2f}%"))
        self.focus_alert.config(text='  '.join(x for x in (p.get('exposure_hint'), p.get('tilt')) if x),
                                fg=COLORS['red'] if p.get('saturated_pct', 0) > .5 else '#b54708')
        for i, (score, peak, percent, mean) in enumerate(zip(p['scores'], p['peaks'], p['percent'], p['cell_means'])):
            fg = '#168448' if percent >= 98 else '#916300' if percent >= 90 else '#b42318'
            self.focus_score_cells[i].config(text=f'{score:.2f}/{peak:.2f} {percent:.0f}%', fg=fg)
            self.focus_mean_cells[i].config(text=f'{mean:.0f}')
        stamp = p.get('analysis_time')
        # 演示数据带有实际分析生成的历史；真实相机会逐帧累积。
        for t, value in p.get('demo_history', []):
            if not self.focus_history or t > self.focus_history[-1][0]:
                self.focus_history.append((t, value))
        if stamp and stamp != self.focus_last_sample and (not self.focus_history or stamp > self.focus_history[-1][0]):
            self.focus_history.append((stamp, p['center']))
        self.focus_last_sample = stamp
        now = time.time()
        self.focus_history = [(t,v) for t,v in self.focus_history if 0 <= now-t <= 30]
        c = self.focus_curve; c.delete('all'); w = max(c.winfo_width(), 100); h = max(c.winfo_height(), 120)
        left, right, top, bottom = 52, w-8, 20, h-20
        peak = max(p['peaks'][4], max((v for _, v in self.focus_history), default=0), 1e-9)
        for fraction in (0, .5, 1):
            y = bottom - (bottom-top)*fraction
            c.create_line(left, y, right, y, fill='#cbd5e1', dash=(3, 3))
            c.create_text(left-4, y, text=f'{peak*fraction:.2f}', anchor='e', fill='#475569', font=self.theme.table)
        c.create_line(left, top, right, top, fill='#b54708', dash=(6, 3))
        c.create_text(right, top, text='峰值', anchor='ne', fill='#b54708', font=self.theme.table)
        if len(self.focus_history) > 1:
            coords = []
            for t, value in self.focus_history:
                coords.extend((left + (right-left) * (1-(now-t)/30), bottom-(bottom-top)*value/peak))
            c.create_line(*coords, fill='#2563eb', width=2)
        c.create_text(left, 2, text='中心清晰度 · 最近 30 秒', anchor='nw', fill='#334155', font=self.theme.table)
        c.create_text(left, h-2, text='−30 秒', anchor='sw', fill='#475569', font=self.theme.table)
        c.create_text(right, h-2, text='现在', anchor='se', fill='#475569', font=self.theme.table)

    def update_tip(self, data):
        for name, picture in self.tip_pictures.items():
            hold = self.watch_tip_hold(picture, (data.get('tip_holds') or {}).get(name))
            raw = (data.get('tip_readings') or {}).get(name)
            reading = hold['values'] if hold else raw or {}
            uv, edge = reading.get('tip_uv'), reading.get('edge_width_px')
            target = (data.get('target_uv') or {}).get(name)
            label = HOLD_TEXT if hold else '已识别' if uv else '未识别' if raw else '等待针尖'
            if uv:
                label += f'　({uv[0]:.2f}, {uv[1]:.2f}) px'
            if edge is not None:
                label += f'　边缘 {edge:.2f} px'
            if target:
                label += f'　基准 ({target[0]:.2f}, {target[1]:.2f}) px'
                if uv and not hold:
                    label += f'　像素误差 ({target[0] - uv[0]:+.2f}, {target[1] - uv[1]:+.2f}) px'
            self.tip_readouts[name].config(text=label, fg=HOLD_FG if hold else INK if uv or not raw else COLORS['red'])
        key = json.dumps([data, self.tip_pending, getattr(self, 'tip_command_message', '')], ensure_ascii=False, default=str)
        if key == self.cache.get('tip'): return
        self.cache['tip'] = key
        self.tiptable.delete(*self.tiptable.get_children())
        for row in data.get('rounds', []):
            self.tiptable.insert('', 'end', values=(row.get('iteration') or '—', row.get('stage') or '—', tooltip_pixels(row.get('pixels')), tooltip_deviation(row.get('deviation_mm'), compact=True), tooltip_vector(row.get('delta'), signed=True, compact=True), tooltip_vector(row.get('target'), compact=True), '是' if row.get('click') else '否', tooltip_time(row.get('confirmed_at'))))
        phase = data.get('phase', 'idle'); tool = data.get('tool')
        self.tip_plc_id.config(text=f"40905={data.get('plc_tool_id', '—')}")
        self.tip_heading.config(text=f'当前：工具{tool}（PLC 功能码指定）' if tool else '当前：等待 PLC 指定', bg='#2563eb' if tool == 1 else '#d56713' if tool == 2 else COLORS['gray'])
        warning = data.get('camera_settings_warning')
        drift = data.get('camera_drift')
        drift_text = tooltip_camera_drift(drift)
        drift_warning = (drift.get('warning') or '相机漂移较大，建议检查相机固定并重建基准') if isinstance(drift, dict) and drift.get('large_drift') else None
        banner_warning = warning or (f"{drift_warning}　{data.get('message')}" if drift_warning and data.get('message') else drift_warning)
        completed = phase == 'done' or (phase == 'wait130' and data.get('auto_confirmed'))
        self.tip_message.config(text=getattr(self, 'tip_command_message', '') or ('上一条命令处理中' if self.tip_pending else banner_warning or data.get('message')) or '等待 PLC 100/110', fg=COLORS['red'] if getattr(self, 'tip_command_message', '') else COLORS['yellow'] if banner_warning else COLORS['red'] if phase in ('limit','fail') else COLORS['green'] if completed else INK)
        quality_warning = data.get('quality_warning')
        for name, button in self.tip_buttons.items():
            enabled = (name == 'tooltip_confirm_move' and phase in ('probe','confirm_move')
                       or name == 'tooltip_confirm_result' and phase == 'in_range'
                       or name == 'tooltip_click' and phase in ('starting','wait_plc','probe','confirm_move','in_range','limit','click_failed')
                       or name == 'tooltip_abort' and phase in ('probe','confirm_move','in_range','limit','click_failed'))
            button.config(state='normal' if enabled and not self.tip_pending else 'disabled')
        rounds = data.get('rounds') or []
        waiting = phase in ('starting', 'probe', 'confirm_move', 'in_range', 'limit', 'clicking', 'click_failed')
        number = len(rounds) + int(waiting) if rounds or waiting else None
        xyz = lambda value, signed=False: tooltip_vector(value, signed=signed, labels='XYZ')
        heading = (f'第 {number or len(rounds) + 1} 轮（已失败）' if phase == 'fail'
                   else f'第 {number} 轮' if number else '等待会话')
        jacobian_text = tooltip_quality(data.get('jacobian_status'), data.get('jacobian_quality'))
        if data.get('jacobian_rejection'):
            jacobian_text = f"待探测（{data['jacobian_rejection']}）"
        self.tip_details.config(text=(heading + '\n') +
            f"{tooltip_deviation(data.get('deviation_mm'))}\n"
            f"Δ {xyz(data.get('delta'), True)} mm　目标 {xyz(data.get('target'))}\n"
            f"累计相对 P0：{xyz(data.get('cumulative'), True)} mm　手动点击：{'是' if data.get('click') is True else '否' if data.get('click') is False else '—'}\n"
            f"雅可比：{jacobian_text}\n"
            f"旧补偿：{xyz(data.get('old_compensation'), True)} mm\n"
            f"新补偿：{xyz(data.get('new_compensation'), True)} mm\n"
            f"补偿差值：{xyz(data.get('compensation_difference'), True)} mm"
            + (f"\n{drift_text}" if drift_text else "")
            + (f"\n质量提示：{quality_warning}" if quality_warning else ""))


    def draw_plan(self, points, count, origin_z=None):
        key = (str(points), count, origin_z, self.plan.winfo_width(), self.plan.winfo_height())
        if self.cache.get('plan') == key: return
        self.cache['plan'] = key
        self.plan.delete('all')
        if not points:
            self.plan.create_text(12, 12, text='暂无计划点', fill=MUTED, anchor='nw', font=self.theme.body)
            return
        try:
            layers = {}
            for index, point in enumerate(points):
                z = round(float(point[2]), 6)
                layers.setdefault(z, []).append((index, float(point[0]), float(point[1])))
            levels = sorted(layers)
            base = float(origin_z) if origin_z is not None else levels[len(levels) // 2]
            center = min(levels, key=lambda value: abs(value - base))
            outer = [z for z in levels if z != center]
            width = max(120, self.plan.winfo_width()); height = max(100, self.plan.winfo_height())
            top_height = height * .48
            slots = [(center, 0, 0, width, top_height)]
            slot_width = width / 4
            for slot, z in enumerate(outer[:4]):
                slots.append((z, slot * slot_width, top_height, (slot + 1) * slot_width, height))
            for z, left, top, right, bottom in slots:
                group = layers[z]
                done = sum(index < count - 1 for index, _, _ in group)
                offset = z - base
                ztext = '0' if abs(offset) < 1e-6 else f'{offset:+g}'
                self.plan.create_rectangle(left + 2, top + 2, right - 2, bottom - 2, outline=BORDER)
                self.plan.create_text(left + 8, top + 5, text=f'Z{ztext} · {done}/{len(group)}',
                                      fill=INK, anchor='nw', font=self.theme.table)
                xs = [p[1] for p in group]; ys = [p[2] for p in group]
                # 点中心始终留出边距，外圈也不会被小图裁剪。
                x0, x1 = left + 12, max(left + 12, right - 12)
                y0, y1 = top + 29, max(top + 29, bottom - 12)
                seen = {}
                for index, x, y in group:
                    px = (x0 + x1) / 2 if max(xs) == min(xs) else x0 + (x1-x0) * (x-min(xs))/(max(xs)-min(xs))
                    py = (y0 + y1) / 2 if max(ys) == min(ys) else y0 + (y1-y0) * (y-min(ys))/(max(ys)-min(ys))
                    occurrence = seen.get((x, y), 0); seen[(x, y)] = occurrence + 1
                    px = max(x0, min(x1, px + (occurrence % 3 - 1) * 4 if occurrence else px))
                    py = max(y0, min(y1, py + (occurrence // 3) * 4))
                    current = index == count - 1
                    color = COLORS['green' if index < count - 1 else 'blue' if current else 'gray']
                    self.plan.create_oval(px-4, py-4, px+4, py+4,
                                          fill=color if index < count - 1 or current else WHITE,
                                          outline=color, width=2)
                    if current:
                        self.plan.create_oval(px-7, py-7, px+7, py+7, outline=color, width=1)
        except (TypeError, ValueError, IndexError, OverflowError):
            logger.warning('相机标定计划点格式无效', exc_info=True)

    def run(self):
        self.root.mainloop()
