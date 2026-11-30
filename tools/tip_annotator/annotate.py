#!/usr/bin/python3
"""本地针尖与标准尖标注工具。"""
import argparse
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox, font
from pathlib import Path
from PIL import Image, ImageDraw, ImageTk
from core import CONE, derive_cone, load, save, paths
from viewport import (
    build_pyramid,
    image_to_screen,
    make_label_luts,
    render_viewport_image,
    screen_to_image,
)

CLASSES = {1: '黑胶', 2: '针身', 3: '针尖', CONE: '标准尖'}
COLORS = {1: '#ef4444', 2: '#22c55e', 3: '#3b82f6', CONE: '#a78bfa'}

WHEEL_DEBOUNCE_MS = 30
WHEEL_MAX_WAIT_MS = 60
PAN_THROTTLE_MS = 30
PAN_FINE_DELAY_MS = 80
COALESCE_DELAY_MS = 30


class App:
    def __init__(self, root, directory):
        self.root = root
        self.files = sorted(p for p in Path(directory).rglob('*') if p.is_file() and p.suffix.lower() == '.png' and 'annotations' not in p.relative_to(directory).parts)
        if not self.files: raise ValueError('目录中没有 PNG 图片')
        self.directory = Path(directory); self.index = 0; self.doc = None; self.dirty = False
        self.zoom = 1.; self.ox = self.oy = 0; self.pan = None; self.stroke = []; self.poly = []; self.result = {}
        self.cone = {}; self.manual_field = 'manual'
        self._pyramid_source = None
        self._pyramid = None
        self._lut_cache = None
        self._render_after_id = None
        self._pan_rough_id = None
        self._burst_render_ts = None
        self._last_canvas_size = None
        self.cls = tk.IntVar(value=1); self.tool = tk.StringVar(value='brush'); self.size = tk.IntVar(value=8)
        self.alpha = tk.IntVar(value=45); self.visible = tk.BooleanVar(value=True); self.threshold = tk.IntVar(value=127); self.enabled = tk.BooleanVar(value=False)
        root.title('针尖与标准尖标注工具'); root.geometry('1400x850')
        families = set(font.families(root))
        for name in ('Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'Microsoft YaHei', 'SimHei'):
            if name in families:
                font.nametofont('TkDefaultFont').configure(family=name, size=10); font.nametofont('TkTextFont').configure(family=name, size=10); break
        main = ttk.Frame(root); main.pack(fill='both', expand=True)
        side = ttk.Frame(main, width=255); side.pack(side='left', fill='y'); side.pack_propagate(False)
        ttk.Label(side, text='图片列表（✓ 已标注）').pack(anchor='w', padx=6, pady=4)
        self.listbox = tk.Listbox(side, exportselection=False); self.listbox.pack(fill='both', expand=True, padx=5)
        self.listbox.bind('<<ListboxSelect>>', self.select)
        ttk.Button(side, text='复制上一张标注到本张', command=self.copy_previous).pack(fill='x', padx=5, pady=5)
        right = ttk.Frame(main); right.pack(side='left', fill='both', expand=True)
        bar = ttk.Frame(right); bar.pack(fill='x')
        for value, name in CLASSES.items():
            ttk.Radiobutton(bar, text=f'{name} ({value})', variable=self.cls, value=value,
                            command=lambda v=value: self.set_class(v)).pack(side='left')
        for text, value in [('画笔 B', 'brush'), ('橡皮 E', 'erase'), ('多边形 P', 'polygon'), ('人工点 T / Shift+T', 'manual')]:
            ttk.Radiobutton(bar, text=text, variable=self.tool, value=value,
                            command=lambda v=value: self.set_tool(v)).pack(side='left')
        ttk.Button(bar, text='清除人工点', command=self.clear_manual).pack(side='left')
        ttk.Button(bar, text='清除当前类别', command=self.clear_class).pack(side='left')
        ttk.Button(bar, text='清除本张全部', command=self.clear_all).pack(side='left')
        controls = ttk.Frame(right); controls.pack(fill='x')
        ttk.Button(controls, text='适应窗口', command=self.fit).pack(side='left')
        ttk.Label(controls, text='笔尺寸').pack(side='left'); ttk.Spinbox(controls, from_=1, to=60, width=4, textvariable=self.size).pack(side='left')
        ttk.Checkbutton(controls, text='阈值辅助', variable=self.enabled, command=self.settings).pack(side='left')
        ttk.Label(controls, text='阈值').pack(side='left'); ttk.Scale(controls, from_=0, to=255, variable=self.threshold, command=lambda _: self.settings()).pack(side='left', fill='x', expand=True)
        ttk.Label(controls, textvariable=self.threshold, width=4).pack(side='left')
        ttk.Checkbutton(controls, text='显示叠加 H', variable=self.visible, command=self.render).pack(side='left')
        ttk.Label(controls, text='透明度').pack(side='left'); ttk.Scale(controls, from_=0, to=100, variable=self.alpha, command=lambda _: self._schedule_coalesced_render()).pack(side='left', fill='x', expand=True)
        self.canvas = tk.Canvas(right, bg='#242424', highlightthickness=0); self.canvas.pack(fill='both', expand=True)
        self.status = tk.StringVar(); ttk.Label(right, textvariable=self.status, anchor='w').pack(fill='x')
        self.canvas.bind('<Configure>', self._on_configure); self.canvas.bind('<MouseWheel>', self.wheel)
        self.canvas.bind('<Button-4>', lambda e: self.wheel(e, 1)); self.canvas.bind('<Button-5>', lambda e: self.wheel(e, -1))
        self.canvas.bind('<ButtonPress-1>', self.down); self.canvas.bind('<B1-Motion>', self.move); self.canvas.bind('<ButtonRelease-1>', self.up)
        self.canvas.bind('<Double-Button-1>', self.double)
        for b in (2, 3):
            self.canvas.bind(f'<ButtonPress-{b}>', self.pan_start)
            self.canvas.bind(f'<B{b}-Motion>', self.pan_move)
            self.canvas.bind(f'<ButtonRelease-{b}>', self.pan_end)
        self.canvas.bind('<Motion>', self.motion)
        for key, val in [('b','brush'), ('e','erase'), ('p','polygon'), ('t','manual')]: root.bind(key, lambda e, v=val: self.set_tool(v))
        root.bind('<Shift-T>', lambda e: self.set_tool('manual', force_cone=True))
        for i in CLASSES: root.bind(str(i), lambda e, n=i: self.set_class(n))
        root.bind('h', lambda e: (self.visible.set(not self.visible.get()), self.render()))
        root.bind('[', lambda e: self.size.set(max(1, self.size.get()-1))); root.bind(']', lambda e: self.size.set(min(60, self.size.get()+1)))
        root.bind('<Control-z>', lambda e: self.history(False)); root.bind('<Control-y>', lambda e: self.history(True)); root.bind('<Control-s>', lambda e: self.save(force=True))
        root.bind('<Left>', lambda e: self.change(self.index-1)); root.bind('<Right>', lambda e: self.change(self.index+1))
        root.bind('<Return>', lambda e: self.finish_poly()); root.bind('<Escape>', lambda e: self.cancel_polygon())
        root.protocol('WM_DELETE_WINDOW', self.close); self.refresh_list(); self.open_image(0)
        root.after(150, self.fit)

    def _ensure_pyramid(self):
        if self.doc and self._pyramid_source is not self.doc.image:
            self._pyramid_source = self.doc.image
            self._pyramid = build_pyramid(self.doc.image)
        return self._pyramid

    def _get_label_luts(self, alpha_pct):
        if self._lut_cache is None or self._lut_cache[0] != alpha_pct:
            self._lut_cache = (alpha_pct, make_label_luts(COLORS, alpha_pct))
        return self._lut_cache[1]

    def _cancel_scheduled_renders(self):
        if self._render_after_id is not None:
            self.root.after_cancel(self._render_after_id)
            self._render_after_id = None
        if self._pan_rough_id is not None:
            self.root.after_cancel(self._pan_rough_id)
            self._pan_rough_id = None
        self._burst_render_ts = None

    def _run_scheduled_render(self):
        self._render_after_id = None
        self._burst_render_ts = None
        self.render(rough=False)

    def _run_pan_rough_render(self):
        self._pan_rough_id = None
        self.render(rough=True)

    def _schedule_coalesced_render(self, delay_ms=COALESCE_DELAY_MS):
        if self._render_after_id is not None:
            self.root.after_cancel(self._render_after_id)
        self._render_after_id = self.root.after(delay_ms, self._run_scheduled_render)

    def _schedule_wheel_render(self):
        now = time.monotonic()
        if self._render_after_id is not None:
            self.root.after_cancel(self._render_after_id)
        else:
            self._burst_render_ts = now
        if self._burst_render_ts is not None and (now - self._burst_render_ts) * 1000 >= WHEEL_MAX_WAIT_MS:
            self._burst_render_ts = now
            self.render(rough=True)
        self._render_after_id = self.root.after(WHEEL_DEBOUNCE_MS, self._run_scheduled_render)

    def _schedule_pan_render(self):
        if self._pan_rough_id is None:
            self._pan_rough_id = self.root.after(PAN_THROTTLE_MS, self._run_pan_rough_render)
        if self._render_after_id is not None:
            self.root.after_cancel(self._render_after_id)
        self._render_after_id = self.root.after(PAN_FINE_DELAY_MS, self._run_scheduled_render)

    def _on_configure(self, e):
        size = (e.width, e.height)
        if size != self._last_canvas_size:
            self._last_canvas_size = size
            self._schedule_coalesced_render()

    def refresh_list(self):
        self.listbox.delete(0, 'end')
        for p in self.files: self.listbox.insert('end', ('✓ ' if paths(p)[0].exists() else '○ ') + str(p.relative_to(self.directory)))
        self.listbox.selection_set(self.index); self.listbox.see(self.index)
    def select(self, event):
        selected = self.listbox.curselection()
        if selected and selected[0] != self.index: self.change(selected[0])
    def open_image(self, i):
        self.index = i; self.doc = load(self.files[i]); self.threshold.set(self.doc.threshold); self.enabled.set(self.doc.threshold_enabled)
        self._pyramid_source = None; self._ensure_pyramid()
        self.poly = []; self.dirty = False; self.derive(); self.refresh_list(); self.fit()
    def change(self, i):
        if 0 <= i < len(self.files) and i != self.index:
            self.save(); self.open_image(i)
    def save(self, force=False):
        if self.doc and (self.dirty or force):
            self.settings(); save(self.files[self.index], self.doc); self.dirty = False; self.refresh_list()
    def close(self):
        try:
            self._cancel_scheduled_renders()
            self.save()
            self.root.destroy()
        except Exception as e: messagebox.showerror('保存失败', str(e))
    def settings(self):
        if self.doc:
            v = (self.enabled.get(), self.threshold.get())
            if v != (self.doc.threshold_enabled, self.doc.threshold): self.dirty = True
            self.doc.threshold_enabled, self.doc.threshold = v
    def copy_previous(self):
        if self.index == 0: messagebox.showinfo('提示', '没有上一张图片'); return
        previous = load(self.files[self.index-1])
        if previous.labels.size != self.doc.labels.size: messagebox.showerror('无法复制', '图片尺寸不同'); return
        self.doc.copy_annotations(previous); self.dirty = True; self.derive(); self.render()
    def derive(self):
        self.result = self.doc.derive()
        self.cone = derive_cone(self.doc.labels)
    def fit(self):
        if not self.doc: return
        w, h = self.doc.image.size; cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 2 or ch < 2: return
        self.zoom = min(cw/w, ch/h, 16); self.ox = (cw-w*self.zoom)/2; self.oy = (ch-h*self.zoom)/2; self.render()
    def render(self, rough=False):
        if not rough:
            self._cancel_scheduled_renders()
        if not self.doc or self.canvas.winfo_width() < 2: return
        self.canvas.delete('all'); w, h = self.doc.image.size; z = self.zoom
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        alpha_pct = self.alpha.get()
        visible = self.visible.get()
        pyramid = self._ensure_pyramid()
        rendered = render_viewport_image(
            pyramid, self.doc.labels, (cw, ch), self.ox, self.oy, z,
            COLORS, alpha_pct, visible=visible, rough=rough,
            luts=self._get_label_luts(alpha_pct) if visible and alpha_pct > 0 else None,
        )
        if rendered is not None:
            img, (dest_x, dest_y) = rendered
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.create_image(dest_x, dest_y, image=self.photo, anchor='nw')
        show_guides = visible and alpha_pct > 0
        if show_guides and self.result.get('status') == 'ok':
            axis = self.result['axis']; x,y = axis['point']; dx,dy = axis['direction']; length = max(w,h)*2
            sx0, sy0 = image_to_screen(x - dx*length, y - dy*length, self.ox, self.oy, z)
            sx1, sy1 = image_to_screen(x + dx*length, y + dy*length, self.ox, self.oy, z)
            self.canvas.create_line(sx0, sy0, sx1, sy1, fill='yellow', dash=(5,4))
            self.marker(self.result['farthest_tip'], 'cyan', False); self.marker(self.result['tool_tip'], 'yellow', True)
        if show_guides:
            if self.doc.manual: self.marker(self.doc.manual, '#ff80ff', True)
            if self.cone.get('status') == 'ok' or self.doc.cone_manual:
                self.draw_cone_guides(cw, ch)
        if self.poly:
            coords = [v for x,y in self.poly for v in image_to_screen(x, y, self.ox, self.oy, z)]
            if len(coords) >= 4: self.canvas.create_line(*coords, fill='white', width=2)
        self.motion_status(None)
    def draw_cone_guides(self, width, height):
        overlay = Image.new('RGBA', (width, height))
        draw = ImageDraw.Draw(overlay)
        alpha = round(self.alpha.get()*255/100)
        cyan = (0, 210, 230, alpha)
        yellow = (255, 238, 0, alpha)
        orange = (255, 125, 0, alpha)
        purple = (158, 65, 235, alpha)
        z = self.zoom

        def screen(point):
            return image_to_screen(point[0], point[1], self.ox, self.oy, z)

        if self.cone.get('status') == 'ok':
            vx, vy = screen(self.cone['vertex'])
            for name in ('left_side', 'right_side'):
                side = self.cone[name]
                y = side['bottom_y']
                draw.line(((vx, vy), screen((side['slope']*y+side['intercept'], y))),
                          fill=cyan, width=2)
            dx, dy = self.cone['axis']['direction']
            # Limit the dash loop to the portion of the axis on the canvas.
            if abs(dy) > 1e-9:
                end = min(height, self.oy+(self.doc.image.height-1)*z)
                for y in range(max(0, round(vy)), round(end), 9):
                    y1 = min(y+5, end)
                    draw.line((vx+(y-vy)*dx/dy, y, vx+(y1-vy)*dx/dy, y1), fill=yellow, width=2)
            draw.ellipse((vx-4, vy-4, vx+4, vy+4), outline=cyan, width=2)
            x, y = screen(self.cone['tip'])
            half = max(13, self.cone['platform_width_px']*z/2)
            draw.line((x+dy*half, y-dx*half, x-dy*half, y+dx*half), fill=orange, width=2)
            draw.line((x-7, y, x+7, y), fill=orange, width=2)
            draw.line((x, y-7, x, y+7), fill=orange, width=2)
        if self.doc.cone_manual:
            x, y = screen(self.doc.cone_manual)
            draw.line(((x-10, y), (x, y-10), (x+10, y), (x, y+10), (x-10, y)),
                      fill=purple, width=2)
        bbox = overlay.getbbox()
        if bbox is None:
            self.cone_photo = None
            return
        if bbox != (0, 0, width, height):
            overlay = overlay.crop(bbox)
        self.cone_photo = ImageTk.PhotoImage(overlay)
        self.canvas.create_image(bbox[0], bbox[1], image=self.cone_photo, anchor='nw')
    def marker(self, p, color, cross):
        x, y = image_to_screen(p[0], p[1], self.ox, self.oy, self.zoom)
        if cross:
            self.canvas.create_line(x-8,y,x+8,y,fill=color,width=2); self.canvas.create_line(x,y-8,x,y+8,fill=color,width=2)
        else: self.canvas.create_oval(x-4,y-4,x+4,y+4,outline=color,width=2)
    def motion_status(self, e):
        pointer = ''
        if e:
            x,y = self.point(e); ix,iy = round(x),round(y)
            if 0 <= ix < self.doc.image.width and 0 <= iy < self.doc.image.height: pointer = f'坐标 ({x:.2f}, {y:.2f}) 灰度 {self.doc.image.getpixel((ix,iy))}  |  '
        r = self.result; tip = r.get('tool_tip')
        needle = f'推导工具尖 ({tip[0]:.2f}, {tip[1]:.2f})' if tip else r.get('status', '')
        cone = self.cone.get('status', '')
        if cone == 'ok':
            x, y = self.cone['tip']
            cone = (f'推导锥尖 ({x:.2f}, {y:.2f})  半锥角 {self.cone["half_angle_deg"]:.2f}°  '
                    f'平台宽 {self.cone["platform_width_px"]:.2f}px')
        target = ''
        if self.tool.get() == 'manual':
            target = '  |  人工点 · ' + ('标准尖' if self.manual_field == 'cone_manual' else '针尖')
        self.status.set(f'{pointer}{needle}  |  {cone}{target}  |  缩放 {self.zoom:.2f}×')
    def motion(self, e): self.motion_status(e)
    def point(self, e): return screen_to_image(e.x, e.y, self.ox, self.oy, self.zoom)
    def wheel(self, e, direction=None):
        factor = 1.25 if (direction or e.delta) > 0 else 1/1.25
        x,y = self.point(e); self.zoom = max(.02, min(16, self.zoom*factor)); self.ox = e.x-x*self.zoom; self.oy = e.y-y*self.zoom
        self.motion_status(e); self._schedule_wheel_render()
    def pan_start(self,e): self.pan = (e.x,e.y,self.ox,self.oy)
    def pan_move(self,e):
        if self.pan is None: return
        new_ox = self.pan[2]+e.x-self.pan[0]; new_oy = self.pan[3]+e.y-self.pan[1]
        dx = new_ox - self.ox; dy = new_oy - self.oy
        self.ox, self.oy = new_ox, new_oy
        if dx or dy: self.canvas.move('all', dx, dy)
        self._schedule_pan_render()
    def pan_end(self, e=None):
        if self.pan is not None:
            moved = (self.ox, self.oy) != (self.pan[2], self.pan[3])
            self.pan = None
            if moved:
                self.render(rough=False)
    def down(self,e):
        p = self.point(e); tool = self.tool.get()
        if tool == 'manual': setattr(self.doc, self.manual_field, list(p)); self.dirty = True; self.render()
        elif tool == 'polygon': self.poly.append(p); self.render()
        else: self.stroke = [p]
    def move(self,e):
        if self.stroke: self.stroke.append(self.point(e))
    def up(self,e):
        if self.stroke:
            self.stroke.append(self.point(e)); self.doc.brush(self.stroke, max(1,min(60,self.size.get())), 0 if self.tool.get() == 'erase' else self.cls.get(), self.enabled.get())
            self.stroke = []; self.dirty = True; self.derive(); self.render()
    def double(self,e):
        if self.tool.get() == 'polygon': self.finish_poly(); return 'break'
    def finish_poly(self):
        if len(self.poly) >= 3:
            self.doc.polygon(self.poly, self.cls.get(), self.enabled.get()); self.dirty = True; self.derive()
        self.poly = []; self.render()
    def cancel_polygon(self): self.poly = []; self.render()
    def set_class(self, value):
        self.cls.set(value)
        self.manual_field = 'cone_manual' if value == CONE else 'manual'
        self.motion_status(None)
    def set_tool(self, tool, force_cone=False):
        self.tool.set(tool)
        self.manual_field = 'cone_manual' if force_cone or self.cls.get() == CONE else 'manual'
        self.cancel_polygon()
    def clear_manual(self):
        setattr(self.doc, self.manual_field, None); self.dirty = True; self.render()
    def clear_class(self):
        value = self.cls.get(); name = CLASSES[value]
        if messagebox.askyesno('确认清除', f'清除本张的{name}标注？', parent=self.root):
            self.doc.clear_class(value); self.dirty = True; self.derive(); self.render()
    def clear_all(self):
        if messagebox.askyesno('确认清除', '清除本张全部标注和人工点？', parent=self.root):
            self.doc.clear_all(); self.dirty = True; self.derive(); self.render()
    def history(self, redo):
        (self.doc.redo if redo else self.doc.undo)(); self.dirty = True; self.derive(); self.render()


def main():
    parser = argparse.ArgumentParser(description='本地针尖与标准尖标注工具'); parser.add_argument('directory', type=Path); args = parser.parse_args()
    if not args.directory.is_dir(): parser.error('图片目录不存在')
    root = tk.Tk()
    try: App(root, args.directory)
    except Exception as e: messagebox.showerror('启动失败', str(e)); root.destroy(); return 1
    root.mainloop(); return 0

if __name__ == '__main__': sys.exit(main())
