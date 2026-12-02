#!/usr/bin/env python3
"""生成 A4 料盘专用 V4 标定纸（44 点），508 dpi 渲染并用生产检测器与校验尺自检。"""
import argparse
import itertools
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from reportlab.lib.colors import Color, HexColor, black, white
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from nest_clear.pickaccuracy.layout import (
    V4_C1_XY_MM,
    V4_DATE,
    V4_GLOBAL_TRAVEL,
    V4_PAPER_CORNER_RADIUS_MM,
    V4_PICK_ZONE_X,
    V4_PICK_ZONE_Y,
    V4_TOOL_OFFSETS_XY,
    V4_TRAY_CORNER_RADIUS_MM,
    V4_TRAY_LENGTH_MM,
    V4_TRAY_WIDTH_MM,
    v4_module_to_paper,
    v4_paper_targets,
)
from nest_clear.tooloffset.detection import detect

PAGE_W, PAGE_H = 297.0, 210.0
DPI = 508
NAME = '燕窝二代_挑取精度标定纸_V4_料盘44点_20261201'
DEFAULT_FONT = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')

# 裁切框在 A4 横向页面上的原点（左下角 = C1）
CUT_X0 = 26.0
CUT_Y0 = 34.0
CUT_W = V4_TRAY_LENGTH_MM  # 250 mm（沿模组 +Y）
CUT_H = V4_TRAY_WIDTH_MM   # 125 mm（沿模组 -X）
CUT_R = V4_PAPER_CORNER_RADIUS_MM  # 3.7 mm

# 校验尺在 A4 页面上的起点（位于裁切框外余白）
H_RULER_X0, H_RULER_Y0 = 98.5, 14.0
V_RULER_X0, V_RULER_Y0 = 12.0, 46.5

# 配色（挑取区浅色填充、各可达边界区分颜色/线型）
COLOR_PICK_FILL = HexColor('#ECF8F0')
COLOR_CAM = HexColor('#2563EB')     # 蓝色：相机可达边界
COLOR_TOOL1 = HexColor('#EA580C')   # 橙色：工具1可达边界
COLOR_TOOL2 = HexColor('#7C3AED')   # 紫色：工具2可达边界
COLOR_PICK_EDGE = HexColor('#15803D')
COLOR_TICK = HexColor('#475467')
COLOR_CUT = black


def _runs(text):
    return [
        ('Helvetica' if ascii_text else 'CJK', ''.join(chars))
        for ascii_text, chars in itertools.groupby(
            text, key=lambda ch: ch.isascii() or ch in ('·', '−', '±')
        )
    ]


def draw_mixed_text(pdf, x_mm, y_mm, text, size_mm, align='left', color=black):
    pdf.saveState()
    pdf.setFillColor(color)
    runs = _runs(text)
    size_pt = size_mm * mm
    width = sum(pdfmetrics.stringWidth(s, font, size_pt) for font, s in runs)
    if align == 'center':
        start_x = x_mm * mm - width / 2
    elif align == 'right':
        start_x = x_mm * mm - width
    else:
        start_x = x_mm * mm
    cursor = pdf.beginText(start_x, y_mm * mm)
    for font, part in runs:
        cursor.setFont(font, size_pt)
        cursor.textOut(part)
    pdf.drawText(cursor)
    pdf.restoreState()


def line(pdf, x1, y1, x2, y2, width_mm, color=black, dash=None):
    pdf.saveState()
    pdf.setStrokeColor(color)
    pdf.setLineWidth(width_mm * mm)
    if dash:
        pdf.setDash([d * mm for d in dash])
    pdf.line(x1 * mm, y1 * mm, x2 * mm, y2 * mm)
    pdf.restoreState()


def to_page(x_mod, y_mod):
    u, v = v4_module_to_paper(x_mod, y_mod)
    return CUT_X0 + u, CUT_Y0 + v


def clip_rect_to_tray(x_bounds, y_bounds):
    """将模组 XY 矩形裁剪到料盘内腔 [32.78, 157.78] x [-36.67, 213.33]，返回纸面 (u0, v0, u1, v1)。"""
    tray_x0, tray_x1 = V4_C1_XY_MM[0] - V4_TRAY_WIDTH_MM, V4_C1_XY_MM[0]
    tray_y0, tray_y1 = V4_C1_XY_MM[1], V4_C1_XY_MM[1] + V4_TRAY_LENGTH_MM
    x0, x1 = max(x_bounds[0], tray_x0), min(x_bounds[1], tray_x1)
    y0, y1 = max(y_bounds[0], tray_y0), min(y_bounds[1], tray_y1)
    if x0 >= x1 or y0 >= y1:
        return None
    u0, v1 = v4_module_to_paper(x0, y0)
    u1, v0 = v4_module_to_paper(x1, y1)
    return (CUT_X0 + u0, CUT_Y0 + v0, CUT_X0 + u1, CUT_Y0 + v1)


def ruler(pdf, x, y, vertical=False):
    line(pdf, x, y, x if vertical else x + 100, y + 100 if vertical else y, 0.14)
    pdf.saveState()
    pdf.setFillColor(black)
    pdf.setFont('Helvetica', 1.8 * mm)
    for i in range(101):
        tick = 2.6 if i % 10 == 0 else 1.7 if i % 5 == 0 else 0.9
        if vertical:
            line(pdf, x, y + i, x + tick, y + i, 0.12)
        else:
            line(pdf, x + i, y, x + i, y + tick, 0.12)
        if i % 10 == 0:
            if vertical:
                pdf.drawString((x + 3.0) * mm, (y + i - 0.6) * mm, str(i))
            else:
                pdf.drawCentredString((x + i) * mm, (y - 2.6) * mm, str(i))
    if vertical:
        pdf.drawString((x - 1.0) * mm, (y + 103.5) * mm, '100 mm')
    else:
        pdf.drawCentredString((x + 50.0) * mm, (y + 4.4) * mm, '100 mm')
    pdf.restoreState()


def draw_tray_ticks_and_axes(pdf):
    """沿两条基准边每 10 mm 标模组坐标刻度，并绘制 +X/+Y 模组方向箭头与贴壁文字。"""
    pdf.saveState()
    pdf.setFillColor(COLOR_TICK)
    pdf.setFont('Helvetica', 1.55 * mm)
    # 高 X 基准边（v=0，纸面底边）：标模组 Y 刻度
    y_min_tick = int(np.ceil((V4_C1_XY_MM[1] + 2.0) / 10.0) * 10)
    y_max_tick = int(np.floor((V4_C1_XY_MM[1] + V4_TRAY_LENGTH_MM - 2.0) / 10.0) * 10)
    for y_mod in range(y_min_tick, y_max_tick + 1, 10):
        px, py = to_page(V4_C1_XY_MM[0], y_mod)
        tick = 2.2 if y_mod % 20 == 0 else 1.4
        line(pdf, px, py, px, py + tick, 0.12, color=COLOR_TICK)
        if y_mod % 10 == 0:
            pdf.drawCentredString(px * mm, (py + 2.6) * mm, str(y_mod))

    # 低 Y 基准边（u=0，纸面左边）：标模组 X 刻度
    x_min_tick = int(np.ceil((V4_C1_XY_MM[0] - V4_TRAY_WIDTH_MM + 2.0) / 10.0) * 10)
    x_max_tick = int(np.floor((V4_C1_XY_MM[0] - 2.0) / 10.0) * 10)
    for x_mod in range(x_min_tick, x_max_tick + 1, 10):
        px, py = to_page(x_mod, V4_C1_XY_MM[1])
        tick = 2.2 if x_mod % 20 == 0 else 1.4
        line(pdf, px, py, px + tick, py, 0.12, color=COLOR_TICK)
        pdf.drawString((px + 2.6) * mm, (py - 0.55) * mm, str(x_mod))
    pdf.restoreState()

    # 基准边文字提示
    draw_mixed_text(
        pdf, CUT_X0 + CUT_W / 2, CUT_Y0 + 6.2,
        f'此边贴料盘高X侧壁（X={V4_C1_XY_MM[0]:.2f} mm，底部刻度为模组 Y mm）',
        2.1, align='center', color=HexColor('#1D2939'),
    )
    pdf.saveState()
    pdf.translate((CUT_X0 + 9.2) * mm, (CUT_Y0 + CUT_H / 2) * mm)
    pdf.rotate(90)
    draw_mixed_text(
        pdf, 0, 0,
        f'此边贴料盘低Y侧壁（Y={V4_C1_XY_MM[1]:.2f} mm，左侧刻度为模组 X mm）',
        2.1, align='center', color=HexColor('#1D2939'),
    )
    pdf.restoreState()

    # C1 原点标记
    draw_mixed_text(
        pdf, CUT_X0 + 2.0, CUT_Y0 + 10.2,
        f'C1 ({V4_C1_XY_MM[0]:.2f}, {V4_C1_XY_MM[1]:.2f})',
        1.7, align='left', color=HexColor('#344054'),
    )

    # 模组坐标方向箭头（放在裁切框内上方空白区，远离测点）
    ax, ay = CUT_X0 + 36.0, CUT_Y0 + 114.5
    # +Y 向右
    line(pdf, ax, ay, ax + 18.0, ay, 0.35, color=black)
    line(pdf, ax + 18.0, ay, ax + 15.5, ay + 1.3, 0.35, color=black)
    line(pdf, ax + 18.0, ay, ax + 15.5, ay - 1.3, 0.35, color=black)
    draw_mixed_text(pdf, ax + 19.2, ay - 0.8, '+Y (模组)', 2.1, align='left')
    # +X 向下
    line(pdf, ax, ay, ax, ay - 14.0, 0.35, color=black)
    line(pdf, ax, ay - 14.0, ax - 1.3, ay - 11.5, 0.35, color=black)
    line(pdf, ax, ay - 14.0, ax + 1.3, ay - 11.5, 0.35, color=black)
    draw_mixed_text(pdf, ax + 1.8, ay - 14.2, '+X (模组)', 2.1, align='left')


def draw_zones(pdf):
    """在裁切区内绘制挑取区浅色填充及相机/工具1/工具2可达边界与坐标标注。"""
    (gx0, gx1), (gy0, gy1), _ = V4_GLOBAL_TRAVEL
    (t1x, t1y), (t2x, t2y) = V4_TOOL_OFFSETS_XY
    cam_rect = clip_rect_to_tray((gx0, gx1), (gy0, gy1))
    t1_rect = clip_rect_to_tray((gx0 - t1x, gx1 - t1x), (gy0 - t1y, gy1 - t1y))
    t2_rect = clip_rect_to_tray((gx0 - t2x, gx1 - t2x), (gy0 - t2y, gy1 - t2y))
    pick_rect = clip_rect_to_tray(V4_PICK_ZONE_X, V4_PICK_ZONE_Y)

    # 裁剪到圆角料盘内腔
    pdf.saveState()
    clip_path = pdf.beginPath()
    clip_path.roundRect(CUT_X0 * mm, CUT_Y0 * mm, CUT_W * mm, CUT_H * mm, CUT_R * mm)
    pdf.clipPath(clip_path, stroke=0, fill=0)

    # 1. 挑取区浅色填充
    if pick_rect:
        x0, y0, x1, y1 = pick_rect
        pdf.setFillColor(COLOR_PICK_FILL)
        pdf.rect(x0 * mm, y0 * mm, (x1 - x0) * mm, (y1 - y0) * mm, stroke=0, fill=1)

    # 2. 相机可达边界（料盘内可见边为 X=75.65）
    if cam_rect:
        x0, y0, x1, y1 = cam_rect
        line(pdf, x0, y1, x1, y1, 0.25, color=COLOR_CAM, dash=(3.0, 1.5))
        draw_mixed_text(pdf, CUT_X0 + 242.5, y1 - 2.5, f'相机 X>={gx0:.2f}', 1.75, align='center', color=COLOR_CAM)

    # 3. 工具1可达边界（X=46.30, X=140.65, Y=196.97）
    if t1_rect:
        x0, y0, x1, y1 = t1_rect
        line(pdf, x0, y1, x1, y1, 0.22, color=COLOR_TOOL1, dash=(2.0, 1.2))
        line(pdf, x0, y0, x1, y0, 0.22, color=COLOR_TOOL1, dash=(2.0, 1.2))
        line(pdf, x1, y0, x1, y1, 0.22, color=COLOR_TOOL1, dash=(2.0, 1.2))
        draw_mixed_text(pdf, CUT_X0 + 96.0, y1 - 2.4, f'工具1 X>={gx0 - t1x:.2f}', 1.7, align='left', color=COLOR_TOOL1)
        draw_mixed_text(pdf, CUT_X0 + 178.0, y0 - 2.4, f'工具1 X<={gx1 - t1x:.2f}', 1.7, align='center', color=COLOR_TOOL1)
        pdf.saveState()
        pdf.translate((x1 + 2.5) * mm, (CUT_Y0 + 100.0) * mm)
        pdf.rotate(90)
        draw_mixed_text(pdf, 0, 0, f'工具1 Y<={gy1 - t1y:.2f}', 1.7, align='center', color=COLOR_TOOL1)
        pdf.restoreState()

    # 4. 工具2可达边界（X=45.65, X=140.00, Y=-13.49）
    if t2_rect:
        x0, y0, x1, y1 = t2_rect
        line(pdf, x0, y1, x1, y1, 0.22, color=COLOR_TOOL2, dash=(3.5, 1.2, 0.8, 1.2))
        line(pdf, x0, y0, x1, y0, 0.22, color=COLOR_TOOL2, dash=(3.5, 1.2, 0.8, 1.2))
        line(pdf, x0, y0, x0, y1, 0.22, color=COLOR_TOOL2, dash=(3.5, 1.2, 0.8, 1.2))
        draw_mixed_text(pdf, CUT_X0 + 170.0, y1 + 1.0, f'工具2 X>={gx0 - t2x:.2f}', 1.7, align='left', color=COLOR_TOOL2)
        draw_mixed_text(pdf, CUT_X0 + 98.0, y0 - 3.6, f'工具2 X<={gx1 - t2x:.2f}', 1.7, align='center', color=COLOR_TOOL2)
        pdf.saveState()
        pdf.translate((x0 - 1.3) * mm, (CUT_Y0 + 98.0) * mm)
        pdf.rotate(90)
        draw_mixed_text(pdf, 0, 0, f'工具2 Y>={gy0 - t2y:.2f}', 1.7, align='center', color=COLOR_TOOL2)
        pdf.restoreState()

    # 5. 挑取区文字标注（放在上方无测点区）
    draw_mixed_text(
        pdf, CUT_X0 + 150.0, CUT_Y0 + 98.0,
        f'挑取区（浅绿填充）：X {V4_PICK_ZONE_X[0]:.2f}~{V4_PICK_ZONE_X[1]:.2f}，'
        f'Y {V4_PICK_ZONE_Y[0]:.2f}~{V4_PICK_ZONE_Y[1]:.2f} mm（4x11=44点，间距 20 mm）',
        2.0, align='center', color=COLOR_PICK_EDGE,
    )
    pdf.restoreState()


def draw_legend(pdf):
    """在裁切框上方绘制图例。"""
    y = 171.5
    items = [
        (30.0, '料盘内腔裁切线 (250x125, R3.7)', COLOR_CUT, None, False),
        (92.0, '相机可达边界', COLOR_CAM, (3.0, 1.5), False),
        (134.0, '工具1可达边界', COLOR_TOOL1, (2.0, 1.2), False),
        (178.0, '工具2可达边界', COLOR_TOOL2, (3.5, 1.2, 0.8, 1.2), False),
        (224.0, '挑取区（三者重叠）', COLOR_PICK_EDGE, None, True),
    ]
    for x, label, color, dash, filled in items:
        if filled:
            pdf.saveState()
            pdf.setFillColor(COLOR_PICK_FILL)
            pdf.setStrokeColor(COLOR_PICK_EDGE)
            pdf.setLineWidth(0.2 * mm)
            pdf.rect(x * mm, (y - 0.8) * mm, 6.0 * mm, 2.8 * mm, stroke=1, fill=1)
            pdf.restoreState()
        else:
            line(pdf, x, y + 0.6, x + 7.5, y + 0.6, 0.35, color=color, dash=dash)
        draw_mixed_text(pdf, x + 9.0, y - 0.3, label, 2.0, align='left', color=black)


def draw_targets(pdf, paper_targets):
    """按 V3 样式绘制 44 个靶点（圆环 3.7 mm、十字 10 mm、4 mm ArUco 黑框、T00–T43）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for index, (u, v) in paper_targets.items():
        x, y = CUT_X0 + float(u), CUT_Y0 + float(v)
        # 在靶点圆环/十字外圈铺一层极浅纯白底环，避免边界线恰好擦过圆环外沿影响 Canny 拟合
        pdf.saveState()
        pdf.setFillColor(white)
        pdf.circle(x * mm, y * mm, 2.5 * mm, stroke=0, fill=1)
        pdf.restoreState()

        pdf.saveState()
        pdf.setStrokeColor(black)
        pdf.setFillColor(black)
        pdf.setLineWidth(0.3 * mm)
        pdf.circle(x * mm, y * mm, 1.85 * mm, stroke=1, fill=0)
        line(pdf, x - 5.0, y, x + 5.0, y, 0.1)
        line(pdf, x, y - 5.0, x, y + 5.0, 0.1)
        marker = cv2.aruco.generateImageMarker(dictionary, index, 6)
        cell = 4.0 / 6.0
        # 给 ArUco 留白边，防止周边线条紧贴黑框
        pdf.setFillColor(white)
        pdf.rect((x + 4.4) * mm, (y + 4.4) * mm, 5.2 * mm, 5.2 * mm, stroke=0, fill=1)
        pdf.setFillColor(black)
        ink = pdf.beginPath()
        for row, col in np.argwhere(marker == 0):
            ink.rect((x + 5.0 + col * cell) * mm, (y + 9.0 - (row + 1) * cell) * mm, cell * mm, cell * mm)
        pdf.drawPath(ink, stroke=0, fill=1)
        pdf.setFont('Helvetica', 2.0 * mm)
        pdf.drawString((x - 5.0) * mm, (y - 7.8) * mm, f'T{index:02d}')
        pdf.restoreState()


def draw(path, font_path, paper_targets):
    pdfmetrics.registerFont(TTFont('CJK', str(font_path)))
    pdf = canvas.Canvas(str(path), pagesize=(PAGE_W * mm, PAGE_H * mm), pageCompression=1)
    pdf.setTitle(NAME)

    # 标题与说明（裁切线外上方）
    draw_mixed_text(
        pdf, PAGE_W / 2, 197.0,
        f'燕窝二代挑取精度标定纸 V4 · 料盘专用 44 点（{V4_TRAY_LENGTH_MM:.0f}x{V4_TRAY_WIDTH_MM:.0f} mm，圆角 R{CUT_R:.1f} mm）',
        3.6, align='center',
    )
    draw_mixed_text(
        pdf, PAGE_W / 2, 189.0,
        '按 100% 实际尺寸打印，不缩放；打印后先用尺核对横竖 100 mm 校验尺，再沿黑框裁切线剪下放入料盘内腔',
        2.3, align='center',
    )
    (t1x, t1y), (t2x, t2y) = V4_TOOL_OFFSETS_XY
    draw_mixed_text(
        pdf, PAGE_W / 2, 181.5,
        f'纸厚千分尺 5 点均值填入 pick_accuracy.paper_thickness_mm ｜ '
        f'工具偏移（{V4_DATE}）：工具1 ({t1x:+.3f}, {t1y:+.3f})  工具2 ({t2x:+.3f}, {t2y:+.3f})（偏移变了需重新出纸）',
        2.05, align='center', color=HexColor('#344054'),
    )
    draw_legend(pdf)

    # 裁切区内内容
    draw_zones(pdf)
    draw_tray_ticks_and_axes(pdf)
    draw_targets(pdf, paper_targets)

    # 料盘内腔外形裁切线（250×125 mm，四角圆角 R3.7 mm）
    pdf.saveState()
    pdf.setStrokeColor(COLOR_CUT)
    pdf.setLineWidth(0.35 * mm)
    pdf.roundRect(CUT_X0 * mm, CUT_Y0 * mm, CUT_W * mm, CUT_H * mm, CUT_R * mm, stroke=1, fill=0)
    pdf.restoreState()

    # 裁切线外横竖 100 mm 校验尺
    ruler(pdf, H_RULER_X0, H_RULER_Y0, vertical=False)
    ruler(pdf, V_RULER_X0, V_RULER_Y0, vertical=True)

    pdf.showPage()
    pdf.save()


def measure_ruler_mm(image, x0_mm, y0_mm, vertical=False):
    """在 508 dpi 灰度图上测量 0 mm 与 100 mm 刻度线中心间距（mm）。"""
    px_per_mm = DPI / 25.4
    h, w = image.shape
    if not vertical:
        # 刻度线位于 y = y0_mm .. y0_mm + 2.6 mm（PDF 原点在左下角，图像原点在左上角）
        row_lo = int(round((PAGE_H - (y0_mm + 2.2)) * px_per_mm))
        row_hi = int(round((PAGE_H - (y0_mm + 0.5)) * px_per_mm))
        centers = []
        for offset_mm in (0.0, 100.0):
            cx = (x0_mm + offset_mm) * px_per_mm
            c0, c1 = max(0, int(cx - 10)), min(w, int(cx + 11))
            prof = 255.0 - image[row_lo:row_hi, c0:c1].mean(axis=0)
            xs = np.arange(c0, c1, dtype=float)
            mask = prof > prof.max() * 0.5
            centers.append(float(np.average(xs[mask], weights=prof[mask])))
        return (centers[1] - centers[0]) / px_per_mm
    col_lo = int(round((x0_mm + 0.5) * px_per_mm))
    col_hi = int(round((x0_mm + 2.2) * px_per_mm))
    centers = []
    for offset_mm in (0.0, 100.0):
        cy = (PAGE_H - (y0_mm + offset_mm)) * px_per_mm
        r0, r1 = max(0, int(cy - 10)), min(h, int(cy + 11))
        prof = 255.0 - image[r0:r1, col_lo:col_hi].mean(axis=1)
        ys = np.arange(r0, r1, dtype=float)
        mask = prof > prof.max() * 0.5
        centers.append(float(np.average(ys[mask], weights=prof[mask])))
    return (centers[0] - centers[1]) / px_per_mm


def verify(pdf, preview, paper_targets):
    subprocess.run(
        ['pdftocairo', '-png', '-r', str(DPI), '-singlefile', str(pdf), str(preview.with_suffix(''))],
        check=True,
    )
    image = cv2.imread(str(preview), cv2.IMREAD_GRAYSCALE)
    targets = detect(image, sheet='v4')
    ids = sorted(t.index for t in targets)
    expected_ids = sorted(paper_targets)
    if ids != expected_ids:
        raise ValueError(f'识别 {len(ids)}/{len(expected_ids)}，缺少 ID {sorted(set(expected_ids) - set(ids))}')

    # 像素中心转 PDF 毫米坐标（原点左下角），再减裁切框左下角 (CUT_X0, CUT_Y0) 得纸面 (u, v)
    measured_px = np.array([t.ring_uv for t in targets])
    page_x = (measured_px[:, 0] + 0.5) * (25.4 / DPI)
    page_y = PAGE_H - (measured_px[:, 1] + 0.5) * (25.4 / DPI)
    uv = np.column_stack((page_x - CUT_X0, page_y - CUT_Y0))
    nominal = np.array([paper_targets[t.index] for t in targets])
    errors = np.linalg.norm(uv - nominal, axis=1)
    worst = int(np.argmax(errors))
    if errors[worst] >= 0.05:
        raise ValueError(f'{targets[worst].label} 圆环中心偏差 {errors[worst]:.5f} mm')

    h_len = measure_ruler_mm(image, H_RULER_X0, H_RULER_Y0, vertical=False)
    v_len = measure_ruler_mm(image, V_RULER_X0, V_RULER_Y0, vertical=True)
    if abs(h_len - 100.0) > 0.05 or abs(v_len - 100.0) > 0.05:
        raise ValueError(f'校验尺偏差过大：横向 {h_len:.4f} mm，竖向 {v_len:.4f} mm')

    print(
        f'{DPI} dpi：识别 {len(ids)}/{len(expected_ids)}；最大圆环中心偏差 '
        f'{errors[worst]:.5f} mm（{targets[worst].label}）；'
        f'校验尺 横向 {h_len:.2f} mm / 竖向 {v_len:.2f} mm（内腔实测圆角 R{V4_TRAY_CORNER_RADIUS_MM:.2f} mm -> 纸圆角 R{CUT_R:.1f} mm）'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path.home() / '文档' / 'CNN')
    parser.add_argument('--font', type=Path, default=DEFAULT_FONT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paper_targets = v4_paper_targets()
    with tempfile.TemporaryDirectory(dir=args.output_dir) as scratch:
        pdf = Path(scratch) / f'{NAME}.pdf'
        preview = Path(scratch) / f'{NAME}_preview.png'
        draw(pdf, args.font, paper_targets)
        verify(pdf, preview, paper_targets)
        for artifact in (pdf, preview):
            path = args.output_dir / artifact.name
            artifact.replace(path)
            print(path)


if __name__ == '__main__':
    main()
