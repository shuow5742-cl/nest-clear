#!/usr/bin/env python3
"""生成 A4 料盘专用 V4 标定纸（44 点，255x125 裁切适配 257x127 内腔），508 dpi 渲染并自检。"""
import argparse
import itertools
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from nest_clear.pickaccuracy.layout import (
    V4_C1_XY_MM,
    V4_CAMERA_X_MIN_MM,
    V4_DATE,
    V4_PAPER_CORNER_RADIUS_MM,
    V4_PAPER_LENGTH_MM,
    V4_PAPER_WIDTH_MM,
    V4_PICK_ZONE_X,
    V4_PICK_ZONE_Y,
    V4_TOOL_ZONE_X,
    V4_TOOL_ZONE_Y,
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

# 标定纸裁切框在 A4 横向页面上的原点（左下角 = C1）
CUT_X0 = 25.0
CUT_Y0 = 34.0
CUT_W = V4_PAPER_LENGTH_MM  # 255 mm（沿模组 +Y，适配 257 mm 内腔）
CUT_H = V4_PAPER_WIDTH_MM   # 125 mm（沿模组 -X，适配 127 mm 内腔）
CUT_R = V4_PAPER_CORNER_RADIUS_MM  # 3.7 mm

# 校验尺在 A4 页面上的起点（位于裁切框外余白）
H_RULER_X0, H_RULER_Y0 = 98.5, 14.0
V_RULER_X0, V_RULER_Y0 = 11.0, 46.5

# 配色
COLOR_PICK_FILL = HexColor('#ECF8F0')
COLOR_PICK_EDGE = HexColor('#15803D')
COLOR_TOOL_EDGE = HexColor('#D97706')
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
    """沿两条贴壁基准边每 10 mm 标模组坐标刻度，并绘制 +X/+Y 方向箭头与贴壁提示。"""
    pdf.saveState()
    pdf.setFillColor(COLOR_TICK)
    pdf.setFont('Helvetica', 1.55 * mm)
    # 高 X 基准边（v=0，纸面底边）：标模组 Y 刻度
    y_min_tick = int(np.ceil((V4_C1_XY_MM[1] + 2.0) / 10.0) * 10)
    y_max_tick = int(np.floor((V4_C1_XY_MM[1] + CUT_W - 2.0) / 10.0) * 10)
    for y_mod in range(y_min_tick, y_max_tick + 1, 10):
        px, py = to_page(V4_C1_XY_MM[0], y_mod)
        tick = 2.2 if y_mod % 20 == 0 else 1.4
        line(pdf, px, py, px, py + tick, 0.12, color=COLOR_TICK)
        pdf.drawCentredString(px * mm, (py + 2.6) * mm, str(y_mod))

    # 低 Y 基准边（u=0，纸面左边）：标模组 X 刻度
    x_min_tick = int(np.ceil((V4_C1_XY_MM[0] - CUT_H + 2.0) / 10.0) * 10)
    x_max_tick = int(np.floor((V4_C1_XY_MM[0] - 2.0) / 10.0) * 10)
    for x_mod in range(x_min_tick, x_max_tick + 1, 10):
        px, py = to_page(x_mod, V4_C1_XY_MM[1])
        tick = 2.2 if x_mod % 20 == 0 else 1.4
        line(pdf, px, py, px + tick, py, 0.12, color=COLOR_TICK)
        pdf.drawString((px + 2.6) * mm, (py - 0.55) * mm, str(x_mod))
    pdf.restoreState()

    # 贴壁基准边文字提示
    draw_mixed_text(
        pdf, CUT_X0 + CUT_W / 2, CUT_Y0 + 6.4,
        f'此边贴料盘高X侧壁（X={V4_C1_XY_MM[0]:.2f} mm，底部刻度为模组 Y mm；纸推至 C1 角贴紧两基准壁）',
        2.0, align='center', color=HexColor('#1D2939'),
    )
    pdf.saveState()
    pdf.translate((CUT_X0 + 9.2) * mm, (CUT_Y0 + CUT_H / 2) * mm)
    pdf.rotate(90)
    draw_mixed_text(
        pdf, 0, 0,
        f'此边贴料盘低Y侧壁（Y={V4_C1_XY_MM[1]:.2f} mm，左侧刻度为模组 X mm）',
        2.0, align='center', color=HexColor('#1D2939'),
    )
    pdf.restoreState()

    # C1 原点标记
    draw_mixed_text(
        pdf, CUT_X0 + 2.0, CUT_Y0 + 10.6,
        f'C1 ({V4_C1_XY_MM[0]:.2f}, {V4_C1_XY_MM[1]:.2f})',
        1.65, align='left', color=HexColor('#344054'),
    )

    # 模组坐标方向箭头（放在裁切框右下角空白处）
    ax, ay = CUT_X0 + 239.0, CUT_Y0 + 17.5
    line(pdf, ax, ay, ax + 12.0, ay, 0.35, color=black)
    line(pdf, ax + 12.0, ay, ax + 9.8, ay + 1.1, 0.35, color=black)
    line(pdf, ax + 12.0, ay, ax + 9.8, ay - 1.1, 0.35, color=black)
    draw_mixed_text(pdf, ax + 6.0, ay + 1.5, '+Y', 2.0, align='center')
    line(pdf, ax, ay, ax, ay - 10.0, 0.35, color=black)
    line(pdf, ax, ay - 10.0, ax - 1.1, ay - 7.8, 0.35, color=black)
    line(pdf, ax, ay - 10.0, ax + 1.1, ay - 7.8, 0.35, color=black)
    draw_mixed_text(pdf, ax + 1.8, ay - 9.8, '+X', 2.0, align='left')


def draw_zones(pdf):
    """在裁切区内绘制生产可挑区浅色填充、四边模组坐标及手测双工具范围细虚线。"""
    pdf.saveState()
    clip_path = pdf.beginPath()
    clip_path.roundRect(CUT_X0 * mm, CUT_Y0 * mm, CUT_W * mm, CUT_H * mm, CUT_R * mm)
    pdf.clipPath(clip_path, stroke=0, fill=0)

    # 1. 生产可挑取区（X 75.65~137.78, Y -11.67~195.33）浅绿填充 + 实线边框
    px0, py1 = to_page(V4_PICK_ZONE_X[0], V4_PICK_ZONE_Y[0])
    px1, py0 = to_page(V4_PICK_ZONE_X[1], V4_PICK_ZONE_Y[1])
    pdf.setFillColor(COLOR_PICK_FILL)
    pdf.rect(px0 * mm, py0 * mm, (px1 - px0) * mm, (py1 - py0) * mm, stroke=0, fill=1)
    pdf.setStrokeColor(COLOR_PICK_EDGE)
    pdf.setLineWidth(0.28 * mm)
    pdf.rect(px0 * mm, py0 * mm, (px1 - px0) * mm, (py1 - py0) * mm, stroke=1, fill=0)

    # 2. 手测两把工具可去范围（X 45.78~137.78, Y -11.67~195.33）细虚线
    tx0, ty1 = to_page(V4_TOOL_ZONE_X[0], V4_TOOL_ZONE_Y[0])
    tx1, ty0 = to_page(V4_TOOL_ZONE_X[1], V4_TOOL_ZONE_Y[1])
    pdf.saveState()
    pdf.setStrokeColor(COLOR_TOOL_EDGE)
    pdf.setLineWidth(0.22 * mm)
    pdf.setDash([2.4 * mm, 1.4 * mm])
    pdf.rect(tx0 * mm, ty0 * mm, (tx1 - tx0) * mm, (ty1 - ty0) * mm, stroke=1, fill=0)
    pdf.restoreState()

    # 文字与四边模组坐标标注（置于无测点区域，避免遮挡任何靶点）
    draw_mixed_text(
        pdf, CUT_X0 + CUT_W / 2, CUT_Y0 + 105.0,
        f'工具可去范围（手测，X {V4_TOOL_ZONE_X[0]:.2f}~{V4_TOOL_ZONE_X[1]:.2f}），'
        f'X<{V4_CAMERA_X_MIN_MM:.2f} 部分相机到不了，不能挑',
        2.0, align='center', color=COLOR_TOOL_EDGE,
    )
    draw_mixed_text(pdf, CUT_X0 + 44.0, ty1 + 1.4, f'X={V4_TOOL_ZONE_X[0]:.2f}', 1.75, align='center', color=COLOR_TOOL_EDGE)

    draw_mixed_text(
        pdf, CUT_X0 + CUT_W / 2, CUT_Y0 + 95.5,
        f'可挑取区（相机可到正上方 + 两把工具都可去）：X {V4_PICK_ZONE_X[0]:.2f}~{V4_PICK_ZONE_X[1]:.2f}，'
        f'Y {V4_PICK_ZONE_Y[0]:.2f}~{V4_PICK_ZONE_Y[1]:.2f} mm（4x11=44点，间距 20 mm）',
        1.95, align='center', color=COLOR_PICK_EDGE,
    )
    draw_mixed_text(pdf, CUT_X0 + 244.0, py1 - 1.0, f'X={V4_PICK_ZONE_X[0]:.2f}', 1.75, align='center', color=COLOR_PICK_EDGE)
    draw_mixed_text(pdf, CUT_X0 + 136.0, py0 - 2.8, f'X={V4_PICK_ZONE_X[1]:.2f}', 1.75, align='center', color=COLOR_PICK_EDGE)

    pdf.saveState()
    pdf.translate((px0 - 1.5) * mm, (CUT_Y0 + 100.0) * mm)
    pdf.rotate(90)
    draw_mixed_text(pdf, 0, 0, f'Y={V4_PICK_ZONE_Y[0]:.2f}', 1.75, align='center', color=COLOR_PICK_EDGE)
    pdf.restoreState()

    pdf.saveState()
    pdf.translate((px1 + 2.8) * mm, (CUT_Y0 + 100.0) * mm)
    pdf.rotate(90)
    draw_mixed_text(pdf, 0, 0, f'Y={V4_PICK_ZONE_Y[1]:.2f}', 1.75, align='center', color=COLOR_PICK_EDGE)
    pdf.restoreState()
    pdf.restoreState()


def draw_legend(pdf):
    """在裁切框上方绘制图例。"""
    y = 171.5
    items = [
        (26.0, f'标定纸裁切线 ({CUT_W:.0f}x{CUT_H:.0f}, R{CUT_R:.1f}，适配 {V4_TRAY_LENGTH_MM:.0f}x{V4_TRAY_WIDTH_MM:.0f} 内腔)', COLOR_CUT, None, False),
        (126.0, '可挑取区（相机正上方 + 双工具可去）', COLOR_PICK_EDGE, None, True),
        (206.0, f'工具可去范围（手测，X<{V4_CAMERA_X_MIN_MM:.2f} 不可挑）', COLOR_TOOL_EDGE, (2.4, 1.4), False),
    ]
    for x, label, color, dash, filled in items:
        if filled:
            pdf.saveState()
            pdf.setFillColor(COLOR_PICK_FILL)
            pdf.setStrokeColor(COLOR_PICK_EDGE)
            pdf.setLineWidth(0.25 * mm)
            pdf.rect(x * mm, (y - 0.8) * mm, 6.0 * mm, 2.8 * mm, stroke=1, fill=1)
            pdf.restoreState()
        else:
            line(pdf, x, y + 0.6, x + 7.5, y + 0.6, 0.35, color=color, dash=dash)
        draw_mixed_text(pdf, x + 9.0, y - 0.3, label, 1.9, align='left', color=black)


def draw_targets(pdf, paper_targets):
    """按 V3 样式绘制 44 个靶点（圆环 3.7 mm、十字 10 mm、4 mm ArUco 黑框、T00–T43）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for index, (u, v) in paper_targets.items():
        x, y = CUT_X0 + float(u), CUT_Y0 + float(v)
        # 在圆环与 ArUco 下铺纯白底，避免边界线靠近圆环外沿影响检测
        pdf.saveState()
        pdf.setFillColor(white)
        pdf.circle(x * mm, y * mm, 2.5 * mm, stroke=0, fill=1)
        pdf.rect((x + 4.4) * mm, (y + 4.4) * mm, 5.2 * mm, 5.2 * mm, stroke=0, fill=1)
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
        f'燕窝二代挑取精度标定纸 V4 · 料盘专用 44 点（裁切 {CUT_W:.0f}x{CUT_H:.0f} mm，圆角 R{CUT_R:.1f} mm）',
        3.5, align='center',
    )
    draw_mixed_text(
        pdf, PAGE_W / 2, 189.0,
        f'按 100% 实际尺寸打印，不缩放；先核对横竖 100 mm 校验尺，再沿黑框裁切线剪下放入 {V4_TRAY_LENGTH_MM:.0f}x{V4_TRAY_WIDTH_MM:.0f} mm 内腔，推至 C1 角贴紧两基准壁',
        2.15, align='center',
    )
    draw_mixed_text(
        pdf, PAGE_W / 2, 181.5,
        f'纸厚千分尺 5 点均值填入 pick_accuracy.paper_thickness_mm ｜ 日期：{V4_DATE} ｜ '
        f'C1=({V4_C1_XY_MM[0]:.2f}, {V4_C1_XY_MM[1]:.2f})，纸面 u 沿模组 +Y、v 沿模组 -X',
        2.0, align='center', color=HexColor('#344054'),
    )
    draw_legend(pdf)

    # 裁切区内内容
    draw_zones(pdf)
    draw_tray_ticks_and_axes(pdf)
    draw_targets(pdf, paper_targets)

    # 标定纸外缘裁切线（255x125 mm，四角圆角 R3.7 mm）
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
