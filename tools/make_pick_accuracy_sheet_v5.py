#!/usr/bin/env python3
"""生成 A4 料盘专用 V5 标定纸（255x125 直角，相对 257x127 内腔每边内缩 1 mm，目标区距内腔边 15/25/25/25，44 点），600 dpi 渲染并自检。"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np
from reportlab.lib.colors import HexColor, black
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from nest_clear.pickaccuracy.layout import (
    TRAY_TARGET_CROSS_HALF_MM,
    TRAY_TARGET_MARKER_MM,
    V5_DATE,
    V5_PAPER_LENGTH_MM,
    V5_PAPER_OFFSET_MM,
    V5_PAPER_WIDTH_MM,
    V5_TARGET_ZONE_UV,
    v5_nominal_targets,
    v5_paper_targets,
    v5_paper_to_module,
)
from nest_clear.tooloffset.detection import detect

PAGE_W, PAGE_H = 297.0, 210.0
DPI = 600
NAME = '燕窝二代_挑取精度标定纸_V5_料盘44点_20261201'

# 料盘内腔 C1 原点（u=0, v=0）在 A4 横向页面上的位置
ORIGIN_X0 = 25.0
ORIGIN_Y0 = 38.0
# 标定纸裁切框相对内腔 C1 每边内缩 V5_PAPER_OFFSET_MM（1.0 mm），对应 u 1..256、v 1..126
CUT_X0 = ORIGIN_X0 + V5_PAPER_OFFSET_MM  # 26.0 mm
CUT_Y0 = ORIGIN_Y0 + V5_PAPER_OFFSET_MM  # 39.0 mm
CUT_W = V5_PAPER_LENGTH_MM               # 255.0 mm（沿模组 +Y / 纸面 u）
CUT_H = V5_PAPER_WIDTH_MM                # 125.0 mm（沿模组 -X / 纸面 v）

# 校验尺在 A4 页面上的起点（位于裁切框外余白）
H_RULER_X0, H_RULER_Y0 = 98.5, 16.0
V_RULER_X0, V_RULER_Y0 = 11.0, 51.5

# 配色
COLOR_ZONE = HexColor('#15803D')
COLOR_MUTED = HexColor('#475467')
COLOR_CUT = black

CJK_RE = re.compile(r'[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]')
TARGET_CARD_MIN_MM = -TRAY_TARGET_CROSS_HALF_MM
TARGET_CARD_MAX_MM = TRAY_TARGET_CROSS_HALF_MM + TRAY_TARGET_MARKER_MM


def line(pdf, x1, y1, x2, y2, width_mm, color=black, dash=None):
    pdf.saveState()
    pdf.setStrokeColor(color)
    pdf.setLineWidth(width_mm * mm)
    if dash:
        pdf.setDash([d * mm for d in dash])
    pdf.line(x1 * mm, y1 * mm, x2 * mm, y2 * mm)
    pdf.restoreState()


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


def draw_target_zone_and_axes(pdf, target_zone=V5_TARGET_ZONE_UV):
    """在 255x125 纸面内绘制目标区框（距内腔边 15/25/25/25，即距纸边 14/24/24/24）、C1 标记与 +X/+Y 箭头（无中文、无模组推算框）。"""
    u_min, u_max, v_min, v_max = target_zone

    # 目标区框（u: 25..232, v: 25..112）
    pdf.saveState()
    pdf.setStrokeColor(COLOR_ZONE)
    pdf.setLineWidth(0.2 * mm)
    pdf.setDash([2.5 * mm, 1.5 * mm])
    pdf.rect(
        (ORIGIN_X0 + u_min) * mm,
        (ORIGIN_Y0 + v_min) * mm,
        (u_max - u_min) * mm,
        (v_max - v_min) * mm,
        stroke=1,
        fill=0,
    )
    pdf.restoreState()

    # C1 原点标记（纸内左下角 C1 附近，标明内腔角在纸边外 1 mm）
    pdf.saveState()
    pdf.setFillColor(black)
    pdf.setFont('Helvetica-Bold', 2.6 * mm)
    pdf.drawString((ORIGIN_X0 + 3.0) * mm, (ORIGIN_Y0 + 3.0) * mm, 'C1')
    pdf.setFillColor(COLOR_MUTED)
    pdf.setFont('Helvetica', 1.7 * mm)
    pdf.drawString(
        (ORIGIN_X0 + 8.0) * mm,
        (ORIGIN_Y0 + 3.1) * mm,
        f'(tray corner, {V5_PAPER_OFFSET_MM:.0f} mm outside paper edge)',
    )
    pdf.setFont('Helvetica', 1.8 * mm)
    zone_label = f'TARGET ZONE: u {u_min:.0f}..{u_max:.0f} mm, v {v_min:.0f}..{v_max:.0f} mm'
    if target_zone == V5_TARGET_ZONE_UV:
        zone_label += ' (tray X- 15, X+ 25, Y- 25, Y+ 25 / paper 14, 24, 24, 24)'
    pdf.drawString(
        (ORIGIN_X0 + u_min) * mm,
        (ORIGIN_Y0 + v_max + 2.0) * mm,
        zone_label,
    )
    pdf.restoreState()

    # +Y（向右）与 +X（向下）方向箭头，手性与 V4 一致（放在右下角目标区外空白处）
    ax, ay = ORIGIN_X0 + 238.0, ORIGIN_Y0 + 18.0
    line(pdf, ax, ay, ax + 13.0, ay, 0.35, color=black)
    line(pdf, ax + 13.0, ay, ax + 10.6, ay + 1.2, 0.35, color=black)
    line(pdf, ax + 13.0, ay, ax + 10.6, ay - 1.2, 0.35, color=black)
    line(pdf, ax, ay, ax, ay - 11.0, 0.35, color=black)
    line(pdf, ax, ay - 11.0, ax - 1.2, ay - 8.6, 0.35, color=black)
    line(pdf, ax, ay - 11.0, ax + 1.2, ay - 8.6, 0.35, color=black)
    pdf.saveState()
    pdf.setFillColor(black)
    pdf.setFont('Helvetica-Bold', 2.2 * mm)
    pdf.drawCentredString((ax + 6.5) * mm, (ay + 1.8) * mm, '+Y')
    pdf.drawString((ax + 2.0) * mm, (ay - 10.8) * mm, '+X')
    pdf.restoreState()


def draw_targets(pdf, paper_targets):
    """按 V4 样式绘制 44 个靶点（圆环 3.7 mm、十字 ±5 mm、4 mm ArUco 黑框 +5..+9 mm、T00–T43）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for index, (u, v) in paper_targets.items():
        x, y = ORIGIN_X0 + float(u), ORIGIN_Y0 + float(v)
        pdf.saveState()
        pdf.setStrokeColor(black)
        pdf.setFillColor(black)
        pdf.setLineWidth(0.3 * mm)
        pdf.circle(x * mm, y * mm, 1.85 * mm, stroke=1, fill=0)
        half = TRAY_TARGET_CROSS_HALF_MM
        line(pdf, x - half, y, x + half, y, 0.1)
        line(pdf, x, y - half, x, y + half, 0.1)
        marker = cv2.aruco.generateImageMarker(dictionary, index, 6)
        cell = TRAY_TARGET_MARKER_MM / 6
        ink = pdf.beginPath()
        for row, col in np.argwhere(marker == 0):
            ink.rect((x + half + col * cell) * mm, (y + TARGET_CARD_MAX_MM - (row + 1) * cell) * mm, cell * mm, cell * mm)
        pdf.drawPath(ink, stroke=0, fill=1)
        # 标号置于十字左下象限内（[-5.0, -1.5] x [-4.7, -3.2]），完整留在靶卡范围内且远离圆环与十字
        pdf.setFont('Helvetica', 1.8 * mm)
        pdf.drawString((x - half) * mm, (y - 4.7) * mm, f'T{index:02d}')
        pdf.restoreState()


def draw(path, paper_targets, *, sheet='v5', date=V5_DATE, target_zone=V5_TARGET_ZONE_UV):
    pdf = canvas.Canvas(str(path), pagesize=(PAGE_W * mm, PAGE_H * mm), pageCompression=1)
    pdf.setTitle(f'Pick Accuracy Calibration Sheet {sheet.upper()} 255x125 44 Targets {date}')

    # 裁切框外顶部英文信息（整份 PDF 不含任何中文）
    pdf.saveState()
    pdf.setFillColor(black)
    pdf.setFont('Helvetica-Bold', 3.4 * mm)
    pdf.drawCentredString(
        (PAGE_W / 2) * mm,
        196.0 * mm,
        f'Pick Accuracy Calibration Sheet {sheet.upper()} - 44 Targets ({CUT_W:.1f} x {CUT_H:.1f} mm, Square Corners)',
    )
    pdf.setFont('Helvetica', 2.1 * mm)
    pdf.setFillColor(COLOR_MUTED)
    pdf.drawCentredString(
        (PAGE_W / 2) * mm,
        188.5 * mm,
        f'Print 100% Actual Size (No Scaling) | Verify 100 mm Rulers | Cut along 0.1 mm Outer Frame | Date: {date}',
    )
    pdf.restoreState()

    # 裁切区内内容
    draw_target_zone_and_axes(pdf, target_zone)
    draw_targets(pdf, paper_targets)
    if sheet == 'v6':
        pdf.setFont('Helvetica-Bold', 5 * mm)
        pdf.drawCentredString((PAGE_W / 2) * mm, (ORIGIN_Y0 + 6) * mm, f'{sheet.upper()}   {date}')

    # 标定纸外缘裁切线（255x125 mm，相对内腔每边内缩 1 mm，直角无倒角，0.1 mm 线宽）
    pdf.saveState()
    pdf.setStrokeColor(COLOR_CUT)
    pdf.setLineWidth(0.1 * mm)
    pdf.rect(CUT_X0 * mm, CUT_Y0 * mm, CUT_W * mm, CUT_H * mm, stroke=1, fill=0)
    pdf.restoreState()

    # 裁切线外横竖 100 mm 校验尺
    ruler(pdf, H_RULER_X0, H_RULER_Y0, vertical=False)
    ruler(pdf, V_RULER_X0, V_RULER_Y0, vertical=True)

    pdf.showPage()
    pdf.save()


def measure_ruler_mm(image, x0_mm, y0_mm, vertical=False):
    """在 600 dpi 灰度图上测量 0 mm 与 100 mm 刻度线中心间距（mm）。"""
    px_per_mm = DPI / 25.4
    h, w = image.shape
    if not vertical:
        row_lo = int(round((PAGE_H - (y0_mm + 2.2)) * px_per_mm))
        row_hi = int(round((PAGE_H - (y0_mm + 0.5)) * px_per_mm))
        centers = []
        for offset_mm in (0.0, 100.0):
            cx = (x0_mm + offset_mm) * px_per_mm
            c0, c1 = max(0, int(cx - 12)), min(w, int(cx + 13))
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
        r0, r1 = max(0, int(cy - 12)), min(h, int(cy + 13))
        prof = 255.0 - image[r0:r1, col_lo:col_hi].mean(axis=1)
        ys = np.arange(r0, r1, dtype=float)
        mask = prof > prof.max() * 0.5
        centers.append(float(np.average(ys[mask], weights=prof[mask])))
    return (centers[0] - centers[1]) / px_per_mm


def measure_cut_frame_mm(image):
    """在 600 dpi 灰度图上测量裁切外框四条边中心位置，返回 (x0, y0, width, height)（mm）。"""
    px_per_mm = DPI / 25.4
    h, w = image.shape
    # 左右竖线在 y ∈ [CUT_Y0 + 30, CUT_Y0 + 90] 干净带内取列均值求质心
    row_lo = int(round((PAGE_H - (CUT_Y0 + 90.0)) * px_per_mm))
    row_hi = int(round((PAGE_H - (CUT_Y0 + 30.0)) * px_per_mm))
    xs_mm = []
    for expected_x in (CUT_X0, CUT_X0 + CUT_W):
        cx = expected_x * px_per_mm
        c0, c1 = max(0, int(cx - 12)), min(w, int(cx + 13))
        prof = 255.0 - image[row_lo:row_hi, c0:c1].mean(axis=0)
        xs = np.arange(c0, c1, dtype=float)
        mask = prof > prof.max() * 0.5
        xs_mm.append((float(np.average(xs[mask], weights=prof[mask])) + 0.5) / px_per_mm)

    # 上下横线在 x ∈ [CUT_X0 + 40, CUT_X0 + 210] 干净带内取行均值求质心
    col_lo = int(round((CUT_X0 + 40.0) * px_per_mm))
    col_hi = int(round((CUT_X0 + 210.0) * px_per_mm))
    ys_mm = []
    for expected_y in (CUT_Y0, CUT_Y0 + CUT_H):
        cy = (PAGE_H - expected_y) * px_per_mm
        r0, r1 = max(0, int(cy - 12)), min(h, int(cy + 13))
        prof = 255.0 - image[r0:r1, col_lo:col_hi].mean(axis=1)
        ys = np.arange(r0, r1, dtype=float)
        mask = prof > prof.max() * 0.5
        ys_mm.append(PAGE_H - (float(np.average(ys[mask], weights=prof[mask])) + 0.5) / px_per_mm)

    return xs_mm[0], ys_mm[0], xs_mm[1] - xs_mm[0], ys_mm[1] - ys_mm[0]


def verify(pdf, preview, paper_targets, *, sheet='v5', nominal_targets=v5_nominal_targets, target_zone=V5_TARGET_ZONE_UV):
    # 1. 目标区余量（>= 1 mm）与纸边余量（>= 2 mm）几何自检
    u_min, u_max, v_min, v_max = target_zone
    paper_u_min, paper_u_max = V5_PAPER_OFFSET_MM, V5_PAPER_OFFSET_MM + V5_PAPER_LENGTH_MM
    paper_v_min, paper_v_max = V5_PAPER_OFFSET_MM, V5_PAPER_OFFSET_MM + V5_PAPER_WIDTH_MM
    min_margin = float('inf')
    min_paper_margin = float('inf')
    for idx, (u, v) in paper_targets.items():
        margins = (
            (float(u) + TARGET_CARD_MIN_MM) - u_min,
            u_max - (float(u) + TARGET_CARD_MAX_MM),
            (float(v) + TARGET_CARD_MIN_MM) - v_min,
            v_max - (float(v) + TARGET_CARD_MAX_MM),
        )
        m = min(margins)
        if m < 1.0 - 1e-9:
            raise ValueError(f'T{idx:02d} 靶卡距目标区边界余量不足 1 mm：{margins}')
        min_margin = min(min_margin, m)

        paper_margins = (
            (float(u) + TARGET_CARD_MIN_MM) - paper_u_min,
            paper_u_max - (float(u) + TARGET_CARD_MAX_MM),
            (float(v) + TARGET_CARD_MIN_MM) - paper_v_min,
            paper_v_max - (float(v) + TARGET_CARD_MAX_MM),
        )
        pm = min(paper_margins)
        if pm < 2.0 - 1e-9:
            raise ValueError(f'T{idx:02d} 靶卡距纸边余量不足 2 mm：{paper_margins}')
        min_paper_margin = min(min_paper_margin, pm)

    # 2. PDF 文本无中文自检
    txt = subprocess.run(['pdftotext', str(pdf), '-'], check=True, capture_output=True, text=True).stdout
    cjk_hits = CJK_RE.findall(txt)
    if cjk_hits:
        raise ValueError(f'PDF 文本中检出中文字符：{"".join(sorted(set(cjk_hits)))}')

    # 3. 600 dpi 渲染 + 裁切外框实测（255.00 x 125.00，误差 < 0.05 mm）+ OpenCV 识别 44 个 ArUco
    subprocess.run(
        ['pdftocairo', '-png', '-r', str(DPI), '-singlefile', str(pdf), str(preview.with_suffix(''))],
        check=True,
    )
    image = cv2.imread(str(preview), cv2.IMREAD_GRAYSCALE)
    cut_x0_meas, cut_y0_meas, cut_w_meas, cut_h_meas = measure_cut_frame_mm(image)
    if abs(cut_w_meas - V5_PAPER_LENGTH_MM) >= 0.05 or abs(cut_h_meas - V5_PAPER_WIDTH_MM) >= 0.05:
        raise ValueError(f'裁切外框尺寸偏差过大：{cut_w_meas:.4f} x {cut_h_meas:.4f} mm')

    targets = detect(image, sheet=sheet)
    ids = sorted(t.index for t in targets)
    expected_ids = sorted(paper_targets)
    if ids != expected_ids:
        raise ValueError(f'识别 {len(ids)}/{len(expected_ids)}，缺少 ID {sorted(set(expected_ids) - set(ids))}')

    # 4. 靶心反算模组坐标与名义坐标一致（< 0.05 mm），且相对裁切框左下角位置 = (u-1, v-1)
    measured_px = np.array([t.ring_uv for t in targets])
    page_x = (measured_px[:, 0] + 0.5) * (25.4 / DPI)
    page_y = PAGE_H - (measured_px[:, 1] + 0.5) * (25.4 / DPI)
    uv = np.column_stack((page_x - ORIGIN_X0, page_y - ORIGIN_Y0))
    nominal_mod = nominal_targets()
    mod_measured = np.array([v5_paper_to_module(u, v) for u, v in uv])
    mod_expected = np.array([nominal_mod[t.index] for t in targets])
    errors = np.linalg.norm(mod_measured - mod_expected, axis=1)
    worst = int(np.argmax(errors))
    if errors[worst] >= 0.05:
        raise ValueError(f'{targets[worst].label} 反算模组坐标偏差 {errors[worst]:.5f} mm >= 0.05 mm')

    rel_cut = np.column_stack((page_x - cut_x0_meas, page_y - cut_y0_meas))
    rel_expected = np.array([
        [paper_targets[t.index][0] - V5_PAPER_OFFSET_MM, paper_targets[t.index][1] - V5_PAPER_OFFSET_MM]
        for t in targets
    ])
    rel_errors = np.linalg.norm(rel_cut - rel_expected, axis=1)
    worst_rel = int(np.argmax(rel_errors))
    if rel_errors[worst_rel] >= 0.05:
        raise ValueError(
            f'{targets[worst_rel].label} 相对裁切框左下角偏差 {rel_errors[worst_rel]:.5f} mm >= 0.05 mm'
        )

    # 5. 100 mm 校验尺自检
    h_len = measure_ruler_mm(image, H_RULER_X0, H_RULER_Y0, vertical=False)
    v_len = measure_ruler_mm(image, V_RULER_X0, V_RULER_Y0, vertical=True)
    if abs(h_len - 100.0) > 0.05 or abs(v_len - 100.0) > 0.05:
        raise ValueError(f'校验尺偏差过大：横向 {h_len:.4f} mm，竖向 {v_len:.4f} mm')

    print(
        f'{DPI} dpi：裁切框 {cut_w_meas:.2f} x {cut_h_meas:.2f} mm；识别 {len(ids)}/{len(expected_ids)}；'
        f'最大反算模组坐标偏差 {errors[worst]:.5f} mm（{targets[worst].label}）；'
        f'相对裁切框 (u-1,v-1) 最大偏差 {rel_errors[worst_rel]:.5f} mm（{targets[worst_rel].label}）；'
        f'目标区最小余量 {min_margin:.2f} mm；纸边最小余量 {min_paper_margin:.2f} mm；'
        f'PDF 文本无中文；校验尺 横向 {h_len:.2f} mm / 竖向 {v_len:.2f} mm'
    )


def generate(description, name, paper_targets, *, sheet, date, nominal_targets, target_zone):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--output-dir', type=Path, default=Path.home() / '文档' / 'CNN')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as scratch:
        pdf = Path(scratch) / f'{name}.pdf'
        preview = Path(scratch) / f'{name}_preview.png'
        draw(pdf, paper_targets, sheet=sheet, date=date, target_zone=target_zone)
        verify(pdf, preview, paper_targets, sheet=sheet, nominal_targets=nominal_targets, target_zone=target_zone)
        for artifact in (pdf, preview):
            path = args.output_dir / artifact.name
            artifact.replace(path)
            print(path)


def main():
    generate(__doc__, NAME, v5_paper_targets(), sheet='v5', date=V5_DATE,
             nominal_targets=v5_nominal_targets, target_zone=V5_TARGET_ZONE_UV)


if __name__ == '__main__':
    main()
