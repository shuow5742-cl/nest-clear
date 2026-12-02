#!/usr/bin/env python3
"""生成 A4 V3 标定纸，渲染并用生产检测器验证。"""
import argparse
import itertools
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from nest_clear.pickaccuracy.layout import v3_nominal_targets
from nest_clear.tooloffset.detection import detect

PAGE_W, PAGE_H = 297, 210
DPI = 508
NAME = '燕窝二代_挑取精度标定纸_V3_A4_72点_20261201'
DEFAULT_FONT = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')


def line(pdf, x1, y1, x2, y2, width):
    pdf.setLineWidth(width * mm)
    pdf.line(x1 * mm, y1 * mm, x2 * mm, y2 * mm)


def centered_text(pdf, y, text, size):
    runs = [
        ('Helvetica' if ascii_text else 'CJK', ''.join(chars))
        for ascii_text, chars in itertools.groupby(text, key=lambda ch: ch.isascii() or ch == '·')
    ]
    size *= mm
    width = sum(pdfmetrics.stringWidth(s, font, size) for font, s in runs)
    cursor = pdf.beginText((PAGE_W * mm - width) / 2, y * mm)
    for font, part in runs:
        cursor.setFont(font, size)
        cursor.textOut(part)
    pdf.drawText(cursor)


def ruler(pdf, x, y, vertical=False):
    line(pdf, x, y, x if vertical else x + 100, y + 100 if vertical else y, .12)
    pdf.setFont('Helvetica', 1.8 * mm)
    for i in range(101):
        tick = 2.5 if i % 10 == 0 else 1.6 if i % 5 == 0 else .8
        if vertical:
            line(pdf, x, y + i, x + tick, y + i, .12)
        else:
            line(pdf, x + i, y, x + i, y + tick, .12)
        if i % 10 == 0:
            if vertical:
                pdf.drawString((x + 3) * mm, (y + i - .6) * mm, str(i))
            else:
                pdf.drawCentredString((x + i) * mm, (y - 2.8) * mm, str(i))
    if vertical:
        pdf.drawString(x * mm, (y + 104) * mm, '100 mm')
    else:
        pdf.drawCentredString((x + 50) * mm, (y + 5) * mm, '100 mm')


def draw(path, font_path, nominal):
    pdfmetrics.registerFont(TTFont('CJK', str(font_path)))
    pdf = canvas.Canvas(str(path), pagesize=(PAGE_W * mm, PAGE_H * mm), pageCompression=1)
    pdf.setTitle(NAME)
    centered_text(pdf, 190, '燕窝二代挑取精度标定纸 V3 · A4 横向 · 72 点', 4)
    centered_text(pdf, 180, '按 100% 实际尺寸打印，不缩放；打印后用尺核对校验尺', 2.8)
    centered_text(pdf, 173, '纸厚用千分尺量 5 点取均值，填入配置 pick_accuracy.paper_thickness_mm', 2.6)
    centered_text(pdf, 166, '贴放：长边平行于模组 Y 轴', 2.6)
    centered_text(pdf, 38, '此面朝上贴在玻璃料盘上，保持纸面平整', 2.6)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    for index, (dx, dy) in nominal.items():
        x, y = PAGE_W / 2 + dx, PAGE_H / 2 + dy
        # 沿用 V2 圆环、十字及 ArUco 的尺寸和相对位置，供共用检测器拟合。
        pdf.setLineWidth(.3 * mm)
        pdf.circle(x * mm, y * mm, 1.85 * mm, stroke=1, fill=0)
        line(pdf, x - 5, y, x + 5, y, .1)
        line(pdf, x, y - 5, x, y + 5, .1)
        marker = cv2.aruco.generateImageMarker(dictionary, index, 6)
        cell = 4 / 6
        ink = pdf.beginPath()
        for row, col in np.argwhere(marker == 0):
            ink.rect((x + 5 + col * cell) * mm, (y + 9 - (row + 1) * cell) * mm, cell * mm, cell * mm)
        pdf.drawPath(ink, stroke=0, fill=1)
        pdf.setFont('Helvetica', 2 * mm)
        pdf.drawString((x - 5) * mm, (y - 8) * mm, f'T{index:02d}')
    ruler(pdf, (PAGE_W - 100) / 2, 23)
    ruler(pdf, 13, 55, vertical=True)
    pdf.showPage()
    pdf.save()


def verify(pdf, preview, nominal):
    subprocess.run(['pdftocairo', '-gray', '-png', '-r', str(DPI), '-singlefile',
                    str(pdf), str(preview.with_suffix(''))], check=True)
    image = cv2.imread(str(preview), cv2.IMREAD_GRAYSCALE)
    targets = detect(image, sheet='v3')
    ids = sorted(t.index for t in targets)
    if ids != sorted(nominal):
        raise ValueError(f'识别 {len(ids)}/{len(nominal)}，缺少 ID {sorted(set(nominal) - set(ids))}')
    # 像素中心坐标加半像素，转换为以纸面中央为原点、Y 向上的毫米坐标。
    measured = np.array([t.ring_uv for t in targets])
    mm_from_top_left = (measured + .5) * (25.4 / DPI)
    xy = (mm_from_top_left - [PAGE_W / 2, PAGE_H / 2]) * [1, -1]
    errors = np.linalg.norm(xy - [nominal[t.index] for t in targets], axis=1)
    worst = int(np.argmax(errors))
    if errors[worst] >= .05:
        raise ValueError(f'{targets[worst].label} 圆环中心偏差 {errors[worst]:.5f} mm')
    print(f'{DPI} dpi：识别 {len(ids)}/{len(nominal)}；最大圆环中心偏差 '
          f'{errors[worst]:.5f} mm（{targets[worst].label}）')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path.home() / '文档' / 'CNN')
    parser.add_argument('--font', type=Path, default=DEFAULT_FONT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    nominal = v3_nominal_targets('x')  # PDF 使用 A4 横向的纸面坐标
    with tempfile.TemporaryDirectory(dir=args.output_dir) as scratch:
        pdf = Path(scratch) / f'{NAME}.pdf'
        preview = Path(scratch) / f'{NAME}_preview.png'
        draw(pdf, args.font, nominal)
        verify(pdf, preview, nominal)
        for artifact in (pdf, preview):
            path = args.output_dir / artifact.name
            artifact.replace(path)
            print(path)


if __name__ == '__main__':
    main()
