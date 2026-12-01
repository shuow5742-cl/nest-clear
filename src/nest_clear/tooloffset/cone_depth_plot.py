"""标定尖下针会话的实时曲线，使用 OpenCV 绘图及现有中文标签工具。"""
from textwrap import wrap

import cv2
import numpy as np

from nest_clear.baseline.session import _draw_labels
from nest_clear.tooloffset.cone_depth import ConeDepthConfig

INK = (49, 38, 25)
MUTED = (109, 92, 76)
GRID = (230, 224, 218)
RED = (55, 51, 183)
GREEN = (86, 118, 0)
COARSE = ((161, 89, 35), (24, 100, 167))
FINE = ((196, 132, 0), (139, 55, 158))
GAP = (116, 79, 23)
VIEW_COLORS = (GREEN, (165, 62, 135))


def _text(image, text, x, y, color=MUTED, *, align='left'):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.67
    width = cv2.getTextSize(text, font, scale, 1)[0][0]
    if align == 'center':
        x -= width // 2
    elif align == 'right':
        x -= width
    cv2.putText(image, text, (x, y), font, scale, color, 1, cv2.LINE_AA)


def _line(image, first, second, color, thickness=1):
    cv2.line(image, first, second, color, thickness, cv2.LINE_AA)


def _span(values, *, min_width):
    lo, hi = min(values), max(values)
    margin = max((hi - lo) * 0.06, (min_width - (hi - lo)) / 2)
    return lo - margin, hi + margin


class _Axes:
    def __init__(self, image, left, xlim, ylim):
        self.image = image
        self.left, self.right = left, left + 640
        self.top, self.bottom = 194, 445
        self.xlim, self.ylim = xlim, ylim
        for z in np.linspace(*xlim, 6):
            x, _ = self.point(z, ylim[0])
            _line(image, (x, self.top), (x, self.bottom), GRID)
            _text(image, f'{z:.2f}', x, self.bottom + 26, align='center')
        for value in np.linspace(*ylim, 5):
            _, y = self.point(xlim[0], value)
            _line(image, (self.left, y), (self.right, y), GRID)
            _text(image, f'{value:.2f}', self.left - 11, y + 7, align='right')
        cv2.rectangle(image, (self.left, self.top), (self.right, self.bottom), GRID, 1)

    def point(self, z, value):
        lo, hi = self.xlim
        low, high = self.ylim
        return (
            self.left + round((z - lo) / (hi - lo) * (self.right - self.left)),
            self.bottom - round((value - low) / (high - low) * (self.bottom - self.top)),
        )

    def vertical(self, z, color, *, limit=False):
        lo, hi = self.xlim
        x, _ = self.point(np.clip(z, lo, hi), self.ylim[0])
        for y in range(self.top, self.bottom, 13):
            _line(self.image, (x, y), (x, min(y + 7, self.bottom)), color, 2)
        if limit and (z < lo or z > hi):
            offset = 20 if z < lo else -20
            cv2.arrowedLine(self.image, (x + offset, self.top + 18), (x, self.top + 18),
                            color, 2, cv2.LINE_AA, tipLength=0.35)
        return '< ' if z < lo else '> ' if z > hi else ''


def _focus_panel(image, labels, coarse, fine, peak, coarse_peak, failure, cfg):
    labels.append(((42, 26), '锥尖清晰度曲线', 'Cone focus curve', INK, 35))
    if failure:
        cn_lines = wrap(f'失败 · {failure}', width=60 if failure.isascii() else 31, max_lines=3, placeholder='…')
        en_lines = wrap(f'Failed - {failure}' if failure.isascii() else 'Failed - see calibration diagnostics',
                        width=55, max_lines=2, placeholder='...')
        for index, line in enumerate(cn_lines):
            fallback = en_lines[index] if index < len(en_lines) else ''
            labels.append(((42, 78 + 29 * index), line, fallback, RED, 23))
    elif peak is not None:
        labels.append(((42, 78), f'成功  Z = {peak:.4f} mm', f'Success  Z = {peak:.4f} mm', GREEN, 24))
    else:
        labels.append(((42, 78), '扫描中', 'Scanning', MUTED, 24))

    zs = [row['z_actual'] for row in (*coarse, *fine) if np.isfinite(row['z_actual'])]
    fitted_z = peak if peak is not None else coarse_peak
    if fitted_z is not None:
        zs.append(fitted_z)
    xlim = _span(zs, min_width=0.12) if zs else (cfg.z_min_mm, cfg.z_max_mm)
    axes = _Axes(image, 100, xlim, (0, 1))
    if fitted_z is not None:
        axes.vertical(fitted_z, GREEN)
        label = 'Fit Z' if peak is not None else 'Coarse fit Z'
        _text(image, f'{label} = {fitted_z:.4f} mm', 420, 177, GREEN, align='center')

    for z, key, x, align in ((cfg.z_min_mm, 'Min', 100, 'left'), (cfg.z_max_mm, 'Max', 740, 'right')):
        arrow = axes.vertical(z, RED, limit=True)
        _text(image, f'{arrow}{key} {z:g} mm', x, 177, RED, align=align)

    for index, key in enumerate(('tenengrad', 'erf_width_px')):
        # 同一指标的粗细两轮共用量程。
        series = [sorted((row['z_actual'], row[key]) for row in rows
                         if np.isfinite(row['z_actual']) and row.get(key) is not None and np.isfinite(row[key]))
                  for rows in (coarse, fine)]
        values = [value for points in series for _, value in points]
        lo, hi = (min(values), max(values)) if values else (0, 1)
        for points, colors, marker in zip(series, (COARSE, FINE), (cv2.MARKER_CROSS, cv2.MARKER_DIAMOND)):
            pixels = [axes.point(z, (value - lo) / (hi - lo) if hi > lo else 0.5) for z, value in points]
            if len(pixels) > 1:
                cv2.polylines(image, [np.array(pixels, dtype=np.int32)], False, colors[index], 2, cv2.LINE_AA)
            for point in pixels:
                cv2.drawMarker(image, point, colors[index], marker, 11, 2, cv2.LINE_AA)

    labels.append(((337, 483), '实到 Z (mm)', 'Actual Z (mm)', INK, 22))
    for y, name, colors, marker in ((535, 'Coarse', COARSE, cv2.MARKER_CROSS),
                                     (567, 'Fine', FINE, cv2.MARKER_DIAMOND)):
        _text(image, name, 100, y, INK)
        for x, name, color in zip((234, 484), ('Tenengrad (0-1)', 'ERF width (0-1)'), colors):
            cv2.drawMarker(image, (x, y - 6), color, marker, 13, 2, cv2.LINE_AA)
            _text(image, name, x + 16, y, color)


def _approach_panel(image, labels, stops, fit, failure):
    labels.append(((832, 26), '工具尖逼近外推', 'Tool tip approach', INK, 35))
    points = [(row['actual_xyz'][2], row['conservative_gap_mm']) for row in stops
              if row.get('conservative_gap_mm') is not None]
    views = (fit or {}).get('views', {})
    touch = (fit or {}).get('z_touch_mm')
    if failure:
        labels.append(((832, 78), '逼近失败 · 见流程诊断', 'Approach failed - see diagnostics', RED, 24))
    elif touch is not None:
        labels.append(((832, 78), f'接触 Z = {touch:.4f} mm', f'Contact Z = {touch:.4f} mm', GREEN, 24))
    elif points:
        labels.append(((832, 78), f'已采 {len(points)} 点', f'{len(points)} samples', MUTED, 24))
    else:
        labels.append(((1050, 283), '等待 100/110', 'Waiting for 100/110', MUTED, 35))
        return

    zs = [z for z, _ in points]
    if touch is not None:
        zs.append(touch)
    lines = []
    for view, color in zip(('front', 'side'), VIEW_COLORS):
        if view not in views or not points:
            continue
        result = views[view]
        slope, zero = result['slope_px_per_mm'], result['z_touch_mm']
        end = max(z for z, _ in points) if slope > 0 else min(z for z, _ in points)
        # 用该视角的拟合斜率将 px 转为等效 mm，保留零交点。
        lines.append((view, color, (zero, 0.0), (end, (end - zero) * np.sign(slope)), result))
        zs.append(zero)

    gaps = [gap for _, gap in points] + [end[1] for _, _, _, end, _ in lines]
    bottom = min(0.0, *gaps) if gaps else 0.0
    top = max(0.1, *gaps) if gaps else 0.1
    axes = _Axes(image, 890, _span(zs, min_width=0.1) if zs else (-1.0, 0.0), (bottom, top * 1.08))
    if touch is not None:
        axes.vertical(touch, GREEN)
    for index, (view, color, start, end, result) in enumerate(lines):
        _line(image, axes.point(*start), axes.point(*end), color, 2)
        _text(image, f"{view.capitalize()} fit   slope {result['slope_px_per_mm']:+.2f} px/mm"
              f"   RMS {result['residual_rms_px']:.3f} px", 890, 535 + index * 32, color)
    for z, gap in points:
        cv2.circle(image, axes.point(z, gap), 6, GAP, -1, cv2.LINE_AA)

    cv2.circle(image, (898, 163), 6, GAP, -1, cv2.LINE_AA)
    labels.extend([
        ((912, 149), '保守间隙 (mm)', 'Conservative gap (mm)', GAP, 22),
        ((1190, 149), '拟合线使用等效间隙 (mm)', 'Fits use equivalent gap (mm)', MUTED, 22),
        ((1140, 483), '实到 Z (mm)', 'Actual Z (mm)', INK, 22),
    ])


def render_cone_depth_plot(coarse_rows=(), fine_rows=(), *, config=None, focus_z=None,
                           coarse_peak=None, focus_failure=None, approach_stops=(),
                           approach_fit=None, approach_failure=None) -> np.ndarray:
    """将实际采样和已有拟合结果绘成 1600×600 的 BGR 图。"""
    cfg = ConeDepthConfig.from_mapping(config)
    image = np.full((600, 1600, 3), (242, 238, 232), dtype=np.uint8)
    for x in (16, 806):
        cv2.rectangle(image, (x, 14), (x + 778, 585), (255, 255, 255), -1)
    labels = []
    _focus_panel(image, labels, coarse_rows, fine_rows, focus_z, coarse_peak, focus_failure, cfg)
    _approach_panel(image, labels, approach_stops, approach_fit, approach_failure)
    return _draw_labels(image, labels)
