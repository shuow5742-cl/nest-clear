"""三角定位的视角与解算结果卡。"""

import math
import textwrap

import cv2
import numpy as np

from nest_clear.baseline.session import _draw_labels


def render_triangulation_card(tool, views, result=None, *, failure=None):
    """使用三角定位的视角记录和 TriangulationResult 绘制 1280×960 BGR 卡。"""
    image = np.full((960, 1280, 3), (29, 23, 20), dtype=np.uint8)
    fg, muted = (245, 240, 228), (193, 182, 166)
    good, bad = (170, 225, 105), (135, 153, 255)
    if not failure and (result is None or not result.ok):
        failure = (result.reason if result else '') or '未得到通过的三维解'
    status = bad if failure else good
    tool_label = f'工具{tool}' if tool else '工具偏移'
    english = f'Tool {tool}' if tool else 'Tool offset'
    labels = []

    def label(x, y, cn, en, size=24, color=fg):
        labels.append(((x, y), cn, en, color, size))

    def panel(y, end):
        cv2.rectangle(image, (42, y), (1237, end), (47, 38, 32), -1)

    def shorten(value, limit):
        return value if len(value) <= limit else value[:limit - 1] + '…'

    panel(35, 196)
    cv2.rectangle(image, (42, 35), (49, 196), status, -1)
    label(70, 55, f'{tool_label} 三角法测锥尖 —— {"失败" if failure else "成功"}',
          f'{english}  Cone-tip triangulation  |  {"FAILED" if failure else "SUCCESS"}', 44, status)
    if failure:
        lines = textwrap.wrap(f'原因  {failure}', width=48)
        for i, line in enumerate(lines[:2]):
            if i == 1 and len(lines) > 2:
                line = line[:47] + '…'
            label(72, 122 + 30 * i, line, 'See view diagnostics and calibration log.', 24, muted)
    else:
        label(72, 128, '多视角解算完成', 'Multi-view solution accepted', 28, muted)

    panel(218, 705)
    label(68, 230, '各视角识别', 'View observations', 32)
    columns = ((68, '视角', 'View'), (186, '模组 XY (mm)', 'Module XY (mm)'),
               (465, '识别状态', 'Status'), (655, '质量分', 'Quality'),
               (818, '重投影 (px)', 'Reprojection (px)'), (1040, '离群帧', 'Outlier frames'))
    for x, cn, en in columns:
        label(x, 284, cn, en, 23, muted)

    used = [view for view in views if view['ok']]
    errors = result.reproj_errors_px if result else ()
    reproj = {view['index']: error for view, error in zip(used, errors)}
    for i, view in enumerate(views):
        y = 326 + 59 * i
        idx = view['index']
        if i % 2 == 0:
            cv2.rectangle(image, (56, y - 3), (1223, y + 54), (55, 45, 38), -1)
        x, stage_y, *_ = view['pose']
        retry = len(view.get('attempts', ())) > 1
        pending = view.get('retry_pending', False)
        if pending:
            disposition, en = '待重拍', 'Retry'
        elif view['ok']:
            disposition, en = ('重拍后采用', 'Used after retry') if retry else ('采用', 'Used')
        else:
            disposition, en = ('重拍后剔除', 'Rejected after retry') if retry else ('剔除', 'Rejected')
        label(68, y, f'{idx:02d}', f'{idx:02d}', 26)
        xy = f'{x:.3f} / {stage_y:.3f}'
        label(186, y, xy, xy, 25)
        label(465, y, disposition, en, 23, good if view['ok'] else bad)
        quality = view.get('quality')
        score = f'{quality:.3f}' if quality is not None else '—'
        label(655, y, score, score, 24)
        error = reproj.get(idx)
        px = f'{error:.3f}' if error is not None and math.isfinite(error) else '—'
        label(818, y, px, px, 24)
        frames = view.get('frames', ())
        count = f"{sum(frame['outlier'] for frame in frames)} / {len(frames)}" if frames else '—'
        label(1040, y, count, count, 24)
        reason = view.get('reason')
        if view['ok'] and retry:
            reason = view['attempts'][0].get('reason')
        if reason:
            label(186, y + 28, shorten(reason, 52), 'See calibration log for detection details.', 19, muted)
    if not views:
        label(68, 340, '无可用视角记录', 'No view observations', 25, muted)

    panel(731, 924)
    label(68, 742, f'三维结论   采用 {len(used)} / {len(views)} 个视角',
          f'3D result   |   {len(used)} / {len(views)} views used', 31)
    if result is None:
        label(68, 800, '未得到三维坐标', 'No 3D solution', 34, bad)
    else:
        x, y, z = result.tip_xyz_mm
        xyz = f'X {x:.3f}      Y {y:.3f}      Z {z:.3f} mm'
        label(68, 791, xyz, xyz, 40, status)
        loo = f'{result.xy_loo_max_mm:.3f} mm' if result.xy_loo_max_mm is not None else '—'
        label(70, 862,
              f'视线残差  RMS {result.rms_residual_mm:.3f} mm   最大 {result.max_residual_mm:.3f} mm   留一法 XY {loo}',
              f'Ray residual  RMS {result.rms_residual_mm:.3f} mm   Max {result.max_residual_mm:.3f} mm   LOO XY {loo}',
              24, muted)
    return _draw_labels(image, labels, stroke_width=0)
