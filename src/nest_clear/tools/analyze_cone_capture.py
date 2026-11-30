"""Analyze a reference-cone capture offline. Run with python -m and --help."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import shlex

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nest_clear.baseline.auto_config import AutoBaselineConfig
from nest_clear.tooltip.ref_cone import RefConeDetector, RefConeResult
from nest_clear.tooltip.ref_cone_gap import (
    RefConeGap, RefConeGapPair, measure_gap, observable_jacobian, vertical_scale_from_dv_dz,
)
from nest_clear.tooltip.trident import TridentConfig, TridentResult, TridentTipDetector


CAPTURE = Path('/home/shuow/nest-clear-field/20261130_cone_capture')
VIEWS = ('front', 'side')
LABEL = {'front': '正面', 'side': '侧面'}
ORIGIN = np.array([-9.945, 173.175, -33.451])
POSITION_BAND_MM = .035
UNKNOWN_COVERAGE = '针影覆盖不确定'


@dataclass
class Frame:
    sequence: int
    time: str
    xyz: np.ndarray
    xyz_status_time: str
    images: dict[str, Path]
    station: int | None = None


@dataclass
class Observation:
    frame: Frame
    tip: TridentResult
    tip_before: TridentResult
    cone: RefConeResult
    upper_dark_pixels: int
    gap: RefConeGap = RefConeGap()

    @property
    def needle_visible(self):
        # Large central holder silhouette at the upper edge, independently of
        # Trident's connected components. A sliver or stray speck is ambiguous.
        if self.upper_dark_pixels >= 150:
            return True
        if self.upper_dark_pixels < 20:
            return False
        return None


@dataclass
class Calibration:
    jacobian: np.ndarray
    mm_per_px: float
    station_count: int
    lopo_v_rms_mm: float
    lopo_v_max_mm: float


def read_frames(folder):
    with (folder / 'index.csv').open(newline='', encoding='utf-8-sig') as stream:
        frames = [
            Frame(int(row['sequence']), row['time'],
                  np.array([float(row[f'actual_{axis}']) for axis in 'xyz']),
                  row.get('xyz_status_time', ''),
                  {view: folder / row[view] for view in VIEWS})
            for row in csv.DictReader(stream)
        ]
    # A station is a contiguous block, including repeated visits to the same
    # coordinates. Identify it from encoder samples independently of detection.
    pending = []
    for frame in [*frames, None]:
        same_pose = frame is not None and (not pending or
                    np.max(np.ptp([p.xyz for p in [*pending, frame]], axis=0)) <= POSITION_BAND_MM)
        if not same_pose:
            if len(pending) >= 3:
                for p in pending:
                    p.station = pending[0].sequence
            pending = []
        if frame is not None:
            pending.append(frame)
    return frames


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f'无法读取图像 {path}')
    return image


def collect(frames):
    tips, cones = TridentTipDetector(), RefConeDetector()
    before = TridentTipDetector(TridentConfig(max_axis_rms_px=.70, min_tip_contrast=40))
    result = {}
    for view in VIEWS:
        result[view] = []
        for frame in frames:
            gray = read_gray(frame.images[view])
            h, w = gray.shape
            upper = gray[:max(1, h // 22), int(.20*w):int(.75*w)]
            tip = tips.detect(gray)
            legacy = before.detect(gray)
            tip.tool_mask = legacy.tool_mask = None
            result[view].append(Observation(frame, tip, legacy, cones.detect(gray),
                                            int(np.count_nonzero(upper < 110))))
    return result


def station_groups(observations):
    groups = {}
    for obs in observations:
        if obs.frame.station is not None:
            groups.setdefault(obs.frame.station, []).append(obs)
    return groups


def fit_calibration(observations):
    # Use one mean per visit so that long holds do not dominate the fit.
    poses, pixels = [], []
    for group in station_groups(observations).values():
        good = [obs for obs in group[1:-1] if obs.tip.focused]
        if len(good) >= 2:
            poses.append(np.mean([obs.frame.xyz for obs in good], axis=0))
            pixels.append(np.mean([obs.tip.point_uv for obs in good], axis=0))
    design = np.column_stack((np.ones(len(poses)), np.asarray(poses) - ORIGIN))
    pixels = np.asarray(pixels)
    params, _, rank, _ = np.linalg.lstsq(design, pixels, rcond=None)
    if rank != 4:
        raise ValueError('针尖停留段不足以拟合 XYZ 雅可比')
    jacobian = params[1:].T
    scale = vertical_scale_from_dv_dz(jacobian[1, 2])
    errors = []
    for i in range(len(design)):
        keep = np.arange(len(design)) != i
        held_out, _, rank, _ = np.linalg.lstsq(design[keep], pixels[keep], rcond=None)
        if rank != 4:
            raise ValueError('去掉一段后针尖停留段不足以拟合 XYZ 雅可比')
        errors.append(float((pixels[i, 1] - design[i] @ held_out[:, 1]) * scale))
    return Calibration(jacobian, scale, len(poses), rms(errors), max(abs(np.asarray(errors))))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def dump_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def uv_fields(prefix, uv):
    return dict(zip((f'{prefix}_u_px', f'{prefix}_v_px'), uv if uv is not None else (None, None)))


def observation_fields(obs):
    tip, cone = obs.tip, obs.cone
    return dict(tip_ok=tip.focused, tip_status=tip.status, tip_diagnostic=tip.diagnostic,
                tip_ok_before=obs.tip_before.focused, tip_diagnostic_before=obs.tip_before.diagnostic,
                **uv_fields('tip', tip.point_uv), tip_edge_width_px=tip.edge_width_px,
                tip_axis_rms_px=tip.axis_rms_px, tip_contrast_gray=tip.tip_contrast,
                tool_visible=obs.needle_visible, upper_dark_pixels=obs.upper_dark_pixels,
                cone_ok=cone.ok, cone_gap_resolvable=cone.gap_resolvable,
                cone_diagnostic=cone.diagnostic, **uv_fields('cone', cone.point_uv),
                **uv_fields('cone_median', cone.median_point_uv),
                cone_half_angle_deg=cone.half_angle_deg, cone_platform_width_px=cone.platform_width_px,
                cone_left_rms_px=cone.side_rms_px[0] if cone.side_rms_px else None,
                cone_right_rms_px=cone.side_rms_px[1] if cone.side_rms_px else None,
                cone_edge_width_px=cone.edge_width_px, cone_contrast_gray=cone.contrast,
                cone_elapsed_ms=cone.elapsed_ms, axis_gap_px=obs.gap.axis_gap_px,
                axis_gap_mm=obs.gap.axis_gap_mm, gap_z_mm=obs.gap.gap_z_mm, gap_mode=obs.gap.mode,
                gap_diagnostic=obs.gap.diagnostic)


def frame_fields(frame):
    delay = ((datetime.fromisoformat(frame.time) - datetime.fromisoformat(frame.xyz_status_time))
             .total_seconds() * 1000 if frame.xyz_status_time else None)
    return dict(sequence=frame.sequence, time=frame.time, xyz_status_time=frame.xyz_status_time,
                status_age_ms=delay, station=frame.station,
                motion='dwell' if frame.station is not None else 'transition_or_short',
                **dict(zip(('actual_x_mm', 'actual_y_mm', 'actual_z_mm'), frame.xyz)))


def write_frames(output, observations):
    rows = []
    for front, side in zip(*(observations[view] for view in VIEWS), strict=True):
        row = frame_fields(front.frame)
        for view, obs in zip(VIEWS, (front, side)):
            row.update({f'{view}_{key}': value for key, value in observation_fields(obs).items()})
        row['front_minus_side_gap_z_mm'] = RefConeGapPair(front.gap, side.gap).difference_mm
        row['front_minus_side_axis_mm'] = (front.gap.axis_gap_mm - side.gap.axis_gap_mm
                                           if front.gap.ok and side.gap.ok else None)
        rows.append(row)
    dump_csv(output / 'per_frame.csv', rows, list(rows[0]))


def station_statistics(output, observations):
    rows = []
    results = {}
    for view, items in observations.items():
        tip_residuals, gap_residuals, stds = [], [], []
        core_tip_residuals, core_gap_residuals = [], []
        for station, group in station_groups(items).items():
            xyz = np.mean([obs.frame.xyz for obs in group], axis=0)
            tip_uv = np.array([obs.tip.point_uv for obs in group if obs.tip.focused])
            available_uv = np.array([obs.tip.point_uv for obs in group if obs.tip.point_uv is not None])
            gap_mm = np.array([obs.gap.gap_z_mm for obs in group if obs.gap.ok])
            uv_std = tip_uv.std(axis=0) if len(tip_uv) >= 2 else (None, None)
            available_std = available_uv.std(axis=0) if len(available_uv) >= 2 else (None, None)
            if len(tip_uv) >= 2:
                stds.append(uv_std)
                tip_residuals.extend(tip_uv - tip_uv.mean(axis=0))
            if len(gap_mm) >= 2:
                gap_residuals.extend(gap_mm - gap_mm.mean())
            core = [obs for obs in group[1:-1] if obs.gap.ok]
            if len(core) >= 2:
                core_tip = np.array([obs.tip.point_uv for obs in core])
                core_gap = np.array([obs.gap.gap_z_mm for obs in core])
                core_tip_residuals.extend(core_tip - core_tip.mean(axis=0))
                core_gap_residuals.extend(core_gap - core_gap.mean())
            rows.append(dict(view=view, station=station, first_sequence=group[0].frame.sequence,
                             last_sequence=group[-1].frame.sequence, frames=len(group),
                             tool_visible_frames=sum(obs.needle_visible is True for obs in group),
                             precise_frames=len(tip_uv), tip_u_std_px=uv_std[0], tip_v_std_px=uv_std[1],
                             located_frames=len(available_uv), located_u_std_px=available_std[0],
                             located_v_std_px=available_std[1], gap_frames=len(gap_mm),
                             gap_std_mm=gap_mm.std() if len(gap_mm) >= 2 else None,
                             **dict(zip(('actual_x_mm', 'actual_y_mm', 'actual_z_mm'), xyz))))
        results[view] = (np.std(tip_residuals, axis=0), np.max(stds, axis=0),
                         np.std(gap_residuals), np.max(np.abs(gap_residuals)),
                         np.std(core_tip_residuals, axis=0), np.std(core_gap_residuals),
                         np.max(np.abs(core_gap_residuals)))
    dump_csv(output / 'dwell_stats.csv', rows, list(rows[0]))
    return results


def z_analysis(observations, calibration, *, field='gap_z_mm', trim=False):
    # Changes in X/Y also move the axial projection. Use lateral-origin holds
    # for the direct change-in-Z check and all holds for the XYZ Jacobian.
    samples = [obs for group in station_groups(observations).values() for obs in group[1:-1]] if trim else observations
    z_obs = [obs for obs in samples if obs.gap.ok and obs.frame.station is not None
             and np.max(abs(obs.frame.xyz[:2] - ORIGIN[:2])) <= POSITION_BAND_MM]
    z = np.array([obs.frame.xyz[2] for obs in z_obs])
    gap = np.array([getattr(obs.gap, field) for obs in z_obs])
    means = np.array([np.mean([[obs.frame.xyz[2], getattr(obs.gap, field)] for obs in group], axis=0)
                      for group in station_groups(z_obs).values()])
    slope, intercept = np.polyfit(*means.T, 1)
    fixed_offset = np.mean(means[:, 1] - means[:, 0])
    fixed_error = gap - z - fixed_offset
    fit_error = gap - (slope * z + intercept)
    # Station-specific cross-check with an independent vertical scale from
    # the other stations, excluding this station from both scale and intercept.
    held_out = []
    for i in range(len(means)):
        train = np.arange(len(means)) != i
        trial_slope, trial_intercept = np.polyfit(*means[train].T, 1)
        held_out.append(means[i, 1] - (trial_slope * means[i, 0] + trial_intercept))

    valid = [obs for obs in observations if obs.gap.ok]
    axis = np.mean([obs.cone.axis_direction for obs in valid], axis=0)
    axial_jacobian = axis @ calibration.jacobian * calibration.mm_per_px
    return z, gap, slope, intercept, fixed_error, fit_error, np.array(held_out), axial_jacobian


def cone_statistics(items):
    uv = np.array([obs.cone.point_uv for obs in items if obs.cone.ok])
    accepted = sorted((obs for obs in items if obs.gap.ok), key=lambda obs: obs.gap.gap_z_mm)
    n = max(1, len(accepted) // 4)
    close, far = accepted[:n], accepted[-n:]
    shift = (np.mean([obs.cone.point_uv for obs in close], axis=0) -
             np.mean([obs.cone.point_uv for obs in far], axis=0))
    d = [obs.gap.gap_z_mm for obs in accepted]
    p = np.array([obs.cone.point_uv for obs in accepted])
    slopes = np.polyfit(d, p, 1)[0]
    return uv, shift, slopes, (d[0], d[n-1], d[-n], d[-1])


def diagnostic_counts(items):
    return Counter(obs.tip.diagnostic for obs in items if not obs.tip.focused)


def fmt_vec(values, digits=3):
    return '(' + ', '.join(f'{value:.{digits}f}' for value in values) + ')'


def seq_ranges(items):
    sequences = sorted({obs.frame.sequence for obs in items})
    runs = []
    for sequence in sequences:
        if runs and runs[-1][-1] + 1 == sequence:
            runs[-1].append(sequence)
        else:
            runs.append([sequence])
    return ', '.join(str(run[0]) if len(run) == 1 else f'{run[0]}–{run[-1]}' for run in runs) or '无'


def boundary_displacements(items, calibration):
    """Find large lateral jumps at the end of encoder-defined holds."""
    frames = {obs.frame.sequence: obs for obs in items}
    findings = []
    component = calibration.jacobian[0]
    for group in station_groups(items).values():
        tail = group[-1]
        preceding = [obs for obs in group[:-1] if obs.tip.focused]
        next_obs = frames.get(tail.frame.sequence + 1)
        if not (len(preceding) >= 2 and tail.tip.focused and next_obs and next_obs.tip.focused):
            continue
        pose = np.median([obs.frame.xyz for obs in preceding], axis=0)
        u_ref = np.median([obs.tip.point_uv[0] for obs in preceding])
        du = tail.tip.point_uv[0] - u_ref
        du_next = float(component @ (next_obs.frame.xyz - pose))
        if abs(du) >= 10 and du * du_next > 0 and abs(du) <= abs(du_next) + 5:
            findings.append((preceding[-1], tail, next_obs, du, du_next))
    return findings


def failure_details(items):
    visible = [obs for obs in items if obs.needle_visible is True]
    absent = [obs for obs in items if obs.needle_visible is False]
    unclear = [obs for obs in items if obs.needle_visible is None]
    failures = [obs for obs in visible if not obs.tip.focused]
    static = [obs for obs in visible if obs.frame.station is not None]
    moved = [obs for obs in visible if obs.frame.station is None]
    lines = [
        f'- 全部精定位失败 {sum(diagnostic_counts(items).values())}/{len(items)} '
        f'（{sum(diagnostic_counts(items).values())/len(items):.1%}）'
        f'，其中无针影 {len(absent)} 帧（组 {seq_ranges(absent)}），{UNKNOWN_COVERAGE} {len(unclear)} 帧。',
        f'- 有针影精定位失败 {len(failures)}/{len(visible)}（{len(failures)/len(visible):.1%}）。'
        f'有针影的停留段失败 {sum(diagnostic_counts(static).values())}/{len(static)}，'
        f'过渡或短段失败 {sum(diagnostic_counts(moved).values())}/{len(moved)}。',
        '- 全部失败诊断分布为 ' + '，'.join(f'{k} {v} 帧' for k, v in diagnostic_counts(items).most_common()) + '。',
    ]
    if absent:
        lines.append(f'- 图像顶部中央暗像素计数，有针影 {min(x.upper_dark_pixels for x in visible)}–'
                     f'{max(x.upper_dark_pixels for x in visible)} px，无针影 '
                     f'{min(x.upper_dark_pixels for x in absent)}–{max(x.upper_dark_pixels for x in absent)} px。')
    for name in diagnostic_counts(visible):
        misses = [x for x in failures if x.tip.diagnostic == name]
        lines.append(f'- {name}见组 {seq_ranges(misses)}。其中停留段组 '
                     f'{seq_ranges(x for x in misses if x.frame.station is not None)}。')
        for obs in misses:
            tip = obs.tip
            lines.append(f'  - 组 {obs.frame.sequence}，XYZ {fmt_vec(obs.frame.xyz)} mm，'
                         f'axis RMS {tip.axis_rms_px:.3f} px，末端对比度 {tip.tip_contrast:.1f} 灰度级，'
                         f'边缘宽度 {tip.edge_width_px:.2f} px。'
                         if all(v is not None for v in (tip.axis_rms_px, tip.tip_contrast, tip.edge_width_px))
                         else f'  - 组 {obs.frame.sequence}，XYZ {fmt_vec(obs.frame.xyz)} mm。')
    for field, label, unit in (('axis_rms_px', '轴 RMS', 'px'), ('tip_contrast', '末端对比度', '灰度级'),
                               ('edge_width_px', '边缘宽度', 'px')):
        parts = []
        for subset, name in (([obs for obs in visible if obs.tip.focused], '精定位'), (failures, '失败')):
            data = [getattr(obs.tip, field) for obs in subset if getattr(obs.tip, field) is not None]
            if data:
                parts.append(f'{name} {min(data):.2f}–{max(data):.2f} {unit}（中位 {np.median(data):.2f} {unit}）')
        if parts:
            lines.append(f'- {label}范围为 ' + '，'.join(parts) + '。')
    for station, group in station_groups(visible).items():
        bad = [obs for obs in group if not obs.tip.focused]
        if 0 < len(bad) < len(group):
            pattern = ' '.join(f'{obs.frame.sequence}={"精" if obs.tip.focused else "粗/无"}' for obs in group)
            lines.append(f'- 停留段 {station} 内精定位交替记录为 {pattern}。')
    windows = [group[i:i+5] for group in station_groups(visible).values()
               for i in range(len(group)-4)]
    complete = [group for group in windows if all(obs.tip.point_uv is not None for obs in group)]
    jitter = sum(np.any(np.std([obs.tip.point_uv for obs in group], axis=0) > .30) for group in complete)
    rejected = sum(any(not obs.tip.focused for obs in group) for group in windows)
    lines.append(f'- 停留段内滑动 5 帧共 {len(windows)} 窗，其中 {rejected} 窗含单帧失败。'
                 f'有坐标的 {len(complete)} 窗中 {jitter} 窗超过 0.30 px 总体标准差。'
                 '这是约 1 Hz 存盘样本的离线重放。')
    old_failed = Counter(obs.tip_before.diagnostic for obs in visible if not obs.tip_before.focused)
    old_count = sum(old_failed.values())
    lines.append(f'- 同图重放旧默认值（对比度 40 / 轴 RMS 0.70 px），有针影失败 '
                 f'{old_count}/{len(visible)}（{old_count/len(visible):.1%}），'
                 f'新默认值（25 / 1.20 px）失败 {len(failures)}/{len(visible)}（{len(failures)/len(visible):.1%}）。')
    if old_failed:
        lines.append('- 旧门限的有针影失败诊断为 ' + '，'.join(
            f'{reason} {count} 帧（组 {seq_ranges(obs for obs in visible if not obs.tip_before.focused and obs.tip_before.diagnostic == reason)}）'
            for reason, count in old_failed.items()) + '。')
    lines.append(f'- 无针影旧门限误报 {sum(obs.tip_before.point_uv is not None for obs in absent)}/{len(absent)}，'
                 f'新门限误报 {sum(obs.tip.point_uv is not None for obs in absent)}/{len(absent)}。')
    return lines


def font(size):
    for path in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/truetype/arphic/uming.ttc'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def overlay(path, view, obs):
    cv = cv2.cvtColor(read_gray(obs.frame.images[view]), cv2.COLOR_GRAY2RGB)
    cone, tip = obs.cone, obs.tip
    image = Image.fromarray(cv)
    draw = ImageDraw.Draw(image)
    if cone.ok:
        u, v = cone.point_uv
        for slope, bias in (cone.left_side, cone.right_side):
            bottom = image.height - 1
            draw.line((slope*v+bias, v, slope*bottom+bias, bottom), fill='#50e2fb', width=2)
        dx, dy = cone.axis_direction
        draw.line((u+dx*30, v+dy*30, u-dx*145, v-dy*145), fill='#ffcf5c', width=2)
        draw.line((u-dy*cone.platform_width_px/2, v+dx*cone.platform_width_px/2,
                   u+dy*cone.platform_width_px/2, v-dx*cone.platform_width_px/2),
                  fill='#ff4db0', width=4)
        draw.ellipse((u-5, v-5, u+5, v+5), outline='#ff4db0', width=2)
    if tip.point_uv is not None:
        u, v = tip.point_uv
        color = '#52fd7e' if tip.focused else '#ffd45b'
        draw.line((u-14, v, u+14, v), fill=color, width=3)
        draw.line((u, v-14, u, v+14), fill=color, width=3)
    draw.rectangle((16, 15, 950, 152), fill='#161d29')
    xyz = fmt_vec(obs.frame.xyz)
    text = [f'{LABEL[view]}  组 {obs.frame.sequence}  XYZ {xyz} mm',
            f'工具针 {tip.status} · {tip.diagnostic}',
            f'标准尖 {cone.diagnostic}' + (f' · 间隙 {obs.gap.gap_z_mm:.4f} mm' if obs.gap.ok else '')]
    for i, line in enumerate(text):
        draw.text((32, 26+i*37), line, font=font(24), fill='white')
    image.save(path)


def plots(output, observations, view, analysis):
    items = observations[view]
    accepted = sorted((obs for obs in items if obs.gap.ok), key=lambda obs: obs.gap.gap_z_mm)
    for label, obs in zip(('near', 'middle', 'far'), (accepted[0], accepted[len(accepted)//2], accepted[-1])):
        overlay(output / f'{view}_cone_{label}.png', view, obs)
    failures = [obs for obs in items if not obs.tip.focused]
    for i, reason in enumerate(diagnostic_counts(items), start=1):
        examples = [obs for obs in failures if obs.tip.diagnostic == reason]
        obs = next((obs for obs in examples if obs.frame.station is not None), examples[0])
        if obs.needle_visible is False:
            obs = examples[0]
        overlay(output / f'{view}_failure_{i}.png', view, obs)
        if obs.needle_visible is False:
            before = next((p for p in reversed(items) if p.frame.sequence < obs.frame.sequence
                           and p.tip.focused), None)
            if before is not None:
                overlay(output / f'{view}_before_absence.png', view, before)

    image = Image.new('RGB', (900, 480), '#f7f9fc')
    draw = ImageDraw.Draw(image)
    draw.text((34, 20), f'{LABEL[view]}针尖精定位失败诊断', font=font(28), fill='#152434')
    counts = diagnostic_counts(items)
    max_count = max(counts.values(), default=1)
    for i, (reason, count) in enumerate(counts.most_common()):
        y = 95 + i * 76
        draw.text((34, y), reason, font=font(20), fill='#152434')
        draw.rectangle((34, y+30, 34+720*count/max_count, y+46), fill='#466a9c')
        draw.text((48+720*count/max_count, y+21), f'{count} 帧', font=font(20), fill='#152434')
    if not counts:
        draw.text((34, 95), '0 帧', font=font(20), fill='#152434')
    image.save(output / f'{view}_failure_counts.png')

    z, gap, slope, intercept, *_ = analysis
    all_z = [obs.frame.xyz[2] for obs in accepted]
    all_gaps = [obs.gap.gap_z_mm for obs in accepted]
    x0, x1, y0, y1 = 100, 855, 440, 95
    xmin, xmax = min(all_z) - .15, max(all_z) + .15
    ymin, ymax = min(all_gaps) - .15, max(all_gaps) + .15

    def pixel(x, y):
        return (x0 + (x-xmin)/(xmax-xmin)*(x1-x0), y0 + (y-ymin)/(ymax-ymin)*(y1-y0))

    image = Image.new('RGB', (900, 530), '#f7f9fc')
    draw = ImageDraw.Draw(image)
    draw.text((35, 17), f'{LABEL[view]}间隙与模组 Z', font=font(26), fill='#152434')
    draw.text((35, 57), '间隙（mm）   灰色：其余有效帧   蓝色：Z 停留段   橙色：Z 段拟合',
              font=font(17), fill='#152434')
    draw.text((690, 488), '模组 Z（mm）', font=font(19), fill='#152434')
    for t in np.linspace(xmin, xmax, 6):
        x, _ = pixel(t, ymin)
        draw.line((x, y0, x, y1), fill='#d7e0ed')
        draw.text((x-26, y0+12), f'{t:.2f}', font=font(16), fill='#152434')
    for t in np.linspace(ymin, ymax, 6):
        _, y = pixel(xmin, t)
        draw.line((x0, y, x1, y), fill='#d7e0ed')
        draw.text((41, y-11), f'{t:.2f}', font=font(16), fill='#152434')
    for x, y in (pixel(a, b) for a, b in zip(all_z, all_gaps)):
        draw.ellipse((x-3, y-3, x+3, y+3), fill='#98a5b4')
    draw.line((*pixel(min(z), slope*min(z)+intercept), *pixel(max(z), slope*max(z)+intercept)),
              fill='#d6833e', width=3)
    for x, y in (pixel(a, b) for a, b in zip(z, gap)):
        draw.ellipse((x-3, y-3, x+3, y+3), fill='#225bb0')
    image.save(output / f'{view}_gap_vs_z.png')


def report_annotations(capture, output, command):
    records = []
    detector = RefConeDetector()
    for path in sorted((capture / 'annotate' / 'annotations').glob('*.json')):
        cone = json.loads(path.read_text(encoding='utf-8')).get('cone') or {}
        comparisons = [(key, cone.get(key)) for key in ('tip', 'manual_tip') if cone.get(key) is not None]
        if not comparisons:
            continue
        image = capture / 'annotate' / f'{path.stem}.png'
        result = detector.detect(read_gray(image))
        for key, annotated in comparisons:
            delta = np.asarray(result.point_uv) - annotated if result.ok else None
            median_delta = np.asarray(result.median_point_uv) - annotated if result.ok else None
            records.append(dict(image=image.name, view=image.stem.rsplit('_', 1)[-1], reference=key,
                                cone_ok=result.ok, diagnostic=result.diagnostic,
                                **uv_fields('detected', result.point_uv),
                                **uv_fields('detected_median', result.median_point_uv), **uv_fields('annotated', annotated),
                                **uv_fields('delta', delta), **uv_fields('median_delta', median_delta),
                                distance_px=float(np.linalg.norm(delta)) if result.ok else None))
    lines = ['## 人工标注比较']
    if records:
        dump_csv(output / 'annotation_comparison.csv', records, list(records[0]))
        lines.extend(['', '差值以识别器减标注为正。逐图坐标与误差见 [annotation_comparison.csv](annotation_comparison.csv)。'])
        lines.extend(['', '| 图像 | 旧中位 Δu / Δv (px) | 新最高点 Δu / Δv (px) |',
                      '|---|---:|---:|'])
        for row in records:
            if row['reference'] == 'tip' and row['cone_ok']:
                lines.append(f'| {row["image"]} | {row["median_delta_u_px"]:+.3f} / {row["median_delta_v_px"]:+.3f} | '
                             f'{row["delta_u_px"]:+.3f} / {row["delta_v_px"]:+.3f} |')
        lines.append('')
        for view in VIEWS:
            for key, label in (('tip', '标注轮廓推导尖'), ('manual_tip', '人工点')):
                rows = [row for row in records if row['reference'] == key and row['view'] == view]
                errors = [row for row in rows if row['cone_ok']]
                if errors:
                    bias = np.mean([[row['delta_u_px'], row['delta_v_px']] for row in errors], axis=0)
                    distances = [row['distance_px'] for row in errors]
                    lines.append(f'- {LABEL[view]}{label} {len(errors)}/{len(rows)} 张可配对，'
                                 f'平均 Δ(u, v) {fmt_vec(bias)} px，'
                                 f'距离 RMS {rms(distances):.3f} px，最大 {max(distances):.3f} px。')
                elif rows:
                    lines.append(f'- {LABEL[view]}{label}共 {len(rows)} 张，检测均失败。')
    else:
        lines.extend(['', '待标注。当前没有可用的 `cone.tip` 或 `cone.manual_tip`。'])
    lines.extend(['', '标注完成后单独重跑并更新本节：', '', '```bash', command, '```', ''])
    destination = output / 'report.md'
    previous = destination.read_text(encoding='utf-8') if destination.exists() else ''
    head = previous.partition('## 人工标注比较')[0]
    destination.write_text(head + '\n'.join(lines), encoding='utf-8')


def compare_recheck(capture, output, observations):
    index = capture / 'recheck' / 'index.csv'
    if not index.is_file():
        return ['## 清理后复拍', '', '未找到 recheck/index.csv。']
    detector = RefConeDetector()
    references = {}
    for view in VIEWS:
        formal = [obs.cone for obs in observations[view] if obs.cone.ok]
        references[view] = np.mean([cone.point_uv for cone in formal], axis=0), np.mean(
            [cone.median_point_uv for cone in formal], axis=0)
    rows = []
    for frame in read_frames(index.parent):
        for view in VIEWS:
            path = frame.images[view]
            result = detector.detect(read_gray(path))
            formal, formal_median = references[view]
            rows.append(dict(sequence=frame.sequence, view=view, image=path.name,
                             cone_ok=result.ok, diagnostic=result.diagnostic,
                             **uv_fields('recheck', result.point_uv), **uv_fields('recheck_median', result.median_point_uv),
                             **uv_fields('formal2_mean', formal), **uv_fields('formal2_median_mean', formal_median),
                             **uv_fields('delta', np.subtract(result.point_uv, formal) if result.ok else None),
                             **uv_fields('median_delta', np.subtract(result.median_point_uv, formal_median)
                                         if result.ok else None)))
    dump_csv(output / 'recheck_comparison.csv', rows, list(rows[0]))
    lines = ['## 清理后复拍', '',
             'recheck 两组均无针。下表差值为每张复拍锥尖减对应相机的 formal2 全部有效帧均值。'
             'u 向右，v 向下。两次采集未做独立的像素配准，差值表示画面变化。'
             '完整坐标见 [recheck_comparison.csv](recheck_comparison.csv)。', '',
             '| 图像 | 新最高点 u / v (px) | 旧中位 Δu / Δv (px) | 新最高点 Δu / Δv (px) |',
             '|---|---:|---:|---:|']
    for row in rows:
        if row['cone_ok']:
            lines.append(f'| {row["image"]} | {row["recheck_u_px"]:.3f} / {row["recheck_v_px"]:.3f} | '
                         f'{row["median_delta_u_px"]:+.3f} / {row["median_delta_v_px"]:+.3f} | '
                         f'{row["delta_u_px"]:+.3f} / {row["delta_v_px"]:+.3f} |')
        else:
            lines.append(f'| {row["image"]} | {row["diagnostic"]} | — | — |')
    return lines


def tolerance_report(observations):
    tol = AutoBaselineConfig().dual_gap_tolerance_mm
    rows = []
    groups = {view: station_groups(items) for view, items in observations.items()}
    for trim in (False, True):
        pairs = []
        for station, front in groups['front'].items():
            side = groups['side'][station]
            if trim:
                front, side = front[1:-1], side[1:-1]
            pairs.extend(RefConeGapPair(f.gap, s.gap) for f, s in zip(front, side, strict=True))
        valid = [pair for pair in pairs if pair.difference_mm is not None]
        deltas = np.array([pair.difference_mm for pair in valid])
        rejects = [sum(not pair.agrees(t) for pair in valid) for t in (.05, tol)]
        rows.append((trim, len(pairs), deltas, *rejects))
    lines = ['### 对刀基准两路一致性门限复放', '',
             '以正面减侧面为正。仅双路均有有效间隙时进入一致性判定。无有效间隙的帧由识别联锁拦截。'
             '以同一组新 Z 间隙分别重放旧门限和新门限。', '',
             '| 样本 | 有效 / 总对数 | 均值 / σ (mm) | 最小 / P05 / 中位 / P95 / 最大 (mm) | '
             f'旧 0.05 mm 拦截 | 新 {tol:.2f} mm 拦截 |',
             '|---|---:|---:|---|---:|---:|']
    for trim, total, deltas, old, new in rows:
        spread = ' / '.join(f'{v:+.5f}' for v in np.percentile(deltas, [0, 5, 50, 95, 100]))
        label = '停留去首尾' if trim else '全部停留'
        lines.append(f'| {label} | {len(deltas)}/{total} | {deltas.mean():+.5f} / {deltas.std():.5f} | '
                     f'{spread} | {old}/{len(deltas)} | {new}/{len(deltas)} |')
    return lines


def paired_station_comparison(output, observations, calibrations):
    rows, differences = [], []
    fronts = station_groups(observations['front'])
    sides = station_groups(observations['side'])
    for station, front_group in fronts.items():
        pairs = [(f, s) for f, s in zip(front_group[1:-1], sides[station][1:-1], strict=True)
                 if f.gap.ok and s.gap.ok]
        if not pairs:
            continue
        old_front, old_side, new_front, new_side = np.array([
            (f.gap.axis_gap_mm, s.gap.axis_gap_mm, f.gap.gap_z_mm, s.gap.gap_z_mm) for f, s in pairs
        ]).T
        old_delta, new_delta = old_front - old_side, new_front - new_side
        differences.extend(zip(old_delta, new_delta))
        xyz = np.mean([f.frame.xyz for f, _ in pairs], axis=0)
        rows.append(dict(station=station, pairs=len(pairs), actual_x_mm=xyz[0], actual_y_mm=xyz[1], actual_z_mm=xyz[2],
                         front_axis_mm=old_front.mean(), side_axis_mm=old_side.mean(),
                         front_gap_z_mm=new_front.mean(), side_gap_z_mm=new_side.mean(),
                         axis_difference_mm=old_delta.mean(), gap_z_difference_mm=new_delta.mean()))
    dump_csv(output / 'station_gap_comparison.csv', rows, list(rows[0]))
    deltas = np.asarray(differences)
    lines = [
        '### 按停留位置比较轴向法和 Z 间隙', '',
        '去掉停留段首尾，在两种算法中使用同一组有效图像、针尖坐标和比例。'
        '差值为正面减侧面。首行统计逐帧配对，随后列出每次停留的均值。'
        '完整数值见 [station_gap_comparison.csv](station_gap_comparison.csv)。', '',
        '| 样本 | 轴向差均值 / σ / 最大绝对差 (mm) | Z 间隙差均值 / σ / 最大绝对差 (mm) |',
        '|---|---:|---:|',
    ]
    for label, values in ((f'{len(deltas)} 对帧', deltas),
                          (f'{len(rows)} 个等权停留段', np.array([[r['axis_difference_mm'], r['gap_z_difference_mm']] for r in rows]))):
        cells = [' / '.join(f'{v:.5f}' for v in (a.mean(), a.std(), max(abs(a)))) for a in values.T]
        lines.append(f'| {label} | {cells[0]} | {cells[1]} |')
    lines.extend(['', *tolerance_report(observations), '',
                  '| 段首序号 | XYZ (mm) | 帧数 | 轴向正/侧 (mm) | Z 间隙正/侧 (mm) | 轴向差 → Z 差 (mm) |',
                  '|---:|---|---:|---:|---:|---:|'])
    for r in rows:
        xyz = fmt_vec([r[f'actual_{axis}_mm'] for axis in 'xyz'])
        lines.append(f'| {r["station"]} | {xyz} | {r["pairs"]} | {r["front_axis_mm"]:.4f} / {r["side_axis_mm"]:.4f} | '
                     f'{r["front_gap_z_mm"]:.4f} / {r["side_gap_z_mm"]:.4f} | '
                     f'{r["axis_difference_mm"]:+.4f} → {r["gap_z_difference_mm"]:+.4f} |')
    lines.extend(['', '| 去段首尾的 Z 停留 | 轴向 Δgap 对 ΔZ RMS / 最大 (mm) | Z 间隙 Δgap 对 ΔZ RMS / 最大 (mm) |',
                  '|---|---:|---:|'])
    for view in VIEWS:
        errors = [z_analysis(observations[view], calibrations[view], field=field, trim=True)[4]
                  for field in ('axis_gap_mm', 'gap_z_mm')]
        lines.append(f'| {LABEL[view]} | {rms(errors[0]):.5f} / {max(abs(errors[0])):.5f} | '
                     f'{rms(errors[1]):.5f} / {max(abs(errors[1])):.5f} |')
    return lines


def write_report(capture, output, observations, calibrations, repeatability, analyses, boundary):
    both = [RefConeGapPair(front.gap, side.gap)
            for front, side in zip(*(observations[view] for view in VIEWS), strict=True)]
    deltas = np.array([pair.difference_mm for pair in both if pair.difference_mm is not None])
    nearest = min(obs.gap.gap_z_mm for items in observations.values() for obs in items if obs.gap.ok)
    noise_std = max(repeatability[view][2] for view in VIEWS)
    noise_max = max(repeatability[view][3] for view in VIEWS)
    z_max = max(np.max(np.abs(analyses[view][4])) for view in VIEWS)
    pair_max = np.max(np.abs(deltas))
    lateral = max(max(abs(analyses[view][-1][:2])) for view in VIEWS)
    # Illustrative one-sided allowance for the observed random scatter alone.
    random_allowance = max(3 * noise_std, noise_max)
    lines = [
        '# T99-C 锥顶最高点与双路间隙实拍分析', '',
        '## 结论', '',
        '- 取平台内经三列中值滤波的最高半灰度穿越高度，投影回锥轴。旧轴中位数仍随结果输出。'
        'formal2 标注对照、清理后复拍对照和 0.15 mm 门限复放见下表。',
        f'- 任务描述的最近间隙约 3.7 mm，本分析按逐路新拟合比例换算的最小读数为 **{nearest:.3f} mm**。'
        '两者都属于毫米级间隙，绝对零点待外部标定。固定标准尖达到亚像素重复性，'
        f'停留段间隙散布最大 **{noise_std:.4f} mm（1σ）**，相对段均值最大偏差 **{noise_max:.4f} mm**。'
        f'Z 方向按 1:1 变化的最大观测残差为 **{z_max:.4f} mm**，双路最大绝对差为 **{pair_max:.4f} mm**。',
        '- **0.5 mm 守卫**的间隙预算远大于本次测到的重复性和 Z 方向变化残差，测量精度有余量。'
        '正式接入前需实拍覆盖 0.5 mm，并验证两路质量拒绝、侧向偏置和针锥影像粘连时的停机行为。',
        f'- **0.05 mm 摸到**需要限制间隙被高估。仅给本次随机散布留单向余量，取 3σ 和最大段内偏差的较大值约 '
        f'**{random_allowance:.4f} mm**，对应读数至少 **{.05+random_allowance:.4f} mm**。'
        '还须加上近距标定得到的单向系统误差上界和控制余量。现有数据无法给出总余量，也无法验证 0.05 mm 阈值。',
        '- 第 142–175 组双路均无可见针影，可直接对照第 141、142 组叠加图。'
        '新门限消除了有针影帧中由旧对比度及轴残差门限触发的粗定位。'
        '近距与接触行为只有合成测试证据。', '',
        '## 样本、比例与间隙', '',
        f'共 {len(both)} 组双路图像。连续至少 3 组 XYZ 各轴极差 ≤ {POSITION_BAND_MM:.3f} mm 归为停留段，'
        '其余归为过渡或短段。坐标来自 index.csv 的实际位置，约每秒一次，无法确认帧曝光瞬间状态。'
        '精定位是 Trident 默认单帧精定位。每段去首尾后至少有 2 张精定位时，用停留段均值等权拟合 '
        '`(u, v) = b + J·(XYZ − XYZ原点)`。锥尖是两侧夹角平分线与平台最高高度线的交点。高度线垂直于锥轴，旧中位点保存在对照字段。正面取 J 的 X/Z 两列，侧面取 Y/Z 两列，对针尖减锥尖的 uv 差解出 ΔZ。轴向投影乘以 1/|dv/dZ| 保存在对照字段。'
        '负投影保留符号，影像间隙不可分辨时拒绝输出间隙值。', '',
        '| 相机 | 停留段数 | 雅可比 u 行 [X, Y, Z] (px/mm) | 雅可比 v 行 [X, Y, Z] (px/mm) | 竖直比例 (mm/px) | 留一停留段 v 残差 RMS / 最大 (mm) |',
        '|---|---:|---|---|---:|---:|',
    ]
    for view in VIEWS:
        cal = calibrations[view]
        lines.append(f'| {LABEL[view]} | {cal.station_count} | {fmt_vec(cal.jacobian[0])} | '
                     f'{fmt_vec(cal.jacobian[1])} | {cal.mm_per_px:.7f} | '
                     f'{cal.lopo_v_rms_mm:.5f} / {cal.lopo_v_max_mm:.5f} |')
    lines.extend(['', '直接检验 Δgap 与 ΔZ 时，仅使用横向处于原点 ±0.035 mm 的停留帧。对每段均值拟合斜率和截距，'
                  '再将该段内的精定位帧代入两种模型，以下最大值均指绝对残差。固定斜率模型只估计截距。'
                  '最后一列用其余 Z 停留段拟合经验直线来预测留出段均值，检查局部线性。比例来自同一采集，'
                  '因此 Z 变化残差衡量相对一致性，绝对零点仍需外部标定。', '',
                  '| 相机 | 有效间隙帧数 / 范围 (mm) | Z 帧数 | 拟合斜率 (mm/mm) | 固定斜率 1，RMS / 最大 (mm) | 自由斜率，RMS / 最大 (mm) | 留一 Z 段 RMS / 最大 (mm) |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for view in VIEWS:
        z, _, slope, _, fixed, fit, held, _ = analyses[view]
        values = [obs.gap.gap_z_mm for obs in observations[view] if obs.gap.ok]
        lines.append(f'| {LABEL[view]} | {len(values)} / {min(values):.3f}–{max(values):.3f} | '
                     f'{len(z)} | {slope:.6f} | {rms(fixed):.5f} / {max(abs(fixed)):.5f} | '
                     f'{rms(fit):.5f} / {max(abs(fit)):.5f} | {rms(held):.5f} / {max(abs(held)):.5f} |')
    for view in VIEWS:
        z, gap, _, _, fixed, *_ = analyses[view]
        offset = gap[0] - z[0] - fixed[0]
        transitions = [(obs.frame.sequence, obs.gap.gap_z_mm - obs.frame.xyz[2] - offset)
                       for obs in observations[view] if obs.gap.ok and obs.frame.station is None
                       and np.max(abs(obs.frame.xyz[:2] - ORIGIN[:2])) <= POSITION_BAND_MM]
        if transitions:
            seq, error = max(transitions, key=lambda item: abs(item[1]))
            lines.append(f'\n{LABEL[view]}横向原点附近另有 {len(transitions)} 张过渡或短段帧。'
                         f'使用同一固定斜率模型，最大绝对残差见组 {seq}（带符号 {error:+.4f} mm）。'
                         '跨时刻的位置和图像偏差可大于停留精度，应在联动验证时核对时间配对。')
    lines.extend(['', *paired_station_comparison(output, observations, calibrations)])
    lines.extend([
        '', f'双路同帧配对 {len(deltas)} 组。正面减侧面，平均 {deltas.mean():+.4f} mm，'
        f'总体标准差 {deltas.std():.4f} mm，RMS {rms(deltas):.4f} mm，'
        f'范围 {deltas.min():+.4f} 至 {deltas.max():+.4f} mm，最大绝对差 {pair_max:.4f} mm。',
        '', '### 系统误差与用途',
        '', '轴向法把横向运动混入间隙。雅可比法消除了各路可观测横向分量，'
        '视线方向的运动仍会通过成像交叉项进入本路 Z。双路差值无法量出共同零点偏差。',
        f'轴向法的最大横向灵敏度为 {lateral:.4f} mm/mm。',
        '',
    ])
    for view in VIEWS:
        j = calibrations[view].jacobian
        sensitivities = np.linalg.solve(observable_jacobian(j, view), j)[1]
        lines.append(f'- {LABEL[view]}轴向 / 雅可比法对 [ΔX, ΔY, ΔZ] 的灵敏度 '
                     f'{fmt_vec(analyses[view][-1], 5)} / {fmt_vec(sensitivities, 5)} mm/mm。')
    centered = [pair.difference_mm for pair, obs in zip(both, observations['front'], strict=True)
                if pair.difference_mm is not None and
                np.max(abs(obs.frame.xyz[:2] - ORIGIN[:2])) <= POSITION_BAND_MM]
    lines.extend([
        f'- 横向原点附近 {len(centered)} 对的双路差均值 {np.mean(centered):+.4f} mm，'
        f'总体标准差 {np.std(centered):.4f} mm，最大绝对差 {np.max(np.abs(centered)):.4f} mm。',
        '- 针尖出平面离焦和透视比例变化、针尖三棱齿的投影差、锥侧反光造成的灰度边缘偏移、'
        '磨平面的边缘形貌与镜头畸变，均可改变固定偏差或尺度。停留段随机量也含少量实际位置散布。'
        '最小实拍间隙离 0.05 mm 尚远，针锥轮廓重叠或粘连时的实拍误差和检测率待测。',
        '', '## 固定锥尖与停留段重复性', '',
        '| 相机 | 锥尖成功 | 锥尖 u/v 总体 σ (px) | 锥尖 u/v 极差 (px) |'
        ' 针尖 u/v 合并段内 σ (px) | 各停留段最大 u/v σ (px) | 间隙段内 σ / 最大绝对偏差 (mm) |',
        '|---|---:|---|---|---|---|---:|',
    ])
    shifts = []
    for view in VIEWS:
        items = observations[view]
        uv, shift, slope, (low, q1, q3, high) = cone_statistics(items)
        tip_std, max_std, gap_std, gap_max, *_ = repeatability[view]
        lines.append(f'| {LABEL[view]} | {len(uv)}/{len(items)} | {fmt_vec(uv.std(axis=0))} |'
                     f' {fmt_vec(np.ptp(uv, axis=0))} | {fmt_vec(tip_std)} | {fmt_vec(max_std)} |'
                     f' {gap_std:.5f} / {gap_max:.5f} |')
        shifts.append(f'- {LABEL[view]}近四分组（{low:.3f}–{q1:.3f} mm）减远四分组'
                      f'（{q3:.3f}–{high:.3f} mm）的平均锥尖差 Δ(u, v) 为 {fmt_vec(shift)} px，'
                      f'全部有效样本线性趋势 {fmt_vec(slope)} px/mm。')
        cone_results = [obs.cone for obs in items if obs.cone.ok]
        shifts.append(f'- {LABEL[view]}锥半角中位 {np.median([c.half_angle_deg for c in cone_results]):.2f}°，'
                      f'平台宽 {np.median([c.platform_width_px for c in cone_results]):.2f} px，'
                      f'左右侧正交拟合残差中位 {fmt_vec(np.median([c.side_rms_px for c in cone_results], axis=0))} px，'
                      f'侧边 10–90% 灰度过渡宽度中位 {np.median([c.edge_width_px for c in cone_results]):.2f} px。')
    lines.extend(['', '停留重复性以精定位的帧计算。逐帧减去各自停留段均值后合并计算 1σ 与最大绝对偏差，'
                  '各段 u/v 标准差、含粗定位标准差和位置见 [dwell_stats.csv](dwell_stats.csv)。'
                  '固定锥尖统计使用所有有效帧，包括工具针离开画面后的采样。', '', *shifts,
                  '', '### 停留段边界与时序', '',
                  'PLC 记录尚在同一停留位置时，侧面出现与下一采样位置方向一致的横向跳变。'
                  '以下对照使用每段前序精定位 u 中位数为基准，预计位移来自下一组编码器位置和侧面雅可比。'])
    for before, tail, after, du, du_next in boundary:
        seq = tail.frame.sequence
        lines.append(f'- 组 {seq} 的侧面 u 偏移 {du:+.2f} px，下一组 {after.frame.sequence} '
                     f'编码器位移预计 {du_next:+.2f} px。'
                     f' [偏移前](side_boundary_{before.frame.sequence}.png) · '
                     f'[段末](side_boundary_{seq}.png) · '
                     f'[下一组](side_boundary_{after.frame.sequence}.png)')
    lines.extend(['', '这些偏移与相机帧已进入下一位置、PLC 样本仍属于前一位置相符。'
                  'index.csv 的时间字段用于溯源，缺少两路曝光时刻，无法确定具体是哪一级时序。'
                  '保留全样本结果，同时去掉每段首尾各一帧，检查段内结果对边界的敏感性。', ''])
    for view in VIEWS:
        _, _, _, _, uv_std, gap_std, gap_max = repeatability[view]
        lines.append(f'- {LABEL[view]}去掉段首尾后的针尖 u/v 合并段内 σ {fmt_vec(uv_std)} px，'
                     f'间隙合并段内 σ {gap_std:.5f} mm，最大绝对偏差 {gap_max:.5f} mm。')
    lines.extend(['', '## 针尖闪烁与失败诊断'])
    for view in VIEWS:
        lines.extend(['', f'### {LABEL[view]}', '', *failure_details(observations[view])])
    lines.extend([
        '', '正面小对比度样本的针仍可见，粗定位帧保有坐标。预览对粗定位使用黄色标记，对精定位使用绿色，'
        '且自动焦点跟踪采用精定位质量门。离线重放支持质量状态切换这一解释。若现场看到十字标记完全消失，'
        '需同时记录预览原帧、时间、诊断及跟踪状态，才能定位其触发条件。',
        '', '设备配置的正面和侧面 max_axis_rms_px 仍显式为 0.70 px。'
        '该配置加载时覆盖代码 1.20 px 默认值，保留正面 3 帧轴残差失败。'
        '末端剖面支持仍要求至少 30 灰度级，'
        '最终状态的对比度门限改为 25 灰度级，运动畸变门保持 2.0 px。'
        '边缘宽度在 Trident 中仅为观测量。若用于标定，应优先配对每路曝光时刻与位置采样，'
        '并以停止后确认静稳的帧重算重复性和坐标映射。', '',
        '## 数据与图', '',
        '- [逐帧数据 per_frame.csv](per_frame.csv) 含双路状态、质量、比例换算后间隙和双路差。'
        '无值留空，`tool_visible` 是顶部中央针影的独立判据。', '',
    ])
    for view in VIEWS:
        files = [(f'{view}_cone_{label}.png', text) for label, text in
                 (('near', '近端叠加'), ('middle', '中位叠加'), ('far', '远端叠加'))]
        files.extend([(f'{view}_gap_vs_z.png', '间隙对 Z'), (f'{view}_failure_counts.png', '失效分布')])
        files.extend((path.name, f'失败示例 {i}') for i, path in
                     enumerate(sorted(output.glob(f'{view}_failure_*.png')), 1) if path.stem.rsplit('_', 1)[-1].isdigit())
        before = f'{view}_before_absence.png'
        if (output / before).exists():
            files.append((before, '针影消失前对照'))
        links = ' · '.join(f'[{text}]({file})' for file, text in files)
        lines.append(f'- {LABEL[view]} {links}')
    lines.extend(['', *compare_recheck(capture, output, observations)])
    (output / 'report.md').write_text('\n'.join(lines) + '\n\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=CAPTURE, help='包含 formal2、annotate 和 recheck 的目录')
    parser.add_argument('--annotations-only', action='store_true', help='只重跑标注比较并更新报告末节')
    args = parser.parse_args()
    output = args.capture / 'analysis' / 't99c'
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if not args.annotations_only:
        observations = collect(read_frames(args.capture / 'formal2'))
        calibrations = {view: fit_calibration(items) for view, items in observations.items()}
        for view, items in observations.items():
            for obs in items:
                calibration = calibrations[view]
                obs.gap = measure_gap(obs.tip, obs.cone, calibration.mm_per_px,
                                      view=view, jacobian=calibration.jacobian)
        write_frames(output, observations)
        repeatability = station_statistics(output, observations)
        analyses = {view: z_analysis(items, calibrations[view]) for view, items in observations.items()}
        for view in VIEWS:
            plots(output, observations, view, analyses[view])
        boundary = boundary_displacements(observations['side'], calibrations['side'])
        for before, tail, after, *_ in boundary:
            for obs in (before, tail, after):
                overlay(output / f'side_boundary_{obs.frame.sequence}.png', 'side', obs)
        write_report(args.capture, output, observations, calibrations, repeatability, analyses, boundary)
    capture_option = f' --capture {shlex.quote(str(args.capture))}' if args.capture != CAPTURE else ''
    command = ('PYTHONPATH=src .venv/bin/python -m nest_clear.tools.analyze_cone_capture'
               f'{capture_option} --annotations-only')
    report_annotations(args.capture, output, command)
    print(output / 'report.md')


if __name__ == '__main__':
    main()
