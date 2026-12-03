"""双路帧中值、针尖跟随测量及自动建立画面。"""

from pathlib import Path

import cv2
import numpy as np

from nest_clear.paths import live_image_file
from nest_clear.record.live import write_live
from nest_clear.tooltip.factory import make_tip_detector, tip_motion_reason
from nest_clear.tooltip.focus_metrics import focus_metrics

from .auto_search import Sample, VIEWS
from .session import _draw_labels
from .tip_display import hold_image_path, publish_hold_deadline
from .tip_display_image import held_marker


class FocusCapture:
    def __init__(self, detection, config):
        self.config = config
        self.detectors = {name: make_tip_detector(detection[name]) for name in VIEWS}
        self.trident = {name for name in VIEWS if detection[name].get('method', 'trident') == 'trident'}
        self.motion_limits = {name: detection[name].get('max_distortion_axis_rms_px', 2.0) for name in VIEWS}

    def measure_frame(self, name, frame):
        detector = self.detectors[name]
        if name in self.trident:
            hit = detector.detect(frame, focus_roi_px=self.config.focus_roi_px)
        else:
            hit = detector.detect(frame)
        if hit.point_uv is None or not np.all(np.isfinite(hit.point_uv)):
            return None, None, None, hit.diagnostic, None
        if motion := tip_motion_reason(hit, self.motion_limits[name]):
            return None, None, None, motion, None
        guard_uv = hit.point_uv if hit.focused and not hit.coarse else None
        if name in self.trident:
            focus = (hit.sharpness or {}).get('band_gradient_p995')
            edge = hit.edge_width_px
            contrast = hit.tip_contrast
        else:
            metrics = focus_metrics(frame, tip=hit.point_uv, roi_size=self.config.focus_roi_px)
            edge = metrics['edge_width_px']
            contrast = metrics['contrast']
            focus = 1.0 / edge if edge else None
        if contrast is None or contrast < self.config.min_focus_contrast or not focus or not edge:
            return hit.point_uv, None, None, '针尖附近清晰度或对比度不足', guard_uv
        return hit.point_uv, focus, edge, '', guard_uv

    def measure(self, images, xyz):
        allowed = {self.config.frames_per_view, self.config.scan_frames_per_view}
        counts = {len(images.frames[name]) for name in VIEWS}
        if len(counts) != 1:
            raise ValueError(f'双路采集帧数不一致：{ {name: len(images.frames[name]) for name in VIEWS} }')
        views = {}
        for name in VIEWS:
            frames = images.frames[name]
            if len(frames) not in allowed:
                raise ValueError(f'{name} 采集帧数错误：{len(frames)}')
            rows = [self.measure_frame(name, frame) for frame in frames]
            minimum = len(rows) // 2 + 1
            points = [row[0] for row in rows if row[0] is not None]
            measured = [row for row in rows if row[1] is not None]
            views[name] = {
                'uv': np.median(points, axis=0).tolist() if len(points) >= minimum else None,
                'focus': float(np.median([r[1] for r in measured])) if len(measured) >= minimum else None,
                'edge': float(np.median([r[2] for r in measured])) if len(measured) >= minimum else None,
                'size': list(frames[0].shape[:2][::-1]),
                'frame_uvs': [list(map(float, row[0])) if row[0] is not None else None for row in rows],
                'guard_uvs': [list(map(float, row[4])) if row[4] is not None else None for row in rows],
                'identified_frames': len(points),
                'measured_frames': len(measured),
                'total_frames': len(rows),
                'reasons': list(dict.fromkeys(row[3] for row in rows if row[3])),
                'frames': [
                    {
                        'index': idx,
                        'ok': row[0] is not None,
                        'measured': row[1] is not None,
                        'reason': row[3],
                        'uv': list(map(float, row[0])) if row[0] is not None else None,
                        'edge_width_px': float(row[2]) if row[2] is not None else None,
                    }
                    for idx, row in enumerate(rows, 1)
                ],
            }
        return Sample(xyz, views)


def write_image(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.stem}.tmp{path.suffix}')
    try:
        if not cv2.imwrite(str(temp), frame):
            raise OSError(f'保存图片失败：{path}')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_raw_images(root, images):
    """在检测与判定完成前立即发布本组采到的原始画面到实时目录。"""
    for name in VIEWS:
        frames = getattr(images, 'frames', {}).get(name, ())
        if not frames:
            continue
        frame = frames[len(frames) // 2]
        display = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
        write_live(root, f'auto_baseline_{name}', display, quality=85)


def publish_images(root, images, sample, search, *, mark_baseline=False, holds=None, result_images=None):
    ratios = search.ratios(sample)
    for name in VIEWS:
        frame = images.frames[name][len(images.frames[name]) // 2]
        image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        uv = sample.views[name]['uv']
        ratio = ratios[name]
        if uv is not None:
            point = tuple(map(round, uv))
            color = (40, 50, 220)
            if search.edge_ok(sample, name) and (ratio is None or ratio >= search.cfg.fallback_ratio):
                color = (36, 134, 24) if ratio is not None and ratio >= search.cfg.pass_ratio else (0, 180, 255)
            x, y = point
            cv2.rectangle(image, (x-34, y-34), (x+34, y+34), color, 3)
            cv2.drawMarker(image, point, color, cv2.MARKER_CROSS, 25, 3)
        elif result_images is not None:
            h, w = image.shape[:2]
            color = (40, 50, 220)
            cv2.rectangle(image, (0, 0), (w - 1, h - 1), color, 2)
            cv2.putText(image, 'TIP NOT FOUND', (12, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2, cv2.LINE_AA)
        cone = getattr(sample.clearance, name).cone if sample.clearance is not None else None
        if cone is not None and cone.ok:
            u, v = cone.point_uv
            cone_color = (0, 135, 255) if cone.gap_resolvable else (40, 50, 220)
            bottom = image.shape[0] - 1
            for slope, intercept in (cone.left_side, cone.right_side):
                cv2.line(image, (round(slope*v+intercept), round(v)),
                         (round(slope*bottom+intercept), bottom), cone_color, 1, cv2.LINE_AA)
            cv2.drawMarker(image, (round(u), round(v)), cone_color, cv2.MARKER_CROSS, 34, 3)
        if mark_baseline and search.best:
            x, y = map(round, search.best.views[name]['uv'])
            color = (20, 140, 30) if search.grade == 'pass' else (0, 155, 225)
            cv2.circle(image, (x, y), 20, color, 3)
            cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 39, 3)
            image = _draw_labels(image, [((x+40, y+16), '基准点（本次建立）', 'New baseline point', color, 28)])
        path = live_image_file(root, f'auto_baseline_{name}')
        hold = (holds or {}).get(name)
        if hold:
            labels = []
            held = image.copy()
            held_marker(held, hold['values']['tip_uv'], labels)
            write_image(hold_image_path(path), _draw_labels(held, labels))
            publish_hold_deadline(path, hold)
        if result_images is not None:
            result_images[name] = image
        write_image(path, image)
        if not hold:
            publish_hold_deadline(path, None)


def archive_images(directory, images, label):
    for name in VIEWS:
        for i, frame in enumerate(images.frames[name], 1):
            write_image(directory / f'{label}_{name}_{i:02}.png', frame)
