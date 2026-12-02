"""工具偏移图像处理放在 worker 线程，不阻塞行为树时钟。"""
import inspect
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from autoweaver.worker import AsyncRequestWorker

from nest_clear.tooloffset.detection import detect
from nest_clear.baseline.tip_display import HOLD_TEXT, TipDisplay, TipDisplayConfig, display_frames
from nest_clear.record.live import write_live, write_tip_images

RING_COLOR = (60, 220, 60)       # BGR: 绿色圆环中心与拟合线
CROSS_COLOR = (220, 30, 220)     # 紫色十字中心
PRINCIPAL_COLOR = (255, 150, 0)  # 蓝色主点


def ellipse_points(target):
    c = np.asarray(target.marker, dtype=float)
    right = ((c[1]-c[0]) + (c[2]-c[3])) / 8
    down = ((c[3]-c[0]) + (c[2]-c[1])) / 8
    (_, _), (a, b), angle = target.ellipse
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    result = []
    for theta in np.linspace(0, 2*np.pi, 150):
        local = rotation @ np.array([a/2*np.cos(theta), b/2*np.sin(theta)]) / 20
        result.append(np.asarray(target.ring_uv) + right*local[0] + down*local[1])
    return np.asarray(result)


def render_annotations(image, targets, current, principal):
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for target in targets:
        selected = target.index == current
        color, thickness = ((0, 220, 255), 4) if selected else ((150, 150, 150), 1)
        p = tuple(np.rint(target.ring_uv).astype(int))
        cv2.polylines(overlay, [np.rint(ellipse_points(target)).astype(np.int32)], True, color, thickness, cv2.LINE_AA)
        cv2.drawMarker(overlay, tuple(np.rint(target.cross_uv).astype(int)), color, cv2.MARKER_CROSS, 35 if selected else 15, thickness)
        if selected:
            marker = np.asarray(target.marker, dtype=float)
            scale = (np.linalg.norm(marker[1]-marker[0]) + np.linalg.norm(marker[3]-marker[0])) / 8
            center = np.asarray(target.ring_uv)
            low = np.minimum(center - 5.5*scale, marker.min(axis=0)) - 8
            high = np.maximum(center + 5.5*scale, marker.max(axis=0)) + 8
            x0, y0 = np.rint(low).astype(int); x1, y1 = np.rint(high).astype(int)
            cv2.rectangle(overlay, (x0,y0), (x1,y1), (0,255,255), 12, cv2.LINE_AA)
            cv2.putText(overlay, target.label, (max(0,x0), max(70,y0-18)), cv2.FONT_HERSHEY_SIMPLEX, 6.0, (0,255,255), 9, cv2.LINE_AA)
        else:
            cv2.putText(overlay, target.label, (p[0]+12,p[1]-12), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1, cv2.LINE_AA)
    cv2.drawMarker(overlay, tuple(np.rint(principal).astype(int)), PRINCIPAL_COLOR, cv2.MARKER_CROSS, 70, 4)
    return overlay


def render_crop(image, target, principal):
    source = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    center = np.asarray(target.ring_uv)
    marker = np.asarray(target.marker)
    scale = np.mean([np.linalg.norm(marker[1]-marker[0]), np.linalg.norm(marker[3]-marker[0])]) / 4
    # 至少覆盖十字臂周围 6.5 mm，且完整包含相邻 ArUco。
    low = np.minimum(center - 6.5*scale, marker.min(axis=0) - scale)
    high = np.maximum(center + 6.5*scale, marker.max(axis=0) + scale)
    margin = 2
    x0, y0 = np.maximum(np.floor(low).astype(int)-margin, 0)
    x1, y1 = np.minimum(np.ceil(high).astype(int)+margin, [source.shape[1],source.shape[0]])
    if x1 <= x0 or y1 <= y0: raise ValueError('目标放大图范围无效')
    factor = 480. / (x1-x0)
    crop = cv2.resize(source[y0:y1,x0:x1], (480, max(1,round((y1-y0)*factor))), interpolation=cv2.INTER_CUBIC)
    def pixel(p): return tuple(np.rint((np.asarray(p)-[x0,y0])*factor).astype(int))
    points = np.rint((ellipse_points(target)-[x0,y0])*factor).astype(np.int32)
    cv2.polylines(crop, [points], True, RING_COLOR, 1, cv2.LINE_AA)
    cv2.circle(crop, pixel(target.ring_uv), 3, RING_COLOR, -1, cv2.LINE_AA)
    cv2.drawMarker(crop, pixel(target.cross_uv), CROSS_COLOR, cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)
    if x0 <= principal[0] < x1 and y0 <= principal[1] < y1:
        cv2.drawMarker(crop, pixel(principal), PRINCIPAL_COLOR, cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)
    # OpenCV 自带字体不支持中文。
    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    for path in ('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'):
        try:
            font = ImageFont.truetype(path, 16); break
        except OSError: continue
    else: font = ImageFont.load_default()
    label = f'{target.label} 圆环-十字差 {target.cross_error_mm:.3f}mm'
    draw.rectangle((0,0,480,23), fill='white')
    draw.text((4,2), label, font=font, fill=(0,0,0))
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


class ToolOffsetWorker(AsyncRequestWorker):
    name = 'tooloffset'

    @staticmethod
    def _make_ref_tip_top_detector(cfg):
        if cfg['backend'] == 'rings':
            from nest_clear.tooloffset.ref_tip_top_rings import (
                RefTipTopRingsConfig,
                RefTipTopRingsDetector,
            )

            rings_cfg = RefTipTopRingsConfig(
                min_rings=int(cfg.get('rings_min_count', 8)),
                dark_window=bool(cfg.get('dark_window', True)),
                dark_surround_ratio=float(cfg.get('dark_surround_ratio', 0.65)),
                flat_top_clamp_px=cfg.get('flat_top_clamp_px', 2.0),
            )
            return RefTipTopRingsDetector(rings_cfg)
        from nest_clear.tooloffset.ref_tip_top import RefTipTopDetector

        return RefTipTopDetector(cfg)

    def _execute_triangulate_shot(self, payload):
        """保存每帧原图与检测诊断，取成功帧中位数并输出代表帧叠加图。"""
        ctx = payload['context']
        shot_idx = payload['shot_index']
        attempt = payload['attempt']
        cfg = ctx.config.tool_offset['ref_tip_top']
        cfg_tri = ctx.config.tool_offset['triangulation']
        backend = cfg['backend']
        detector = self._make_ref_tip_top_detector(cfg)

        directory = ctx.events.run_directory
        subdir = payload.get('subdir', 'tooloffset')
        if directory is not None:
            directory = directory / subdir / payload['session']['directory']
            directory.mkdir(parents=True, exist_ok=True)
        prefix = f'tri_s{shot_idx:02d}'
        if attempt > 1:
            prefix += f'_a{attempt}'

        def save_image(suffix, image):
            if directory is None:
                return None
            path = directory / f'{prefix}_{suffix}.png'
            if not cv2.imwrite(str(path), image):
                raise OSError(f'保存三角定位图像失败：{path}')
            return str(path.relative_to(ctx.events.directory))

        images = [item[0] if isinstance(item, tuple) else item for item in payload['frames']]
        raw_paths = [save_image(f'f{i}_raw', image) for i, image in enumerate(images, 1)]
        h0, w0 = images[0].shape[:2]
        predicted_uv = payload.get('predicted_uv')
        if subdir == 'conedepth':
            roi = (0, 0, w0, h0)
        elif predicted_uv is not None:
            half = int(cfg_tri.get('search_half_px', 300))
            pu, pv = float(predicted_uv[0]), float(predicted_uv[1])
            roi = (
                max(0, int(round(pu - half))),
                max(0, int(round(pv - half))),
                min(w0, int(round(pu + half))),
                min(h0, int(round(pv + half))),
            )
            if roi[2] - roi[0] < 48 or roi[3] - roi[1] < 48:
                margin = float(cfg_tri['center_margin_frac'])
                roi = (
                    int(round(margin * w0)),
                    int(round(margin * h0)),
                    int(round((1.0 - margin) * w0)),
                    int(round((1.0 - margin) * h0)),
                )
        else:
            margin = float(cfg_tri['center_margin_frac'])
            roi = (
                int(round(margin * w0)),
                int(round(margin * h0)),
                int(round((1.0 - margin) * w0)),
                int(round((1.0 - margin) * h0)),
            )

        accepts_roi = 'roi' in inspect.signature(detector.detect).parameters
        results = [detector.detect(image, roi=roi) if accepts_roi else detector.detect(image) for image in images]
        max_jump_px = float(cfg_tri.get('frame_outlier_px', 10.0))
        anchor_uv = None
        frame_records = []
        success = []
        frame_means = []
        for idx, (image, res) in enumerate(zip(images, results)):
            frame_mean = float(np.mean(image))
            frame_means.append(frame_mean)
            raw_ok = res.point_uv is not None and res.focused
            outlier = False
            diag = res.diagnostic
            if raw_ok:
                if anchor_uv is None:
                    anchor_uv = res.point_uv
                else:
                    jump = math.hypot(res.point_uv[0] - anchor_uv[0], res.point_uv[1] - anchor_uv[1])
                    if jump > max_jump_px:
                        outlier = True
                        raw_ok = False
                        diag = f'与首帧偏差 {jump:.2f} px 超过阈值 {max_jump_px:g} px（离群剔除）'
            ok = raw_ok
            if ok:
                success.append(idx)
            details = (
                {'ring_count': res.ring_count, 'extrap_rms_px': res.extrap_rms_px}
                if backend == 'rings' else
                {'contrast': res.contrast, 'edge_rms_px': res.edge_rms_px, 'apex_angle_deg': res.apex_angle_deg}
            )
            frame_records.append({
                'frame': idx + 1,
                'raw_path': raw_paths[idx],
                'uv': res.point_uv,
                'ok': ok,
                'outlier': outlier,
                'image_mean': round(frame_mean, 2),
                'quality': res.quality,
                'focused': res.focused,
                'elapsed_ms': res.elapsed_ms,
                'diagnostic': diag,
                **details,
            })

        std_uv = median_uv = None
        quality = 0.0
        rep_idx = 0
        if success:
            points = np.asarray([results[i].point_uv for i in success])
            median_uv = tuple(float(v) for v in np.median(points, axis=0))
            std_uv = tuple(float(v) for v in np.std(points, axis=0))
            quality = float(np.median([results[i].quality for i in success]))
            rep_idx = success[int(np.argmin(np.linalg.norm(points - median_uv, axis=1)))]

        image, result = images[rep_idx], results[rep_idx]
        if backend == 'rings':
            from nest_clear.tooloffset.ref_tip_top_rings import render_ref_tip_top_rings_overlay

            overlay = render_ref_tip_top_rings_overlay(
                image, result, title=f'视角 {shot_idx} · 第 {attempt} 次', show_legacy=False, roi=roi,
            )
        else:
            from nest_clear.tooloffset.ref_tip_top import render_ref_tip_top_overlay

            principal = (float(ctx.calibration.K[0, 2]), float(ctx.calibration.K[1, 2]))
            overlay = render_ref_tip_top_overlay(
                image, result, shot_index=shot_idx, principal=principal,
                margin_frac=cfg_tri['center_margin_frac'],
            )
        overlay_path = save_image('ovl', overlay)
        write_live(ctx.events.directory, 'tooloffset_latest', overlay)
        write_live(ctx.events.directory, f'tooloffset_tri_{shot_idx}', overlay)

        reason = ''
        if len(success) < 5:
            failures = [f"第 {f['frame']} 帧：{f['diagnostic']}" for f in frame_records if not f['ok']]
            reason = f'标定尖识别仅成功 {len(success)}/{len(images)} 帧，至少需要 5 帧'
            if failures:
                reason += '；' + '；'.join(failures)
        h, w = image.shape[:2]
        return {
            'ok': len(success) >= 5,
            'reason': reason,
            'backend': backend,
            'uv': median_uv,
            'std_uv': std_uv,
            'quality': quality,
            'image_mean': round(float(np.mean(frame_means)), 2) if frame_means else None,
            'search_roi': list(roi),
            'predicted_uv': list(predicted_uv) if predicted_uv is not None else None,
            'frame_count': len(images),
            'success_count': len(success),
            'frames': frame_records,
            'raw_paths': raw_paths,
            'raw_path': raw_paths[rep_idx],
            'overlay_path': overlay_path,
            'overlay_frame': rep_idx + 1,
            'size': (w, h),
        }

    def _execute_align_step(self, payload):
        """在后台线程保存对刀原始图像、同时检测五帧工具尖与标定尖，并计算本轮对准/防撞结果。"""
        from nest_clear.tooloffset.alignment import solve_view_delta, view_gap_mm
        from nest_clear.tooloffset.ref_tip_side import (
            measure_dual_tips,
            render_tooloffset_side_overlay,
            station_ref_config,
        )

        ctx, session = payload['context'], payload['session']
        images = payload['images']
        step_idx = int(payload['step_index'])
        align_session = payload['align_session']
        actual = tuple(float(v) for v in payload['actual'])
        align_cfg = ctx.config.tool_offset['align']
        ref_cfg = station_ref_config(ctx.config)

        raw_paths = {}
        rep_images = {}
        subdir = payload.get('subdir', 'tooloffset')
        cone_depth_mode = bool(payload.get('cone_depth_mode'))
        try:
            for view in ('front', 'side'):
                view_frames = list(images.frames.get(view, ()))
                if not view_frames:
                    view_frames = [images[view]]
                rep_images[view] = view_frames[0]
                raw_paths[view] = []
                for f_idx, frame in enumerate(view_frames, 1):
                    raw_rel = None
                    if ctx.events.run_directory is not None:
                        raw_file = (
                            ctx.events.run_directory
                            / subdir
                            / session['directory']
                            / f'align_s{step_idx:02d}_{view}_f{f_idx}_raw.png'
                        )
                        raw_file.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(raw_file), frame):
                            raise OSError(f'保存对刀原图失败：{raw_file}')
                        raw_rel = str(raw_file.relative_to(ctx.events.directory))
                    raw_paths[view].append(raw_rel)

            if cone_depth_mode:
                from nest_clear.baseline.runout import measure_station_tip_frames
                from nest_clear.tooloffset.ref_tip_side import measure_ref_tip_frames
                tool_reps, tool_meas = measure_station_tip_frames(
                    images.frames, ctx.config.tool_calibration.detection,
                    std_max=float(align_cfg.get('frame_std_max_px', 0.3)),
                    capture_times=images.capture_times, use_all_detected=True,
                )
                ref_reps, ref_meas = measure_ref_tip_frames(
                    images.frames, ref_cfg,
                    std_max=float(align_cfg.get('frame_std_max_px', 0.3)),
                    use_all_detected=True,
                )
                tool_pts = {cam: tuple(tool_meas['views'][cam]['median_uv']) for cam in ('front', 'side') if tool_meas['views'][cam]['median_uv']}
                ref_pts = {cam: tuple(ref_meas['views'][cam]['median_uv']) for cam in ('front', 'side') if ref_meas['views'][cam]['median_uv']}
                warnings = [r for r in (tool_meas.get('reason'), ref_meas.get('reason')) if r]
                missing = []
                for cam, label in (('front', '正面'), ('side', '侧面')):
                    if cam not in tool_pts:
                        missing.append(f'{label}相机未识别到工具尖')
                    if cam not in ref_pts:
                        missing.append(f'{label}相机未识别到标定尖')
                dual = {
                    'ok': len(missing) == 0,
                    'reason': '；'.join(missing),
                    'warnings': warnings,
                    'tool_points': tool_pts,
                    'ref_points': ref_pts,
                    'tool_reps': tool_reps,
                    'ref_reps': ref_reps,
                    'tool_measurement': tool_meas,
                    'ref_measurement': ref_meas,
                }
            else:
                dual = measure_dual_tips(
                    images.frames,
                    ctx.config.tool_calibration.detection,
                    ref_cfg,
                    std_max=float(align_cfg.get('frame_std_max_px', 0.3)),
                    capture_times=images.capture_times,
                )
        finally:
            images.frames.clear()

        decision = None
        if dual['ok']:
            decision = align_session.step(actual, dual['tool_points'], dual['ref_points'])

        ovl_paths = {}
        per_view_delta = {}
        per_view_gap = {}
        jacs = align_session.jacobians
        display = getattr(self, '_align_display', None)
        if display is None or step_idx == 1:
            display_cfg = getattr(ctx.config.tool_calibration, 'tip_display', TipDisplayConfig())
            display = self._align_display = {
                (kind, view): TipDisplay(display_cfg) for kind in ('tool', 'ref') for view in ('front', 'side')
            }
        for view in ('front', 'side'):
            t_uv = dual['tool_points'].get(view)
            r_uv = dual['ref_points'].get(view)
            z_dir = None
            delta_v = None
            gap_v = None
            if view in jacs and t_uv is not None and r_uv is not None:
                J = jacs[view]
                z_dir = (float(J[0, 2]), float(J[1, 2]))
                xy_col = 0 if view == 'front' else 1
                try:
                    dv, _, gv = solve_view_delta(t_uv, r_uv, J[:, xy_col], J[:, 2])
                    delta_v, gap_v = dv, gv
                except ValueError:
                    pass
            elif t_uv is not None and r_uv is not None:
                gap_v = view_gap_mm(view, t_uv, r_uv, None, scales_um_per_px=align_session.scales_um_per_px)
            per_view_delta[view] = delta_v
            per_view_gap[view] = gap_v
            status_text = '对准'
            if not dual['ok']:
                status_text = '识别失败'
            elif decision and decision['status'] == 'collision':
                status_text = '会碰到标定尖'
            elif decision and decision['status'] == 'converged':
                status_text = '已对准'
            elif not jacs:
                status_text = f'测姿 {min(4, max(1, align_session.probe_index))}/4'
            ovl = render_tooloffset_side_overlay(
                rep_images[view],
                view,
                tool_uv=t_uv,
                ref_uv=r_uv,
                ref_result=dual['ref_reps'].get(view),
                z_dir_uv=z_dir,
                delta_mm=delta_v,
                gap_mm=gap_v,
                status_text=status_text,
            )
            ovl_rel = None
            if ctx.events.run_directory is not None:
                ovl_file = (
                    ctx.events.run_directory
                    / subdir
                    / session['directory']
                    / f'align_s{step_idx:02d}_{view}_ovl.png'
                )
                ovl_file.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(ovl_file), ovl):
                    raise OSError(f'保存对刀叠加图失败：{ovl_file}')
                ovl_rel = str(ovl_file.relative_to(ctx.events.directory))
            ovl_paths[view] = ovl_rel
            holds = {}
            for kind, uv in (('tool', t_uv), ('ref', r_uv)):
                measurement = dual.get(f'{kind}_measurement', {})
                records = measurement.get('views', {}).get(view, {}).get('frames', [])
                uvs = [row.get('uv') for row in records]
                times = getattr(images, 'capture_times', {}).get(view)
                reading = {'tip_uv': uv, 'delta_mm': delta_v, 'gap_mm': gap_v}
                hold = display[kind, view].observe(reading, frames=display_frames(uvs, times) or None)
                if hold:
                    holds[kind] = hold
            held = None
            prior = None
            if holds:
                prior = min(holds.values(), key=lambda hold: hold['until'])
                held = render_tooloffset_side_overlay(
                    rep_images[view], view, tool_uv=t_uv, ref_uv=r_uv, ref_result=dual['ref_reps'].get(view),
                    z_dir_uv=z_dir, delta_mm=prior['values']['delta_mm'], gap_mm=prior['values']['gap_mm'],
                    status_text=HOLD_TEXT, holds=list(holds.values()),
                )
            write_tip_images(ctx.events.directory, f'tooloffset_{view}_latest', ovl, held_image=held,
                             hold=prior)

        return {
            'ok': bool(dual['ok']),
            'reason': dual['reason'],
            'warnings': dual.get('warnings', []),
            'tool_points': {k: list(v) for k, v in dual['tool_points'].items()},
            'ref_points': {k: list(v) for k, v in dual['ref_points'].items()},
            'raw_paths': raw_paths,
            'overlay_paths': ovl_paths,
            'decision': decision,
            'per_view_delta': per_view_delta,
            'per_view_gap': per_view_gap,
            'tool_measurement': dual['tool_measurement'],
            'ref_measurement': dual['ref_measurement'],
        }

    @staticmethod
    def _track_cone_tip(detector, image, predicted_uv, search_px, *, rings):
        u, v = predicted_uv
        h, w = image.shape[:2]
        # 给检测器留出完整锥体的像素，位移仍严格限制在搜索半径内。
        padding = detector.config.crop_half_px if rings else detector.config.bg_kernel_px
        half = search_px + padding
        x0, y0 = max(0, math.floor(u - half)), max(0, math.floor(v - half))
        x1, y1 = min(w, math.ceil(u + half) + 1), min(h, math.ceil(v + half) + 1)
        if rings:
            result = detector.detect(image, roi=(x0, y0, x1, y1))
            offset = (0, 0)
        else:
            result = detector.detect(image[y0:y1, x0:x1])
            offset = (x0, y0)
        if result.focused and result.point_uv is not None:
            point = (float(result.point_uv[0] + offset[0]), float(result.point_uv[1] + offset[1]))
            if 0 <= point[0] < w and 0 <= point[1] < h and math.dist(point, predicted_uv) <= search_px:
                return point
        return None

    def _execute_cone_focus_shot(self, payload):
        """标定尖清晰度 Z 扫描单点处理：保存全帧原图，计算锥尖 ROI Tenengrad + ERF 并输出叠加图。"""
        from nest_clear.tooloffset.cone_depth import ConeDepthConfig, measure_cone_focus_frames

        ctx = payload['context']
        session = payload['session']
        pass_name = str(payload.get('pass_name') or 'search')
        step_idx = int(payload['step_index'])
        center_uv = tuple(float(v) for v in payload['center_uv'])
        z_actual = float(payload['z_actual'])
        cd_cfg = ConeDepthConfig.from_mapping(ctx.config.tool_offset.get('cone_depth'))
        top_cfg = ctx.config.tool_offset['ref_tip_top']
        detector = self._make_ref_tip_top_detector(top_cfg)

        directory = ctx.events.run_directory
        if directory is not None:
            directory = directory / 'conedepth' / session['directory']
            directory.mkdir(parents=True, exist_ok=True)
        prefix = f'focus_{pass_name}_s{step_idx:03d}'

        def save_image(suffix, image):
            if directory is None:
                return None
            path = directory / f'{prefix}_{suffix}.png'
            if not cv2.imwrite(str(path), image):
                raise OSError(f'保存标定尖清晰度图像失败：{path}')
            return str(path.relative_to(ctx.events.directory))

        images = [item[0] if isinstance(item, tuple) else item for item in payload['frames']]
        raw_paths = [save_image(f'f{i}_raw', img) for i, img in enumerate(images, 1)]
        centers_uv = []
        track_ok = True
        for image in images:
            tracked_uv = self._track_cone_tip(
                detector, image, center_uv, cd_cfg.track_search_px, rings=top_cfg['backend'] == 'rings',
            )
            if tracked_uv is None:
                track_ok = False
            else:
                center_uv = tracked_uv
            centers_uv.append(center_uv)
        metrics = measure_cone_focus_frames(
            images, centers_uv, radius_px=cd_cfg.roi_radius_px, saturation_level=cd_cfg.saturation_level,
        )
        rep_idx = len(images) // 2
        rep = images[rep_idx]
        ovl = cv2.cvtColor(rep, cv2.COLOR_GRAY2BGR) if rep.ndim == 2 else rep.copy()
        box = metrics.get('roi_box')
        if box:
            cv2.rectangle(ovl, (box[0], box[1]), (box[2] - 1, box[3] - 1), (0, 220, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(
            ovl, tuple(round(v) for v in centers_uv[rep_idx]),
            (60, 220, 60), cv2.MARKER_CROSS, 24, 2,
        )
        erf_txt = f"{metrics['erf_width_px']:.2f}px" if metrics.get('erf_width_px') is not None else '—'
        ten_txt = f"{metrics['tenengrad']:.4f}" if metrics.get('tenengrad') is not None else '—'
        cv2.putText(
            ovl, f"{pass_name} Z={z_actual:.3f}mm  ERF={erf_txt}  Ten={ten_txt}",
            (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA,
        )
        overlay_path = save_image('ovl', ovl)
        write_live(ctx.events.directory, 'tooloffset_latest', ovl)
        write_live(ctx.events.directory, 'tooloffset_tri_1', ovl)
        h, w = rep.shape[:2]
        return {
            'metrics': metrics,
            'roi_center_uv': center_uv,
            'track_ok': track_ok,
            'raw_paths': raw_paths,
            'overlay_path': overlay_path,
            'size': (w, h),
        }

    def _execute_cone_approach_step(self, payload):
        """标定尖下针模式 Z 逼近单步：保存 5 帧双路图像、测双尖（含 T123 漂移补偿信息）并推进逼近决策。"""
        from nest_clear.baseline.runout import measure_station_tip_frames
        from nest_clear.tooloffset.alignment import solve_view_delta
        from nest_clear.tooloffset.ref_tip_side import (
            measure_ref_tip_frames,
            render_tooloffset_side_overlay,
            station_ref_config,
        )
        from nest_clear.tooltip.core import apply_camera_drift
        from nest_clear.tooltip.store import load_baseline

        ctx, session = payload['context'], payload['session']
        images = payload['images']
        step_idx = int(payload['step_index'])
        approach = payload['approach_session']
        actual = tuple(float(v) for v in payload['actual'])
        align_cfg = ctx.config.tool_offset['align']
        ref_cfg = station_ref_config(ctx.config)

        raw_paths = {}
        rep_images = {}
        try:
            for view in ('front', 'side'):
                view_frames = list(images.frames.get(view, ()))
                if not view_frames:
                    view_frames = [images[view]]
                rep_images[view] = view_frames[0]
                raw_paths[view] = []
                for f_idx, frame in enumerate(view_frames, 1):
                    raw_rel = None
                    if ctx.events.run_directory is not None:
                        raw_file = (
                            ctx.events.run_directory
                            / 'conedepth'
                            / session['directory']
                            / f'approach_s{step_idx:02d}_{view}_f{f_idx}_raw.png'
                        )
                        raw_file.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(raw_file), frame):
                            raise OSError(f'保存逼近原图失败：{raw_file}')
                        raw_rel = str(raw_file.relative_to(ctx.events.directory))
                    raw_paths[view].append(raw_rel)

            tool_reps, tool_meas = measure_station_tip_frames(
                images.frames, ctx.config.tool_calibration.detection,
                std_max=float(align_cfg.get('frame_std_max_px', 0.3)),
                capture_times=images.capture_times, use_all_detected=True,
            )
            ref_reps, ref_meas = measure_ref_tip_frames(
                images.frames, ref_cfg,
                std_max=float(align_cfg.get('frame_std_max_px', 0.3)),
                use_all_detected=True,
            )
        finally:
            images.frames.clear()

        tool_pts = {cam: tuple(tool_meas['views'][cam]['median_uv']) for cam in ('front', 'side') if tool_meas['views'][cam]['median_uv']}
        ref_pts = {cam: tuple(ref_meas['views'][cam]['median_uv']) for cam in ('front', 'side') if ref_meas['views'][cam]['median_uv']}
        warnings = [r for r in (tool_meas.get('reason'), ref_meas.get('reason')) if r]
        missing = []
        for cam, label in (('front', '正面'), ('side', '侧面')):
            if cam not in tool_pts:
                missing.append(f'{label}相机未识别到工具尖')
            if cam not in ref_pts:
                missing.append(f'{label}相机未识别到标定尖')
        ok = len(missing) == 0

        # T123 相机漂移补偿信息（若有基准）
        camera_drift = None
        if ok:
            try:
                base_dir = Path(ctx.config.tool_calibration.directory)
                baseline = load_baseline(base_dir, f"tool{session['tool']}")
                scales_mm = {k: v / 1000.0 for k, v in (approach.scales_um_per_px or {}).items()} if approach.scales_um_per_px else None
                _, camera_drift = apply_camera_drift(baseline, ref_pts, scales_mm)
            except Exception:
                camera_drift = None

        decision = None
        if ok:
            decision = approach.step(actual, tool_pts, ref_pts, camera_drift=camera_drift)

        ovl_paths = {}
        per_view_gap = {}
        jacs = approach.jacobians
        for view in ('front', 'side'):
            t_uv = tool_pts.get(view)
            r_uv = ref_pts.get(view)
            z_dir = None
            gap_v = None
            if view in jacs and t_uv is not None and r_uv is not None:
                J = jacs[view]
                z_dir = (float(J[0, 2]), float(J[1, 2]))
                xy_col = 0 if view == 'front' else 1
                try:
                    _, _, gap_v = solve_view_delta(t_uv, r_uv, J[:, xy_col], J[:, 2])
                except ValueError:
                    pass
            per_view_gap[view] = gap_v
            status_text = '逼近完成' if (decision and decision['status'] == 'done') else ('识别失败' if not ok else 'Z 逼近')
            ovl = render_tooloffset_side_overlay(
                rep_images[view], view,
                tool_uv=t_uv, ref_uv=r_uv, ref_result=ref_reps.get(view),
                z_dir_uv=z_dir, delta_mm=None, gap_mm=gap_v, status_text=status_text,
            )
            ovl_rel = None
            if ctx.events.run_directory is not None:
                ovl_file = (
                    ctx.events.run_directory
                    / 'conedepth'
                    / session['directory']
                    / f'approach_s{step_idx:02d}_{view}_ovl.png'
                )
                ovl_file.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(ovl_file), ovl):
                    raise OSError(f'保存逼近叠加图失败：{ovl_file}')
                ovl_rel = str(ovl_file.relative_to(ctx.events.directory))
            ovl_paths[view] = ovl_rel
            write_tip_images(ctx.events.directory, f'tooloffset_{view}_latest', ovl)

        return {
            'ok': ok,
            'reason': '；'.join(missing),
            'warnings': warnings,
            'tool_points': {k: list(v) for k, v in tool_pts.items()},
            'ref_points': {k: list(v) for k, v in ref_pts.items()},
            'raw_paths': raw_paths,
            'overlay_paths': ovl_paths,
            'decision': decision,
            'per_view_gap': per_view_gap,
            'camera_drift': camera_drift,
            'tool_measurement': tool_meas,
            'ref_measurement': ref_meas,
        }

    def execute(self, payload):
        if payload.get('operation') == 'triangulate_shot':
            return self._execute_triangulate_shot(payload)
        if payload.get('operation') == 'align_step':
            return self._execute_align_step(payload)
        if payload.get('operation') == 'cone_focus_shot':
            return self._execute_cone_focus_shot(payload)
        if payload.get('operation') == 'cone_approach_step':
            return self._execute_cone_approach_step(payload)
        captured, ctx, session = payload['captured'], payload['context'], payload['session']
        image, meta = captured if isinstance(captured, tuple) else (captured, {})
        session['shots'] += 1
        raw = None
        if ctx.events.run_directory is not None:
            path = ctx.events.run_directory / session.get('kind', 'tooloffset') / session['directory'] / f"s{session['shots']:03d}_raw.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), image): raise OSError(f'保存工具偏移原图失败：{path}')
            raw = str(path.relative_to(ctx.events.directory))
        if session.get('kind') == 'pickacc' and session.get('sheet') in ('v3', 'v4'):
            targets = detect(image, sheet=session['sheet'])
        else:
            targets = detect(image)
        principal = (float(ctx.calibration.K[0,2]), float(ctx.calibration.K[1,2]))
        prefix = session.get('kind', 'tooloffset')
        annotated = render_annotations(image, targets, session['engine'].current, principal)
        if prefix == 'pickacc' and payload.get('pose') is not None:
            from nest_clear.vision.geometry import pixel_to_module
            cal = session['engine'].cal
            pose = np.asarray(payload['pose'])
            center = np.asarray(pixel_to_module(*principal, pose, cal))
            half = session['engine'].fine_half
            corners = np.asarray([center + [x, y, 0] for x, y in ((-half,-half),(half,-half),(half,half),(-half,half))])
            camera = (corners - (pose + cal.translation)) @ cal.rotation
            uv, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), cal.K, cal.distortion)
            cv2.polylines(annotated, [np.rint(uv.reshape(-1,2)).astype(np.int32)], True, (255,150,0), 4, cv2.LINE_AA)
        write_live(ctx.events.directory, prefix + '_latest', annotated)
        current = next((t for t in targets if t.index == session['engine'].current), None)
        if current is not None:
            write_live(ctx.events.directory, prefix + '_crop', render_crop(image, current, principal))
        details = [{'target': t.label, 'ring_uv': t.ring_uv, 'cross_uv': t.cross_uv,
                    'cross_error_mm': t.cross_error_mm, 'marker': t.marker} for t in targets]
        ctx.events.emit(prefix + '_detection', task_id=payload['task_id'], raw_path=raw, targets=details)
        return {'targets': targets, 'size': (image.shape[1], image.shape[0]), 'raw_path': raw}
