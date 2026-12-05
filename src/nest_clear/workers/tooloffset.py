"""工具偏移图像处理放在 worker 线程，不阻塞行为树时钟。"""
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, wait as wait_futures
import inspect
import logging
import math
import multiprocessing
from multiprocessing import shared_memory
import os
from pathlib import Path
import threading
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from autoweaver.worker import AsyncRequestWorker

from nest_clear.tooloffset.detection import detect, refine_cross_center
from nest_clear.baseline.tip_display import HOLD_TEXT, TipDisplay, TipDisplayConfig, display_frames
from nest_clear.display.calibration import calibration_publisher, publish_view
from nest_clear.record.live import write_live, write_tip_images

logger = logging.getLogger(__name__)


def _init_rings_process_worker() -> None:
    """多进程同心纹检测 worker 初始化：限制 OpenCV/OpenBLAS 单线程避免多核自旋锁争用。"""
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    try:
        from nest_clear.tooloffset.ref_tip_top_rings import set_openblas_single_thread

        set_openblas_single_thread()
    except Exception:
        pass


def _detect_rings_shm(shm_name: str, shape: tuple[int, ...], dtype_str: str, roi, rings_cfg):
    """在独立进程中通过共享内存零拷贝读取单帧图像并执行同心纹标定锥尖检测。"""
    from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsDetector

    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        arr = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf)
        res = RefTipTopRingsDetector(rings_cfg).detect(arr, roi=roi)
        frame_mean = float(np.mean(arr))
        return res, frame_mean
    finally:
        shm.close()

RING_COLOR = (60, 220, 60)       # BGR: 绿色圆环中心与拟合线
CROSS_COLOR = (220, 30, 220)     # 紫色十字中心（旧）
REFINED_CROSS_COLOR = (0, 0, 255)  # 红色精化十字中心（实际下针目标点）
PRINCIPAL_COLOR = (255, 150, 0)  # 蓝色主点


class _BoundedAsyncImageIO:
    """有界异步图像写盘与叠加图后台执行器；写盘失败只记日志与计数，不影响测量。"""

    def __init__(self, max_workers: int = 4, max_pending: int = 32) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix='tooloffset-io')
        self._slots = threading.BoundedSemaphore(max(1, max_pending))
        self._lock = threading.Lock()
        self._pending: set[Future] = set()
        self._submitted = 0
        self._written = 0
        self._dropped = 0
        self._failed = 0
        self._closed = False

    def submit_fn(self, fn, *args, label: str = '', **kwargs) -> Future | None:
        with self._lock:
            if self._closed:
                self._dropped += 1
                logger.warning('工具偏移异步写盘已关闭，丢弃任务：%s', label)
                return None
        if not self._slots.acquire(blocking=False):
            with self._lock:
                self._dropped += 1
            logger.warning('工具偏移异步写盘队列已满，丢弃任务：%s', label)
            return None

        def _run():
            try:
                result = fn(*args, **kwargs)
            except Exception:
                with self._lock:
                    self._failed += 1
                logger.exception('工具偏移后台图像任务失败：%s', label)
            else:
                with self._lock:
                    self._written += 1
                return result

        try:
            future = self._executor.submit(_run)
        except Exception:
            self._slots.release()
            with self._lock:
                self._dropped += 1
            logger.exception('提交工具偏移后台图像任务失败：%s', label)
            return None

        with self._lock:
            self._submitted += 1
            self._pending.add(future)

        def _done(f: Future):
            with self._lock:
                self._pending.discard(f)
            self._slots.release()

        future.add_done_callback(_done)
        return future

    def submit_imwrite(self, path: Path, image: np.ndarray, *, params=None) -> bool:
        def _write():
            path.parent.mkdir(parents=True, exist_ok=True)
            ok = cv2.imwrite(str(path), image, params) if params is not None else cv2.imwrite(str(path), image)
            if not ok:
                raise OSError(f'保存图像失败：{path}')

        return self.submit_fn(_write, label=str(path)) is not None

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                'submitted': self._submitted,
                'written': self._written,
                'dropped': self._dropped,
                'failed': self._failed,
                'pending': len(self._pending),
            }

    def flush(self, timeout: float | None = 30.0) -> dict[str, int]:
        with self._lock:
            pending = list(self._pending)
        if pending:
            wait_futures(pending, timeout=timeout)
        return self.stats()

    def close(self, timeout: float | None = 30.0) -> dict[str, int]:
        st = self.flush(timeout=timeout)
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=False)
        return st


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


def render_annotations(image, targets, current, principal, *, target_center='ring'):
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for target in targets:
        selected = target.index == current
        color, thickness = ((0, 220, 255), 4) if selected else ((150, 150, 150), 1)
        p = tuple(np.rint(target.ring_uv).astype(int))
        cv2.polylines(overlay, [np.rint(ellipse_points(target)).astype(np.int32)], True, color, thickness, cv2.LINE_AA)
        cv2.drawMarker(overlay, tuple(np.rint(target.cross_uv).astype(int)), color, cv2.MARKER_CROSS, 35 if selected else 15, thickness)
        if target_center == 'cross':
            used_uv = getattr(target, 'cross_refined_uv', None) or target.cross_uv
            up = tuple(np.rint(used_uv).astype(int))
            cv2.drawMarker(overlay, up, REFINED_CROSS_COLOR, cv2.MARKER_CROSS, 55 if selected else 22, 4 if selected else 2, cv2.LINE_AA)
            cv2.circle(overlay, up, 16 if selected else 6, REFINED_CROSS_COLOR, 3 if selected else 1, cv2.LINE_AA)
        if selected:
            marker = np.asarray(target.marker, dtype=float)
            scale = (np.linalg.norm(marker[1]-marker[0]) + np.linalg.norm(marker[3]-marker[0])) / 8
            center = np.asarray(getattr(target, 'cross_refined_uv', None) or target.cross_uv if target_center == 'cross' else target.ring_uv)
            low = np.minimum(center - 5.5*scale, marker.min(axis=0)) - 8
            high = np.maximum(center + 5.5*scale, marker.max(axis=0)) + 8
            x0, y0 = np.rint(low).astype(int); x1, y1 = np.rint(high).astype(int)
            cv2.rectangle(overlay, (x0,y0), (x1,y1), (0,255,255), 12, cv2.LINE_AA)
            cv2.putText(overlay, target.label, (max(0,x0), max(70,y0-18)), cv2.FONT_HERSHEY_SIMPLEX, 6.0, (0,255,255), 9, cv2.LINE_AA)
        else:
            cv2.putText(overlay, target.label, (p[0]+12,p[1]-12), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1, cv2.LINE_AA)
    cv2.drawMarker(overlay, tuple(np.rint(principal).astype(int)), PRINCIPAL_COLOR, cv2.MARKER_CROSS, 70, 4)
    return overlay


def render_crop(image, target, principal, *, target_center='ring'):
    used_uv = getattr(target, 'cross_refined_uv', None) if target_center == 'cross' else None
    center = np.asarray(used_uv if used_uv is not None else target.ring_uv)
    marker = np.asarray(target.marker)
    scale = np.mean([np.linalg.norm(marker[1]-marker[0]), np.linalg.norm(marker[3]-marker[0])]) / 4
    # 至少覆盖十字臂周围 6.5 mm，且完整包含相邻 ArUco。
    low = np.minimum(center - 6.5*scale, marker.min(axis=0) - scale)
    high = np.maximum(center + 6.5*scale, marker.max(axis=0) + scale)
    margin = 2
    x0, y0 = np.maximum(np.floor(low).astype(int)-margin, 0)
    x1, y1 = np.minimum(np.ceil(high).astype(int)+margin, [image.shape[1],image.shape[0]])
    if x1 <= x0 or y1 <= y0: raise ValueError('目标放大图范围无效')
    factor = 480. / (x1-x0)
    region = image[y0:y1, x0:x1]
    crop = cv2.resize(region, (480, max(1,round((y1-y0)*factor))), interpolation=cv2.INTER_CUBIC)
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    def pixel(p): return tuple(np.rint((np.asarray(p)-[x0,y0])*factor).astype(int))
    points = np.rint((ellipse_points(target)-[x0,y0])*factor).astype(np.int32)
    cv2.polylines(crop, [points], True, RING_COLOR, 1, cv2.LINE_AA)
    cv2.circle(crop, pixel(target.ring_uv), 3, RING_COLOR, -1, cv2.LINE_AA)
    cv2.drawMarker(crop, pixel(target.cross_uv), CROSS_COLOR, cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)
    if target_center == 'cross':
        actual_uv = used_uv if used_uv is not None else target.cross_uv
        ap = pixel(actual_uv)
        cv2.drawMarker(crop, ap, REFINED_CROSS_COLOR, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        cv2.circle(crop, ap, 6, REFINED_CROSS_COLOR, 2, cv2.LINE_AA)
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
    q = getattr(target, 'cross_quality', None)
    if target_center == 'cross' and q and q.get('ok'):
        rc = q.get('ring_cross_mm')
        rms = q.get('rms_mm')
        gap = q.get('gap_mm')
        rc_s = f'{rc:.3f}' if rc is not None else '-'
        rms_s = f'{rms:.3f}' if rms is not None else '-'
        gap_s = f'{gap:.3f}' if gap is not None else '-'
        label = f'{target.label} 十字目标 环差{rc_s} RMS{rms_s} 错位{gap_s}mm'
    else:
        label = f'{target.label} 圆环-十字差 {target.cross_error_mm:.3f}mm'
    draw.rectangle((0,0,480,23), fill='white')
    draw.text((4,2), label, font=font, fill=(0,0,0))
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _render_pickacc_fallback(annotated, raw, targets, current, principal, *, target_center='ring'):
    if current is None and targets:
        nearest = min(targets, key=lambda target: math.dist(
            (getattr(target, 'cross_refined_uv', None) or target.cross_uv) if target_center == 'cross' else target.ring_uv,
            principal,
        ))
        crop = render_crop(raw, nearest, principal, target_center=target_center)
        label = f'总览 {nearest.label} 放大'
    else:
        # 当前靶未识别时放大主点附近的已标注画面，保留实际结果。
        h, w = annotated.shape[:2]
        x = min(w - 1, max(0, round(principal[0])))
        y = min(h - 1, max(0, round(principal[1])))
        roi = annotated[max(0, y - 120):y + 120, max(0, x - 120):x + 120]
        crop = cv2.resize(roi, (480, round(480 * roi.shape[0] / roi.shape[1])), interpolation=cv2.INTER_LINEAR)
        label = '未识别靶标 主点放大' if current is None else f'未识别靶标 T{current:02d} 主点放大'
    return crop, label


class ToolOffsetWorker(AsyncRequestWorker):
    name = 'tooloffset'

    def _get_io(self) -> _BoundedAsyncImageIO:
        io = getattr(self, '_io', None)
        if io is None:
            io = self._io = _BoundedAsyncImageIO(max_workers=4, max_pending=32)
        return io

    def submit_display(self, fn, *args, label=''):
        return self._get_io().submit_fn(fn, *args, label=label)

    def _get_detect_pool(self) -> ThreadPoolExecutor:
        pool = getattr(self, '_detect_pool', None)
        if pool is None:
            workers = min(8, max(1, os.cpu_count() or 4))
            pool = self._detect_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='tooloffset-det')
        return pool

    def _get_process_pool(self) -> ProcessPoolExecutor:
        pool = getattr(self, '_process_pool', None)
        if pool is None:
            workers = min(8, max(2, os.cpu_count() or 4))
            ctx = multiprocessing.get_context('spawn')
            pool = self._process_pool = ProcessPoolExecutor(
                max_workers=workers, mp_context=ctx, initializer=_init_rings_process_worker,
            )
        return pool

    def _detect_rings_multiprocess(self, detector, images, roi):
        pool = self._get_process_pool()
        shms: list[shared_memory.SharedMemory] = []
        try:
            futs = []
            for image in images:
                arr = np.ascontiguousarray(image)
                shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
                shms.append(shm)
                buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
                np.copyto(buf, arr)
                futs.append(pool.submit(_detect_rings_shm, shm.name, arr.shape, arr.dtype.str, roi, detector.config))
            return [f.result() for f in futs]
        finally:
            for shm in shms:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass

    def flush_io(self, timeout: float | None = 30.0) -> dict[str, int]:
        io = getattr(self, '_io', None)
        if io is None:
            return {'submitted': 0, 'written': 0, 'dropped': 0, 'failed': 0, 'pending': 0}
        return io.flush(timeout=timeout)

    def close(self, timeout: float | None = 30.0) -> dict[str, int]:
        stats = {'submitted': 0, 'written': 0, 'dropped': 0, 'failed': 0, 'pending': 0}
        io = getattr(self, '_io', None)
        if io is not None:
            stats = io.close(timeout=timeout)
            self._io = None
        pool = getattr(self, '_detect_pool', None)
        if pool is not None:
            pool.shutdown(wait=False)
            self._detect_pool = None
        ppool = getattr(self, '_process_pool', None)
        if ppool is not None:
            ppool.shutdown(wait=False, cancel_futures=True)
            self._process_pool = None
        return stats

    def on_stop(self) -> None:
        self.close()
        super_stop = getattr(super(), 'on_stop', None)
        if callable(super_stop):
            super_stop()

    def _save_image_async(self, path: Path, image: np.ndarray, events_root: Path) -> str:
        self._get_io().submit_imwrite(path, image)
        return str(path.relative_to(events_root))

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
            return self._save_image_async(path, image, ctx.events.directory)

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

        sig_params = inspect.signature(detector.detect).parameters
        accepts_roi = 'roi' in sig_params

        def _detect_one(image):
            res = detector.detect(image, roi=roi) if accepts_roi else detector.detect(image)
            return res, float(np.mean(image))

        det_pairs = None
        is_real_rings = False
        if len(images) > 1 and backend == 'rings':
            from nest_clear.tooloffset.ref_tip_top_rings import RefTipTopRingsDetector

            detect_fn = getattr(type(detector), 'detect', None)
            is_real_rings = (
                type(detector) is RefTipTopRingsDetector
                and getattr(detect_fn, '__module__', '') == 'nest_clear.tooloffset.ref_tip_top_rings'
                and getattr(detect_fn, '__qualname__', '') == 'RefTipTopRingsDetector.detect'
            )
            if is_real_rings:
                try:
                    det_pairs = self._detect_rings_multiprocess(detector, images, roi)
                except Exception:
                    logger.warning('多进程同心纹检测回退至线程池', exc_info=True)
                    det_pairs = None
        if det_pairs is None:
            if len(images) > 1 and (is_real_rings or backend != 'rings'):
                pool = self._get_detect_pool()
                futs = [pool.submit(_detect_one, image) for image in images]
                det_pairs = [f.result() for f in futs]
            else:
                det_pairs = [_detect_one(image) for image in images]
        results = [p[0] for p in det_pairs]
        frame_means = [p[1] for p in det_pairs]
        max_jump_px = float(cfg_tri.get('frame_outlier_px', 10.0))
        anchor_uv = None
        frame_records = []
        success = []
        for idx, (res, frame_mean) in enumerate(zip(results, frame_means)):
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
        overlay_file = (directory / f'{prefix}_ovl.png') if directory is not None else None
        overlay_path = str(overlay_file.relative_to(ctx.events.directory)) if overlay_file is not None else None
        events_dir = ctx.events.directory
        principal = None if backend == 'rings' else (float(ctx.calibration.K[0, 2]), float(ctx.calibration.K[1, 2]))
        margin_frac = cfg_tri['center_margin_frac']
        publisher = calibration_publisher(ctx)
        recognized = len(success) >= 5
        if publisher is not None:
            session = payload['session']
            status = '识别通过' if recognized else '识别失败'
            if subdir == 'conedepth':
                batch = f"conedepth-{session['directory']}-detect"
                title = f'标定尖下针 首轮找锥 {status}'
            else:
                batch = f"tooloffset-{session['directory']}-tri"
                total = session['triangulation_state']['view_total']
                tool = session.get('tool')
                label = f'工具{tool}' if tool else '工具偏移'
                retry = ' 重拍' if attempt > 1 else ''
                title = f'{label} 三角法 视角{shot_idx}/{total}{retry} {status}'

        def _render_and_save_tri_overlay():
            if backend == 'rings':
                from nest_clear.tooloffset.ref_tip_top_rings import render_ref_tip_top_rings_overlay

                overlay = render_ref_tip_top_rings_overlay(
                    image, result, title=f'视角 {shot_idx} · 第 {attempt} 次', show_legacy=False, roi=roi,
                )
            else:
                from nest_clear.tooloffset.ref_tip_top import render_ref_tip_top_overlay

                overlay = render_ref_tip_top_overlay(
                    image, result, shot_index=shot_idx, principal=principal,
                    margin_frac=margin_frac,
                )
            if publisher is not None:
                publisher.publish('cam1', overlay, title=title, batch_id=batch)
            if overlay_file is not None:
                overlay_file.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(overlay_file), overlay):
                    raise OSError(f'保存三角定位叠加图失败：{overlay_file}')
            write_live(events_dir, 'tooloffset_latest', overlay)
            write_live(events_dir, f'tooloffset_tri_{shot_idx}', overlay)

        self._get_io().submit_fn(_render_and_save_tri_overlay, label=str(overlay_file or f'{prefix}_ovl'))

        reason = ''
        if not recognized:
            failures = [f"第 {f['frame']} 帧：{f['diagnostic']}" for f in frame_records if not f['ok']]
            reason = f'标定尖识别仅成功 {len(success)}/{len(images)} 帧，至少需要 5 帧'
            if failures:
                reason += '；' + '；'.join(failures)
        h, w = image.shape[:2]
        return {
            'ok': recognized,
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

    def _execute_prefocus_step(self, payload):
        """执行 90 工具偏移标定的预对焦 / Z 居中单步采图测量；完成时立即衔接 align_step。"""
        from dataclasses import replace as dc_replace
        from nest_clear.baseline import ref_cone_guard
        from nest_clear.baseline.auto_capture import FocusCapture
        from nest_clear.baseline.auto_search import AutoBaselineFailed, VIEWS
        from nest_clear.tooloffset.ref_tip_side import render_tooloffset_side_overlay, station_ref_config

        ctx, session = payload['context'], payload['session']
        images = payload['images']
        step_idx = int(payload['step_index'])
        prefocus_session = payload['prefocus_session']
        actual = tuple(float(v) for v in payload['actual'])
        subdir = payload.get('subdir', 'tooloffset')
        cone_config = station_ref_config(ctx.config)

        capture = getattr(prefocus_session, '_focus_capture', None)
        if capture is None:
            capture = FocusCapture(ctx.config.tool_calibration.detection, prefocus_session.cfg)
            prefocus_session._focus_capture = capture

        rep_images = {}
        for view in VIEWS:
            view_frames = list(images.frames.get(view, ()))
            if not view_frames:
                view_frames = [images[view]]
            rep_images[view] = view_frames[len(view_frames) // 2]

        sample = capture.measure(images, actual)
        if prefocus_session.cfg.ref_cone_guard == 'required':
            prefocus_session.update_guard_jacobians(sample)
            clearance = ref_cone_guard.measure_ref_cone(
                images.frames,
                sample.views,
                prefocus_session.mm_per_px,
                prefocus_session.guard_jacobians,
                cone_config=cone_config,
            )
            sample = dc_replace(sample, clearance=clearance)

        error_reason = None
        target = None
        try:
            target = prefocus_session.step(sample)
        except AutoBaselineFailed as exc:
            error_reason = str(exc)

        sample = prefocus_session.current or sample
        ratios = prefocus_session.ratios(sample)
        accepted = prefocus_session.step_accepted(sample)
        phase = prefocus_session.phase_name()
        stage_label = prefocus_session.stage_label()
        views_summary = {
            name: {
                'uv': sample.views[name]['uv'],
                'focus': sample.views[name]['focus'],
                'edge': sample.views[name]['edge'],
                'ratio': ratios[name],
                'edge_ok': bool(prefocus_session.edge_ok(sample, name)),
            }
            for name in VIEWS
        }
        ev = (
            sample.clearance.evaluation
            if sample.clearance is not None and sample.clearance.evaluation is not None
            else prefocus_session.guard_evaluation
        )
        gap_mm = float(ev.conservative_gap_mm) if ev is not None else None
        lift_info = prefocus_session.last_lift_info
        guard_error_kind = prefocus_session.guard_error_kind

        step_entry = {
            'step': step_idx,
            'phase': phase,
            'stage': stage_label,
            'substage': prefocus_session.stage,
            'round': int(prefocus_session.round),
            'actual_xyz': list(actual),
            'target_xyz': list(target) if target is not None else None,
            'accepted': accepted,
            'views': views_summary,
            'gap_mm': gap_mm,
            'predicted_gap_mm': prefocus_session.guard_predicted_mm,
            'lifted': lift_info is not None,
            'lift_reason': lift_info['reason'] if lift_info else None,
        }
        prefocus_session.step_history.append(step_entry)

        # 预对焦完成 -> 同一组 5 帧直接进入姿态探测第一步，零多余 PLC 往返
        if error_reason is None and target is None:
            align_res = self._execute_align_step(payload)
            return {
                'ok': True,
                'done': True,
                'phase': phase,
                'stage_label': stage_label,
                'substage': prefocus_session.stage,
                'accepted': accepted,
                'views': views_summary,
                'gap_mm': gap_mm,
                'predicted_gap_mm': prefocus_session.guard_predicted_mm,
                'lift_info': lift_info,
                'step_entry': step_entry,
                'align_result': align_res,
            }

        raw_paths = {}
        ovl_paths = {}
        try:
            for view in VIEWS:
                view_frames = list(images.frames.get(view, ()))
                raw_paths[view] = []
                for f_idx, frame in enumerate(view_frames, 1):
                    raw_rel = None
                    if ctx.events.run_directory is not None:
                        raw_file = (
                            ctx.events.run_directory
                            / subdir
                            / session['directory']
                            / f'prefocus_s{step_idx:02d}_{view}_f{f_idx}_raw.png'
                        )
                        raw_rel = self._save_image_async(raw_file, frame, ctx.events.directory)
                    raw_paths[view].append(raw_rel)
        finally:
            images.frames.clear()

        publisher = calibration_publisher(ctx)
        batch = f"{subdir}-{session['directory']}-prefocus-{step_idx}"
        if error_reason is not None:
            status_text = f'{stage_label}失败'
        elif lift_info is not None:
            status_text = f'{stage_label} · 抬 Z'
        else:
            status_text = stage_label
        title = f"工具{session['tool']} 工具偏移 {status_text} 第{step_idx}步"

        for view in VIEWS:
            t_uv = tuple(sample.views[view]['uv']) if sample.views[view]['uv'] is not None else None
            cone = getattr(sample.clearance, view).cone if sample.clearance is not None else None
            r_uv = tuple(cone.point_uv) if (cone is not None and cone.ok and cone.point_uv is not None) else None
            gap_v = getattr(sample.clearance, view).mm if sample.clearance is not None else None
            ovl = render_tooloffset_side_overlay(
                rep_images[view],
                view,
                tool_uv=t_uv,
                ref_uv=r_uv,
                z_dir_uv=None,
                delta_mm=None,
                gap_mm=gap_v,
                status_text=status_text,
            )
            if publisher is not None:
                session.setdefault('push_result_views', {})[view] = ovl
                publish_view(publisher, view, ovl, title, batch)
            ovl_rel = None
            if ctx.events.run_directory is not None:
                ovl_file = (
                    ctx.events.run_directory
                    / subdir
                    / session['directory']
                    / f'prefocus_s{step_idx:02d}_{view}_ovl.png'
                )
                ovl_rel = self._save_image_async(ovl_file, ovl, ctx.events.directory)
            ovl_paths[view] = ovl_rel
            write_tip_images(ctx.events.directory, f'tooloffset_{view}_latest', ovl)

        return {
            'ok': error_reason is None,
            'done': False,
            'reason': error_reason or '',
            'guard_error_kind': guard_error_kind,
            'phase': phase,
            'stage_label': stage_label,
            'substage': prefocus_session.stage,
            'target': list(target) if target is not None else None,
            'accepted': accepted,
            'views': views_summary,
            'gap_mm': gap_mm,
            'predicted_gap_mm': prefocus_session.guard_predicted_mm,
            'lift_info': lift_info,
            'step_entry': step_entry,
            'raw_paths': raw_paths,
            'overlay_paths': ovl_paths,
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
                        raw_rel = self._save_image_async(raw_file, frame, ctx.events.directory)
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
        publisher = calibration_publisher(ctx)
        if publisher is not None:
            batch = f"{subdir}-{session['directory']}-align-{step_idx}"
            stage = (decision or {}).get('phase')
            status = (decision or {}).get('status')
            if status == 'converged':
                round_label = f'对准 第{max(1, align_session.align_iteration)}轮 收敛'
            elif not dual['ok'] or status in ('failed', 'collision'):
                round_label = f'对准 第{step_idx}拍 失败'
            elif decision and decision.get('kind') == 'lift':
                round_label = '抬 Z 再识别'
            elif stage == 'probing':
                round_label = f"测姿 第{decision['probe_step']}轮"
            else:
                round_label = f"对准 第{(decision or {}).get('align_iteration', step_idx)}轮"
            process = '标定尖下针' if cone_depth_mode else '工具偏移'
            title = f"工具{session['tool']} {process} {round_label}"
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
            elif decision and decision.get('kind') == 'lift':
                status_text = '抬 Z 再识别'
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
            if publisher is not None:
                session.setdefault('push_result_views', {})[view] = ovl
                publish_view(publisher, view, ovl, title, batch)
            ovl_rel = None
            if ctx.events.run_directory is not None:
                ovl_file = (
                    ctx.events.run_directory
                    / subdir
                    / session['directory']
                    / f'align_s{step_idx:02d}_{view}_ovl.png'
                )
                ovl_rel = self._save_image_async(ovl_file, ovl, ctx.events.directory)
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
            return self._save_image_async(path, image, ctx.events.directory)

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
        h, w = rep.shape[:2]
        overlay_file = (directory / f'{prefix}_ovl.png') if directory is not None else None
        overlay_path = str(overlay_file.relative_to(ctx.events.directory)) if overlay_file is not None else None
        events_dir = ctx.events.directory
        box = list(metrics['roi_box']) if metrics.get('roi_box') else None
        rep_center = tuple(round(v) for v in centers_uv[rep_idx])
        erf_txt = f"{metrics['erf_width_px']:.2f}px" if metrics.get('erf_width_px') is not None else '—'
        ten_txt = f"{metrics['tenengrad']:.4f}" if metrics.get('tenengrad') is not None else '—'
        label_txt = f"{pass_name} Z={z_actual:.3f}mm  ERF={erf_txt}  Ten={ten_txt}"
        keep_frame = calibration_publisher(ctx) is not None

        def _render_and_save_focus_overlay():
            ovl = cv2.cvtColor(rep, cv2.COLOR_GRAY2BGR) if rep.ndim == 2 else rep.copy()
            if box:
                cv2.rectangle(ovl, (box[0], box[1]), (box[2] - 1, box[3] - 1), (0, 220, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(ovl, rep_center, (60, 220, 60), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(ovl, label_txt, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
            if overlay_file is not None:
                overlay_file.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(overlay_file), ovl):
                    raise OSError(f'保存标定尖清晰度叠加图失败：{overlay_file}')
            write_live(events_dir, 'tooloffset_latest', ovl)
            write_live(events_dir, 'tooloffset_tri_1', ovl)
            if keep_frame:
                # 正常运行复用本拍归档图，只有无归档模式才缓存压缩图。
                if overlay_file is not None:
                    return overlay_file
                scale = min(1, 1280 / max(h, w))
                preview = ovl
                if scale < 1:
                    preview = cv2.resize(ovl, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if ok:
                    return encoded
            return None

        rendered = self._get_io().submit_fn(_render_and_save_focus_overlay, label=str(overlay_file or f'{prefix}_ovl'))
        if keep_frame and rendered is not None:
            session.setdefault('focus_push_frames', []).append((z_actual, metrics['tenengrad'], rendered))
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
                        raw_rel = self._save_image_async(raw_file, frame, ctx.events.directory)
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

        round_no = len(approach.steps) + 1
        decision = None
        if ok:
            decision = approach.step(actual, tool_pts, ref_pts, camera_drift=camera_drift)

        ovl_paths = {}
        per_view_gap = {}
        jacs = approach.jacobians
        publisher = calibration_publisher(ctx)
        if publisher is not None:
            batch = f"conedepth-{session['directory']}-approach-{step_idx}"
            status = (decision or {}).get('status')
            result = '完成' if status == 'done' else '失败' if not ok or status in ('collision', 'z_out_of_range') else ''
            title = f"工具{session['tool']} 标定尖下针 逼近第{round_no}步"
            if result:
                title += f' {result}'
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
            if publisher is not None:
                session.setdefault('push_result_views', {})[view] = ovl
                publish_view(publisher, view, ovl, title, batch)
            ovl_rel = None
            if ctx.events.run_directory is not None:
                ovl_file = (
                    ctx.events.run_directory
                    / 'conedepth'
                    / session['directory']
                    / f'approach_s{step_idx:02d}_{view}_ovl.png'
                )
                ovl_rel = self._save_image_async(ovl_file, ovl, ctx.events.directory)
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
        ctx = payload.get('context')
        if ctx is not None and getattr(ctx, 'events', None) is not None:
            try:
                ctx.events.flush_tooloffset_io = self.flush_io
                ctx.events.submit_tooloffset_image = self.submit_display
            except Exception:
                pass
        if payload.get('operation') == 'triangulate_shot':
            return self._execute_triangulate_shot(payload)
        if payload.get('operation') == 'prefocus_step':
            return self._execute_prefocus_step(payload)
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
            raw = self._save_image_async(path, image, ctx.events.directory)
        if session.get('kind') == 'pickacc' and session.get('sheet'):
            targets = detect(image, sheet=session['sheet'])
        else:
            targets = detect(image)
        principal = (float(ctx.calibration.K[0,2]), float(ctx.calibration.K[1,2]))
        prefix = session.get('kind', 'tooloffset')
        engine = session['engine']
        target_center = getattr(engine, 'cfg', {}).get('target_center', 'ring') if prefix == 'pickacc' else 'ring'
        if prefix == 'pickacc':
            for t in targets:
                refined_uv, quality = refine_cross_center(image, t)
                t.cross_refined_uv = refined_uv
                t.cross_quality = quality
        annotated = render_annotations(image, targets, engine.current, principal, target_center=target_center)
        if prefix == 'pickacc' and payload.get('pose') is not None:
            from nest_clear.vision.geometry import pixel_to_module
            cal = engine.cal
            pose = np.asarray(payload['pose'])
            center = np.asarray(pixel_to_module(*principal, pose, cal))
            half = engine.fine_half
            corners = np.asarray([center + [x, y, 0] for x, y in ((-half,-half),(half,-half),(half,half),(-half,half))])
            camera = (corners - (pose + cal.translation)) @ cal.rotation
            uv, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), cal.K, cal.distortion)
            cv2.polylines(annotated, [np.rint(uv.reshape(-1,2)).astype(np.int32)], True, (255,150,0), 4, cv2.LINE_AA)
        write_live(ctx.events.directory, prefix + '_latest', annotated)
        current = next((t for t in targets if t.index == engine.current), None)
        crop = None
        if current is not None:
            crop = render_crop(image, current, principal, target_center=target_center)
            write_live(ctx.events.directory, prefix + '_crop', crop)
        publisher = calibration_publisher(ctx) if prefix == 'pickacc' else None
        if publisher is not None:
            batch = f"pickacc-{session['directory']}-{session['shots']}"
            title = f"工具{session['tool']} 挑取精度 第{session['shots']}拍"
            selected = engine.current
            recognized = current is not None or (selected is None and bool(targets))
            result = '识别完成' if recognized else '识别失败'
            if crop is None:
                crop, label = _render_pickacc_fallback(annotated, image, targets, selected, principal, target_center=target_center)
            else:
                label = f'{current.label} 放大'
            session['push_pick_crop'] = crop
            publisher.publish('cam1', annotated, title=f'{title} 全图 {result}', batch_id=batch)
            publisher.publish('cam2', crop, title=f'{title} {label}', batch_id=batch)
        details = []
        for t in targets:
            item = {
                'target': t.label,
                'ring_uv': t.ring_uv,
                'cross_uv': t.cross_uv,
                'cross_error_mm': t.cross_error_mm,
                'marker': t.marker,
            }
            if hasattr(t, 'cross_refined_uv') or hasattr(t, 'cross_quality'):
                item['cross_refined_uv'] = getattr(t, 'cross_refined_uv', None)
                item['quality'] = getattr(t, 'cross_quality', None)
            details.append(item)
        ctx.events.emit(prefix + '_detection', task_id=payload['task_id'], raw_path=raw, targets=details)
        return {'targets': targets, 'size': (image.shape[1], image.shape[0]), 'raw_path': raw}
