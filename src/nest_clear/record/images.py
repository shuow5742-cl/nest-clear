"""后台归档原图与检测叠加图，并清理过期图片。"""

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, timedelta
import logging
import hashlib
import os
from queue import Empty, Full, Queue
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import cv2
import numpy as np

from nest_clear.paths import daily_file
from .events import EventRecorder

logger = logging.getLogger("nest_clear.record.images")


def tray_number(tray: str | None) -> str:
    """文件名只保留盘序号；非盘内对刀用 0000。"""
    suffix = (tray or "").rsplit("_", 1)[-1]
    return f"{int(suffix):04d}" if suffix.isdigit() else "0000"


def record_image_error(events: EventRecorder, image_name: str, exc: Exception,
                       task_id: int | None = None, **context: Any) -> None:
    """记录画面异常；事件记录失败也不能阻断业务应答。"""
    reason = f"{image_name}失败：{type(exc).__name__}: {exc}"
    logger.error("%s，Task_ID=%s", reason, task_id)
    try:
        events.emit("error", operation="image", image=image_name, task_id=task_id, reason=reason, **context)
    except Exception:
        logger.exception("图像错误事件记录失败：%s", image_name)


class ImageArchive:
    """限制待写图片总数，防止磁盘慢时占满内存。"""

    def __init__(
        self,
        events: EventRecorder,
        enabled: bool,
        image_format: str,
        quality: int,
        retention_days: int,
        queue_size: int = 32,
        *,
        wait_when_full: bool = False,
        queue_wait_timeout_s: float = 1.0,
    ) -> None:
        """清理过期图片，队列容量包括正在写入的图片。"""
        self.events = events
        self.enabled = enabled
        self.image_format = image_format
        self.quality = quality
        self.wait_when_full = wait_when_full
        self.queue_wait_timeout_s = queue_wait_timeout_s
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.render_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-render")
        self.slots = threading.BoundedSemaphore(queue_size)
        self.preview_queue: Queue[np.ndarray | None] = Queue(maxsize=1)
        self.preview_thread: threading.Thread | None = None
        self.preview_lock = threading.Lock()
        self.capture_paths: dict[str, str] = {}
        self.capture_context: dict[str, dict[str, Any]] = {}
        removed = []
        cutoff = date.today() - timedelta(days=retention_days)
        for directory in events.directory.glob("????-??-??"):
            try:
                day = date.fromisoformat(directory.name)
                images = directory / "images"
                if day < cutoff and images.is_dir() and not images.is_symlink():
                    shutil.rmtree(images)
                    removed.append(directory.name)
                if day < cutoff:
                    for images in directory.glob("*/images"):
                        if images.is_dir() and not images.is_symlink() and not images.parent.is_symlink():
                            shutil.rmtree(images)
                            removed.append(str(images.relative_to(events.directory)))
            except (ValueError, OSError) as exc:
                logger.warning("清理图像失败：%s", exc)
        events.emit("images_cleanup", removed=removed, retention_days=retention_days)

    def raw(self, image: Any, scan: int, task_id: int, stage: str | None = None) -> str | None:
        """拍照成功后立即提交原图并返回相对路径。"""
        stem = f"{self.events.tray_id}_{scan:03d}_{stage}_{self.events.clock().strftime('%H%M%S_%f')}" if stage else None
        return self._submit(image, None, scan, task_id, None, stem)

    def capture_raw(self, image: Any, *, sequence: int, capture_id: str, kind: str,
                    tray: str, view: int, shot: str, task_id: int) -> str | None:
        """为一次采图提交固定名称的 PNG 原图。"""
        stem = f"{sequence:06d}_{kind}_t{tray_number(tray)}_v{view:02d}_{shot}"
        # 实拍原图使用 PNG 行滤波和 RLE，避免默认字典搜索占用识别资源。
        # 非默认压缩配置、灰度图和高位深图沿用原编码参数。
        png_rle = (
            self.events.run_directory is not None and self.image_format == "png" and self.quality == 3
            and isinstance(image, np.ndarray) and image.dtype == np.uint8
            and image.ndim == 3 and image.shape[2] == 3
        )
        return self._submit(image, None, view, task_id, None, stem, capture_id, png_rle=png_rle)

    def overlay(
        self,
        image: Any,
        targets: list[Any],
        scan: int,
        task_id: int,
        raw_path: str | None,
    ) -> str | None:
        """检测成功后另行提交叠加图，与原图使用同一文件名前缀。"""
        return self._submit(image, targets, scan, task_id, raw_path)

    def rendered(self, image: np.ndarray, scan: int, task_id: int, raw_path: str | None,
                 preview: bool = False, capture_id: str | None = None) -> None:
        """异步归档画面及最新 JPEG，预览交给独立线程且只保留最新帧。"""
        # 归档 BGR 叠加图和最新画面使用同一份快照。灰度归档会转成 BGR，
        # 仍须单独编码最新画面，保持原来的灰度 JPEG。
        snapshot = image.copy()
        jpeg: Future[bytes | None] | None = None
        if self.events.run_directory is not None and raw_path is None:
            if self.enabled:
                self.events.emit("image_dropped", task_id=task_id, capture_id=capture_id,
                                 kind="overlay", reason="raw_image_unavailable",
                                 **self.capture_context.get(capture_id, {}))
        else:
            archive_is_jpeg = (
                Path(raw_path).name.endswith("_raw.png")
                if self.events.run_directory is not None else self.image_format == "jpg"
            )
            if (
                archive_is_jpeg and (self.image_format != "jpg" or self.quality == 95)
                and snapshot.dtype == np.uint8 and snapshot.ndim == 3 and snapshot.shape[2] == 3
                and getattr(self._write, "__func__", None) is ImageArchive._write
                and getattr(self._write_live, "__func__", None) is ImageArchive._write_live
            ):
                jpeg = Future()
            path = self._submit(snapshot, [], scan, task_id, raw_path, capture_id=capture_id,
                                copy_image=False, live_jpeg=jpeg)
            if path is None:
                jpeg = None
        if jpeg is None:
            self.executor.submit(self._write_live, snapshot)
        else:
            self.executor.submit(self._write_live_from_archive, snapshot, jpeg)
        if preview:
            self._offer_preview(image)

    def rendered_deferred(self, render_fn: Any, scan: int, task_id: int | None, raw_path: str | None,
                          preview: bool = False, capture_id: str | None = None, *,
                          image_name: str = "叠加图", fallback_fn: Any = None,
                          fallback_name: str = "兜底画面", on_rendered: Any = None,
                          on_failed: Any = None) -> None:
        """在后台渲染和推送叠加图，兜底画面仅供归档。"""
        context = dict(self.capture_context.get(capture_id, {
            "request_func": self.events.request_func, "xid": self.events.xid, "tray_id": self.events.tray_id,
        }), capture_id=capture_id)

        def run() -> None:
            overlay = None
            primary_ok = False
            try:
                overlay = render_fn()
                primary_ok = overlay is not None
            except Exception as exc:
                record_image_error(self.events, image_name, exc, task_id, **context)
                if fallback_fn is not None:
                    try:
                        overlay = fallback_fn()
                    except Exception as fallback_exc:
                        record_image_error(self.events, fallback_name, fallback_exc, task_id, **context)
            if primary_ok and on_rendered is not None:
                try:
                    on_rendered(overlay)
                except Exception as exc:
                    record_image_error(self.events, image_name, exc, task_id, **context)
            if overlay is not None:
                try:
                    self.rendered(overlay, scan, task_id, raw_path, preview=preview, capture_id=capture_id)
                except Exception as exc:
                    record_image_error(self.events, image_name, exc, task_id, **context)
            if not primary_ok and on_failed is not None:
                try:
                    on_failed()
                except Exception as exc:
                    record_image_error(self.events, image_name, exc, task_id, **context)

        self.render_executor.submit(run)

    def _write_live_from_archive(self, image: np.ndarray, jpeg: Future[bytes | None]) -> None:
        data = jpeg.result()
        if data is None:
            self._write_live(image)
        else:
            self._save_live(data)

    def _write_live(self, image: np.ndarray) -> None:
        """在归档线程原子替换最新画面，失败时只记录警告。"""
        try:
            ok, data = cv2.imencode(".jpg", image)
            if not ok:
                raise OSError("JPEG 编码失败")
        except Exception as exc:
            record_image_error(self.events, "最新画面", exc)
            return
        self._save_live(data.tobytes())

    def _save_live(self, data: bytes) -> None:
        try:
            from nest_clear.paths import live_image_file
            path = live_image_file(self.events.directory)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(data)
            os.replace(temp, path)
            legacy = ((self.events.run_directory / "live") if self.events.run_directory else daily_file(self.events.directory, "live", self.events.clock().date())) / "latest.jpg"
            legacy.parent.mkdir(parents=True, exist_ok=True)
            tmp = legacy.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, legacy)
        except Exception as exc:
            record_image_error(self.events, "最新画面", exc)

    def _offer_preview(self, image: np.ndarray) -> None:
        """无等待地替换待预览帧，窗口卡顿时丢弃旧帧而不阻塞检测。"""
        with self.preview_lock:
            if self.preview_thread is None:
                self.preview_thread = threading.Thread(target=self._preview_loop, name="vision-preview", daemon=True)
                self.preview_thread.start()
            try:
                self.preview_queue.put_nowait(image.copy())
            except Full:
                try:
                    self.preview_queue.get_nowait()
                except Empty:
                    pass
                try:
                    self.preview_queue.put_nowait(image.copy())
                except Full:
                    pass

    def _preview_loop(self) -> None:
        """只在独立守护线程调用 OpenCV 窗口，失败不影响检测及图片归档。"""
        try:
            if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
                raise RuntimeError("没有可用的图形显示环境")
            while True:
                image = self.preview_queue.get()
                if image is None:
                    break
                cv2.imshow("nest-clear", image)
                cv2.waitKey(1)
        except Exception as exc:
            logger.warning("预览窗口失败：%s", exc)
        finally:
            try:
                cv2.destroyWindow("nest-clear")
            except Exception:
                pass

    def calibration(self, image: Any, tool: int, task_id: int, iteration: int,
                    view: str, point: tuple[float, float] | None = None,
                    target: tuple[float, float] | None = None, raw_path: str | None = None,
                    focus: dict[str, Any] | None = None, um_per_px: float = 15.2,
                    radius_mm: float = .05, manual: bool = False, threshold: float = 127, hold=None,
                    ref_point: tuple[float, float] | None = None, *,
                    publisher=None, push_title: str = '', push_batch: str | None = None, push_images=None) -> str | None:
        """提交对刀原图或针尖与目标像素叠加图，沿用同一限流队列。"""
        stem = f"calib_{tool}_{task_id}_{iteration}_{view}_{self.events.clock().strftime('%H%M%S_%f')}"
        if point is None and target is None:
            from nest_clear.record.live import write_tip_images
            self.executor.submit(write_tip_images, self.events.directory, f"calib_{view}_latest", image.copy())
            return self._submit(image, None, iteration, task_id, raw_path, stem)
        from nest_clear.tooltip.overlay import render_tooltip
        rendered = render_tooltip(image, target, point, um_per_px=um_per_px, radius_mm=radius_mm,
                                  manual=manual, threshold=threshold, ref_point=ref_point)
        if publisher is not None:
            from nest_clear.display.calibration import publish_view
            if push_images is not None:
                push_images[view] = rendered
            publish_view(publisher, view, rendered, push_title, push_batch)
        path = self._submit(rendered, [], iteration, task_id, raw_path, stem)
        from nest_clear.record.live import write_tip_images
        held = None
        if hold:
            held = render_tooltip(image, target, point, um_per_px=um_per_px, radius_mm=radius_mm,
                                  manual=manual, threshold=threshold, hold=hold, ref_point=ref_point)
        self.executor.submit(write_tip_images, self.events.directory, f"calib_{view}_latest", rendered.copy(),
                             held_image=held, hold=hold)
        return path

    def _submit(
        self,
        image: Any,
        targets: list[Any] | None,
        scan: int,
        task_id: int,
        raw_path: str | None,
        stem: str | None = None,
        capture_id: str | None = None,
        *,
        copy_image: bool = True,
        live_jpeg: Future[bytes | None] | None = None,
        png_rle: bool = False,
    ) -> str | None:
        """申请图片槽位。生产归档在队列满时限时等待空位。"""
        if not self.enabled:
            return None
        now = self.events.clock()
        kind = "raw" if targets is None else "overlay"
        capture_id = capture_id or self.capture_paths.get(raw_path or "")
        if capture_id and capture_id not in self.capture_context:
            self.capture_context[capture_id] = {"request_func": self.events.request_func, "xid": self.events.xid,
                                                "tray_id": self.events.tray_id}
        context = self.capture_context.get(capture_id, {"tray_id": self.events.tray_id})
        if self.events.run_directory is not None and (stem or raw_path):
            if raw_path:
                relative = Path(raw_path).with_name(Path(raw_path).name.replace("_raw.png", "_ovl.jpg"))
            else:
                relative = self.events.run_directory.relative_to(self.events.directory) / "images" / f"{stem}_raw.png"
        elif raw_path:
            relative = Path(raw_path.replace(f"_raw.{self.image_format}", f"_{kind}.{self.image_format}"))
        else:
            stem = stem or f"{self.events.tray_id}_{scan:03d}_{now.strftime('%H%M%S_%f')}"
            path = (
                daily_file(self.events.directory, "images", now.date()) / f"{stem}_{kind}.{self.image_format}"
            )
            relative = path.relative_to(self.events.directory)
        timeout = self.queue_wait_timeout_s if self.wait_when_full else None
        wait_started = time.monotonic()
        if not self.slots.acquire(blocking=self.wait_when_full, timeout=timeout):
            reason = "queue_full"
            wait_details = {}
            if timeout is not None:
                reason = "queue_full_timeout"
                wait_details["queue_wait_ms"] = round((time.monotonic() - wait_started) * 1000, 3)
            logger.warning("图片队列已满，丢弃%s：扫描位 %s，Task_ID=%s（%s）", kind, scan, task_id, reason)
            self.events.emit(
                "image_dropped",
                kind=kind,
                path=str(relative),
                scan_index=scan,
                task_id=task_id,
                capture_id=capture_id, reason=reason,
                **wait_details,
                **context,
            )
            return None
        submitted = threading.Event()
        try:
            try:
                self.executor.submit(
                    self._write_with_context,
                    self.events.directory / relative,
                    image.copy() if copy_image else image,
                    None if targets is None else list(targets),
                    capture_id, task_id, context, submitted, live_jpeg, png_rle,
                )
            except Exception as exc:
                self.slots.release()
                record_image_error(self.events, str(relative), exc, task_id)
                self.events.emit("image_dropped", kind=kind, path=str(relative), scan_index=scan,
                                 task_id=task_id, capture_id=capture_id, reason=str(exc), **context)
                return None
            if capture_id:
                self.capture_paths[str(relative)] = capture_id
            self.events.emit("image_submitted", kind=kind, path=str(relative), scan_index=scan, task_id=task_id, capture_id=capture_id, **context)
        finally:
            submitted.set()
        return str(relative)

    def _write_with_context(self, path: Path, image: Any, targets: list[Any] | None,
                            capture_id: str | None, task_id: int | None,
                            context: dict[str, Any], submitted: threading.Event,
                            live_jpeg: Future[bytes | None] | None = None, png_rle: bool = False) -> None:
        submitted.wait()
        data = None
        try:
            if png_rle and getattr(self._write, "__func__", None) is ImageArchive._write:
                self._write(path, image, targets, png_rle=True)
            else:
                self._write(path, image, targets)
            data = path.read_bytes()
            self.events.emit("image_written", capture_id=capture_id, task_id=task_id,
                             path=str(path.relative_to(self.events.directory)), bytes=len(data),
                             sha1=hashlib.sha1(data).hexdigest()[:12], **context)
        except Exception as exc:
            record_image_error(self.events, str(path), exc, task_id, **context)
            self.events.emit("image_dropped", capture_id=capture_id, task_id=task_id,
                             path=str(path.relative_to(self.events.directory)), reason=str(exc), **context)
        finally:
            if live_jpeg is not None:
                live_jpeg.set_result(data)
            self.slots.release()

    def _write(self, path: Path, image: Any, targets: list[Any] | None, *, png_rle: bool = False) -> None:
        """压缩写原图或带序号、分数的叠加图，失败只告警。"""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if targets is not None:
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                for index, target in enumerate(targets, 1):
                    if isinstance(target, tuple):
                        point_uv, target_uv = target
                        point = tuple(round(x) for x in point_uv)
                        destination = tuple(round(x) for x in target_uv)
                        cv2.circle(image, point, 5, (0, 0, 255), 2)
                        cv2.circle(image, destination, 5, (0, 255, 0), 2)
                        cv2.line(image, point, destination, (255, 0, 0), 2)
                        text = f"du={target_uv[0] - point_uv[0]:.1f} dv={target_uv[1] - point_uv[1]:.1f} px"
                        cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        continue
                    pixel = target.pixel
                    point = (round(pixel.u), round(pixel.v))
                    cv2.circle(image, point, 5, (0, 0, 255), 2)
                    cv2.putText(
                        image,
                        f"{index} {pixel.score:.2f}",
                        point,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                    )
            if path.suffix.lower() == ".png":
                params = [cv2.IMWRITE_PNG_COMPRESSION, self.quality if self.image_format == "png" else 3]
                if png_rle:
                    params.extend([cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE])
            else:
                params = [cv2.IMWRITE_JPEG_QUALITY, self.quality if self.image_format == "jpg" else 95]
            if not cv2.imwrite(str(path), image, params):
                raise OSError("图像编码或写入失败")
        except Exception as exc:
            raise OSError(f"图像写入失败：{exc}") from exc

    def close(self) -> None:
        """等待已提交的图像渲染和写完。"""
        self.render_executor.shutdown(wait=True)
        self.executor.shutdown(wait=True)
        if self.preview_thread is not None and self.preview_thread.is_alive():
            try:
                self.preview_queue.put_nowait(None)
            except Full:
                try:
                    self.preview_queue.get_nowait()
                    self.preview_queue.put_nowait(None)
                except (Empty, Full):
                    pass
            # GUI 后端可能卡住；守护线程不能阻止主程序退出。
            self.preview_thread.join(timeout=0.1)

    def flush_render(self) -> None:
        """等待已排队的覆盖图完成渲染和提交，磁盘写入仍在后台进行。"""
        self.render_executor.submit(lambda: None).result()
