"""用独立线程将识别关键帧发送给电气上位机。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPConnection, HTTPException
import os
import json
import logging
import math
import socket
from threading import Condition, Event, Thread, current_thread
import time
from typing import TYPE_CHECKING
from uuid import uuid4

import cv2

if TYPE_CHECKING:
    import numpy as np

from nest_clear.config import ImagePushConfig, parse_image_push_url

logger = logging.getLogger(__name__)

_CAMERAS = ("main", "cam1", "cam2")
_MAX_PIXELS = 16_000_000
_MAX_BODY = 20 * 1024 * 1024
_LOG_INTERVAL_S = 30.0
_FAILURES_BEFORE_BACKOFF = 2
_FINAL_CAPACITY = 8
_FINAL_RETRIES = 2
_FINAL_RETRY_INITIAL_S = 0.25


@dataclass(frozen=True)
class PushStats:
    sent: int
    failed: int
    dropped: int


@dataclass(frozen=True, slots=True)
class _Frame:
    camera: str
    image: np.ndarray | Callable[[], np.ndarray]
    title: str
    batch_id: str | None
    position: str | None
    timestamp: float
    final: bool


class _PendingFrames:
    """分别保留最新普通帧与结论帧，消费端按剩余帧的入队顺序发送。"""

    def __init__(self, capacity: int) -> None:
        self.frames: deque[_Frame] = deque()
        self.capacity = capacity
        self.ready = Condition()
        self.closed = False
        self.draining_all = False
        self.aborted = Event()
        self.paused_until = 0.0
        self.dropped = 0
        self.invalid_camera = 0

    def put_nowait(self, frame: _Frame) -> None:
        evicted = None
        with self.ready:
            if self.closed or (not frame.final and time.monotonic() < self.paused_until):
                self.dropped += 1
                return
            capacity = _FINAL_CAPACITY if frame.final else self.capacity
            matching = [index for index, pending in enumerate(self.frames) if pending.final == frame.final]
            if len(matching) == capacity:
                index = matching[0]
                evicted = self.frames[index]
                del self.frames[index]
                self.dropped += 1
            self.frames.append(frame)
            self.ready.notify()
        # 在锁外释放大图引用。
        del evicted

    def discard(self, *, invalid_camera: bool = False) -> None:
        with self.ready:
            self.dropped += 1
            self.invalid_camera += invalid_camera

    def get(self) -> _Frame | None:
        with self.ready:
            self.ready.wait_for(lambda: self.frames or self.closed, timeout=0.25)
            return self.frames.popleft() if self.frames else None

    def discard_pending(self, *, drain: bool = False, pause_until: float | None = None) -> None:
        with self.ready:
            if pause_until is None:
                self.closed = True
                if not drain:
                    self.aborted.set()
            else:
                self.paused_until = pause_until
                if self.draining_all:
                    return
            pending = self.frames
            keep_finals = not self.aborted.is_set()
            self.frames = deque(frame for frame in pending if keep_finals and frame.final)
            self.dropped += len(pending) - len(self.frames)
            self.ready.notify()
        del pending

    def finish_all(self) -> None:
        with self.ready:
            self.closed = True
            self.draining_all = True
            self.ready.notify_all()

    def qsize(self) -> int:
        with self.ready:
            return len(self.frames)


class _UploadError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}，响应：{body}")
        self.status = status


LOOPBACK_ONLY_ENV = "NEST_CLEAR_IMAGE_PUSH_LOOPBACK_ONLY"
LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))


class ImagePublisher:
    """顺序上传关键帧，队列满时保留最新画面。"""

    def __init__(self, config: ImagePushConfig) -> None:
        self._config = config
        self._pending = _PendingFrames(config.queue_size)
        self._sent = self._failed = 0
        self._thread: Thread | None = None
        self._last_log: dict[object, float] = {}
        if config.enabled:
            try:
                self._endpoint = parse_image_push_url(config.url)
            except ValueError as exc:
                logger.warning("关键帧推送已停用：%s", exc)
                return
            if os.environ.get(LOOPBACK_ONLY_ENV) == "1" and self._endpoint.hostname not in LOOPBACK_HOSTS:
                # 自测时不得把测试图推到现场电气上位机（12-04 现场上位机出现自测图）。
                logger.warning("关键帧推送已停用：%s=1，只允许本机地址，拒绝 %s", LOOPBACK_ONLY_ENV, config.url)
                return
            self._source_address = (config.source_ip, 0) if config.source_ip else None
            if self._source_address is not None:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                        probe.bind(self._source_address)
                except OSError as exc:
                    logger.warning("本机不是设备工控机，关键帧推送停用（%s：%s）", config.source_ip, exc)
                    return
            self._thread = Thread(target=self._run, name="image-push", daemon=True)
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return self._thread is not None and not self._pending.closed

    @property
    def stats(self) -> PushStats:
        """查询累计帧数，重试仍计为同一帧。"""
        return PushStats(self._sent, self._failed, self._pending.dropped)

    @property
    def pending_count(self) -> int:
        return self._pending.qsize()

    def publish(self, camera: str, image_bgr: np.ndarray | Callable[[], np.ndarray], *, title: str,
                batch_id: str | None = None, position: str | None = None, final: bool = False) -> None:
        """尝试立即入队。传入已绘制完成的图，调用方此后不得修改该数组。

        双路上图由调用方给同一轮 cam1/cam2 传相同的 batch_id。
        图像或渲染函数按引用入队，渲染、缩放、JPEG 编码、网络和日志都在发送线程处理。
        """
        if not self.enabled:
            return
        try:
            if type(camera) is not str or camera not in _CAMERAS:
                self._pending.discard(invalid_camera=True)
                return
            self._pending.put_nowait(_Frame(camera, image_bgr, title, batch_id, position, time.time(), final))
        except Exception:
            self._pending.discard()

    def close(self, timeout: float | None = None, *, drain_all: bool = False) -> None:
        """在关闭预算内排空结论帧，可选排空全部。零预算立即撤销待发帧。"""
        if self._thread is None or self._pending.aborted.is_set():
            return
        wait = self._config.drain_timeout_s if timeout is None else timeout
        if drain_all and wait > 0:
            self._pending.finish_all()
        else:
            self._pending.discard_pending(drain=wait > 0)
        if wait > 0 and self._thread is not current_thread():
            self._thread.join(timeout=wait)
            if self._thread.is_alive():
                self._pending.discard_pending()

    def _log(self, key, level, message, *args) -> bool:
        now = time.monotonic()
        if now - self._last_log.get(key, -math.inf) < _LOG_INTERVAL_S:
            return False
        self._last_log[key] = now
        logger.log(level, message, *args)
        return True

    def _run(self) -> None:
        failures = 0
        reported_drops = reported_invalid = 0
        while not self._pending.aborted.is_set():
            frame = self._pending.get()
            dropped, invalid = self._pending.dropped, self._pending.invalid_camera
            if invalid > reported_invalid and self._log(
                "invalid_camera", logging.WARNING, "关键帧丢弃非法 camera，累计 %d 张", invalid
            ):
                reported_invalid = invalid
            if dropped - invalid > reported_drops and self._log(
                "dropped", logging.WARNING, "关键帧丢弃，累计 %d 张", dropped
            ):
                reported_drops = dropped - invalid
            if frame is None:
                if self._pending.closed and not self._pending.qsize():
                    break
                continue
            try:
                self._send(frame)
            except Exception as exc:
                failures += 1
                if failures >= _FAILURES_BEFORE_BACKOFF:
                    self._pending.discard_pending(pause_until=time.monotonic() + self._config.backoff_s)
                self._failed += 1
                key = exc.status if isinstance(exc, _UploadError) else type(exc)
                self._log(key, logging.WARNING, "关键帧发送失败（连续 %d 次）：%s", failures, exc)
            else:
                if failures:
                    self._log("recovered", logging.INFO, "关键帧推送已恢复")
                    failures = 0
                self._sent += 1
            finally:
                # 下一次等待前释放已处理图像。
                del frame

    def _send(self, frame: _Frame) -> None:
        image = frame.image() if callable(frame.image) else frame.image
        height, width = image.shape[:2]
        scale = min(1.0, self._config.max_width / width, math.sqrt(_MAX_PIXELS / (width * height)))
        if scale < 1:
            resized_width = max(1, int(width * scale))
            resized_height = min(max(1, int(height * scale)), _MAX_PIXELS // resized_width)
            image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self._config.jpeg_quality])
        if not ok:
            raise ValueError("关键帧 JPEG 编码失败")

        boundary = uuid4().hex
        title = str(frame.title).replace("\r", " ").replace("\n", " ")
        timestamp = datetime.fromtimestamp(frame.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        fields = {"camera": frame.camera, "batch_id": "" if frame.batch_id is None else frame.batch_id,
                  "photo_key": title, "timestamp": timestamp}
        if frame.position is not None:
            fields["position"] = frame.position
        prefix = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
                         for key, value in fields.items())
        filename = title.replace("\\", "\\\\").replace('"', '\\"') + ".jpg"
        prefix += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                   'Content-Type: image/jpeg\r\n\r\n')
        head, tail = prefix.encode("utf-8"), f"\r\n--{boundary}--\r\n".encode("ascii")
        body = (head, memoryview(jpeg), tail)
        size = len(head) + jpeg.nbytes + len(tail)
        if size > _MAX_BODY:
            raise ValueError("关键帧上传请求超过 20 MiB")
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(size)}

        retries = _FINAL_RETRIES if frame.final else 0
        for attempt in range(retries + 1):
            if self._pending.aborted.is_set():
                raise OSError("关键帧发送已停止")
            try:
                self._post(body, headers)
                return
            except (OSError, HTTPException, _UploadError) as exc:
                if (attempt >= retries
                        or isinstance(exc, _UploadError) and 400 <= exc.status < 500
                        and exc.status not in (408, 429)):
                    raise
                key = exc.status if isinstance(exc, _UploadError) else type(exc)
                self._log(key, logging.WARNING, "关键帧上传失败，将重试：%s", exc)
                delay = min(self._config.backoff_s, _FINAL_RETRY_INITIAL_S * 2**attempt)
                if self._pending.aborted.wait(delay):
                    raise

    def _post(self, body, headers) -> None:
        endpoint = self._endpoint
        path = endpoint.path or "/"
        if endpoint.query:
            path += "?" + endpoint.query
        conn = HTTPConnection(endpoint.hostname, endpoint.port, timeout=self._config.connect_timeout_s,
                              source_address=self._source_address)
        try:
            conn.connect()
            conn.sock.settimeout(self._config.upload_timeout_s)
            conn.request("POST", path, body=body, headers=headers)
            with closing(conn.getresponse()) as response:
                if not 200 <= response.status < 300:
                    try:
                        detail = response.read(800).decode("utf-8", errors="replace")[:200]
                    except (OSError, HTTPException) as exc:
                        detail = str(exc)[:200]
                    raise _UploadError(response.status, detail)
                try:
                    data = json.loads(response.read(65536))
                except ValueError:
                    data = None
                if not isinstance(data, dict) or data.get("success") is not True:
                    raise _UploadError(response.status, "响应未确认上传成功")
        finally:
            conn.close()


NOOP_PUBLISHER = ImagePublisher(ImagePushConfig())
