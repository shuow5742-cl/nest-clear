"""在后台线程统一采集正面和侧面的对刀相机图像。"""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable

from nest_clear.devices.v4l2_enum import resolve_tooltip_roles, usb_port

import cv2
import numpy as np
from autoweaver.worker import AsyncRequestWorker
from autoweaver.sensor.camera.base import CameraBase

from nest_clear.devices.calib_cameras import CalibCamera
from nest_clear.guard import GuardError
from nest_clear.record.live import write_live
from nest_clear.workers.camera import CameraWorker
from nest_clear.record.images import tray_number


def _mean_change_ratio(prev_mean: float, curr_mean: float) -> float:
    """计算连续两帧整幅均值的相对变化率。"""
    if prev_mean <= 0:
        return 0.0 if curr_mean <= 0 else float("inf")
    return abs(curr_mean - prev_mean) / prev_mean


class CaptureImages(dict):
    """图片与已经归档的路径，保持原有按视图访问接口。"""
    def __init__(self) -> None:
        super().__init__()
        self.raw_paths: dict[str, str | None] = {}
        self.frames: dict[str, list[np.ndarray]] = {}
        self.capture_times: dict[str, list[float]] = {}


class CalibCameraWorker(AsyncRequestWorker):
    """持有两台设备，供后续对刀流程通过异步请求采图。"""

    name = "calib_camera"
    # 单条结果可含两路多帧原图；各流程取完再发下一次请求，最多 1 条未读，留 3 条余量。
    max_retained_results = 4

    def __init__(
        self,
        cameras: dict[str, dict[str, Any]],
        position: Callable[[], object] | None = None,
        tip_offset: object | None = None,
        timeout_s: float = 3.0,
        events: Any = None,
    ) -> None:
        """构造两视图；模拟参数可注入以支持闭环仿真。"""
        super().__init__()
        self.cameras = {}
        self.timeout_s = timeout_s
        self.events = events
        self.blocked = set()
        self.capture_done = {}
        self.opened = False
        self._opened_cameras: set[str] = set()
        self._needs_warmup: set[str] = set()
        self._roles_lock = threading.RLock()
        self._last_roles = None
        self._preview_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._retained_previews = {}
        for name in ("front", "side"):
            config = dict(cameras[name])
            if events is not None and getattr(events, 'directory', None) is not None:
                config['_ownership_dir'] = str(events.directory)
            if config.get("backend") == "uvc":
                config['_role_resolver'] = self.resolve_roles
            if config.get("backend") == "mock":
                config.setdefault("target_uv", [320, 240])
                config.setdefault("p0", [0, 0, 0])
                config.setdefault("jacobian", [[10, 0, 0], [0, 0, 10]] if name == "front" else [[0, 10, 0], [0, 0, 10]])
                if tip_offset is not None:
                    config["tip_offset"] = tip_offset
            self.cameras[name] = CalibCamera(name, config, position or (lambda: [0, 0, 0]))

    def resolve_roles(self):
        with self._roles_lock:
            cfg = self.cameras['front'].config
            roles = resolve_tooltip_roles(cfg.get('usb_vendor_id', '05a3'), cfg.get('usb_product_id', '9230'))
            ports = {name: usb_port(path)[1] for name, path in roles.items()}
            previous = self._last_roles
            directory = getattr(self.events, 'directory', None)
            state_path = Path(directory) / 'state' / 'tooltip_roles.json' if directory else None
            if previous is None and state_path:
                try: previous = json.loads(state_path.read_text(encoding='utf-8'))
                except (OSError, ValueError): pass
            if previous and previous != ports:
                message = f'对刀相机插口角色已变化：{previous} → {ports}'
                logging.getLogger(__name__).warning(message)
                if self.events: self.events.emit('warning', reason=message)
            if self.events: self.events.emit('tooltip_roles', **ports)
            self._last_roles = ports
            if state_path:
                state_path.parent.mkdir(parents=True, exist_ok=True)
                temp_name = None
                try:
                    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=state_path.parent,
                                                     prefix='.tooltip_roles_', delete=False) as stream:
                        temp_name = stream.name
                        json.dump(ports, stream, ensure_ascii=False)
                    os.replace(temp_name, state_path)
                finally:
                    if temp_name and os.path.exists(temp_name): os.unlink(temp_name)
            return roles

    def _camera_error(self, exc: Exception) -> GuardError:
        detail = str(exc).replace("\n", "；")
        message = f"对刀相机未接入或打不开：{detail}；请接好正面/侧面相机后重试"
        if self.events:
            self.events.emit("warning", reason=message)
        return GuardError("CALIB-CAMERA-UNAVAILABLE", message, "对刀相机", "请检查相机连接。")

    def retain_preview(self, name):
        """Keep the stopped preview's stream available briefly in this process."""
        with self._preview_lock:
            retained_at = time.monotonic()
            timer = threading.Timer(2., self._expire_preview, args=(name, retained_at))
            timer.daemon = True
            self._retained_previews[name] = (retained_at, timer)
            timer.start()

    def _expire_preview(self, name, retained_at):
        with self._preview_lock:
            retained = self._retained_previews.get(name)
            if retained and retained[0] == retained_at:
                self._retained_previews.pop(name)
                self.cameras[name].close()

    def _take_preview(self, name, *, reuse=False):
        with self._preview_lock:
            retained = self._retained_previews.pop(name, None)
            if retained is None:
                return False
            retained_at, timer = retained
            timer.cancel()
            if reuse and time.monotonic() - retained_at < 2.:
                return True
            self.cameras[name].close()
            return False

    def release_preview(self, name):
        """Release any briefly retained stream before another preview opens."""
        self._take_preview(name)

    def _prepare_open(self):
        for name in list(self.blocked):
            if self.capture_done[name].is_set():
                self.cameras[name].close()
                self.blocked.remove(name)
        if self.blocked:
            raise RuntimeError('上次采图超时，底层调用尚未返回，请稍后重试')
        if any(getattr(camera, 'backend', None) == 'uvc' for camera in self.cameras.values()):
            return self.resolve_roles()
        return None

    def _open_camera(self, name, roles, timing, *, reuse_preview=False):
        camera = self.cameras[name]
        backend = getattr(camera, 'backend', None)
        started = time.monotonic()
        try:
            reused = self._take_preview(name, reuse=reuse_preview)
            if backend == 'uvc' and camera.device is not None and camera.actual_settings.get('device') != roles[name]:
                camera.close()
                reused = False
            timing['reused_preview'] = reused
            if reused or camera.device is not None or (backend == 'mock' and name in self._opened_cameras):
                return
            camera.open()
            self._opened_cameras.add(name)
            if reuse_preview and backend == 'uvc' and camera.actual_settings.get('device') != roles[name]:
                raise RuntimeError('对刀相机插口在打开期间发生变化，请重试')
            if backend != 'mock' or camera.config.get('warmup'):
                self._needs_warmup.add(name)
        finally:
            timing['open_s'] = time.monotonic() - started

    def open(self) -> None:
        """预检时打开两台相机，保留已成功打开的设备供重试。"""
        if self.opened:
            return
        try:
            roles = self._prepare_open()
        except Exception as exc:
            self.on_stop()
            raise self._camera_error(exc) from exc
        errors = []
        for name in self.cameras:
            try:
                self._open_camera(name, roles, {})
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise self._camera_error(RuntimeError('；'.join(str(error) for error in errors))) from errors[0]
        if roles and any(getattr(camera, 'backend', None) == 'uvc' and camera.actual_settings.get('device') != roles[name]
                         for name, camera in self.cameras.items()):
            self.on_stop()
            raise self._camera_error(RuntimeError('对刀相机插口在打开期间发生变化，请重试'))
        self.opened = True

    def warm_preview(self, name: str) -> None:
        """预览首帧发布前预热，交接时可直接使用已预热的流。"""
        camera = self.cameras[name]
        if camera.backend != 'mock' or camera.config.get('warmup'):
            self._warmup_camera(name, camera.capture, {}, None)
            self._needs_warmup.discard(name)

    def _warmup_camera(self, name: str, read, timing, task_id) -> None:
        """相机打开后先丢弃至少 3 帧，再继续丢至连续 2 帧整幅均值变化 <3%（最多再丢 10 帧）。"""
        prev_mean = None
        for index in range(1, 14):
            image = read()
            timing['warmup_discarded'] = index
            curr_mean = float(np.mean(image))
            if index >= 3 and _mean_change_ratio(prev_mean, curr_mean) < 0.03:
                return
            prev_mean = curr_mean
        label = "正面" if name == "front" else "侧面"
        reason = f"{label}对刀相机打开后预热 13 帧整幅均值仍未稳定（变化 >= 3%），继续采图"
        logging.getLogger(__name__).warning(reason)
        if self.events:
            self.events.emit("warning", reason=reason, camera=name, task_id=task_id)

    def _capture_camera(self, name, payload, timing):
        count = payload.get("frames_per_view", 1)
        requested = payload.get("capture_after")
        camera = self.cameras[name]
        done = threading.Event()
        self.capture_done[name] = done

        class Adapter:
            def __init__(self, camera, done):
                self.camera = camera
                self.done = done

            def snapshot(self):
                try:
                    return self.camera.capture()
                finally:
                    self.done.set()
            snapshot_with_meta = CameraBase.snapshot_with_meta
        worker = CameraWorker("mock", camera.config.get("sn", f"{camera.backend}:{camera.config.get('device', name)}"), Adapter(camera, done), timeout_s=self.timeout_s, role=f"对刀 {name}")
        worker.needs_reopen = name in self.blocked
        frame_index = 0
        try:
            stage = "preview" if payload.get("stage") == "baseline_preview" else "对刀"
            capture_payload = {"stage": stage, "task_id": payload.get("task_id")}
            if requested is not None and time.monotonic() <= requested:
                raise ValueError("采图请求时间尚未到达")
            if name in self._needs_warmup:
                started = time.monotonic()
                def read_preview():
                    done.clear()
                    return worker.execute({"stage": "preview", "task_id": payload.get("task_id")})[0]
                try:
                    self._warmup_camera(name, read_preview, timing, payload.get("task_id"))
                    with self._state_lock:
                        self._needs_warmup.discard(name)
                finally:
                    timing['warmup_s'] = time.monotonic() - started
            elif count > 1 and camera.backend == "uvc":
                # The exclusive worker has no continuous preview stream to
                # drain V4L2. Discard the queued buffers and one in-flight
                # exposure before collecting count distinct reads.
                buffers = int(camera.device.get(cv2.CAP_PROP_BUFFERSIZE)) or 4
                started = time.monotonic()
                try:
                    for _ in range(buffers + 1):
                        done.clear()
                        worker.execute({"stage": "preview", "task_id": payload.get("task_id")})
                        timing['flush_discarded'] += 1
                finally:
                    timing['flush_s'] = time.monotonic() - started
            frames, starts = [], []
            for frame_index in range(1, count + 1):
                done.clear()
                started = time.monotonic()
                try:
                    image, frame_meta = worker.execute(capture_payload)
                finally:
                    timing['frame_s'].append(time.monotonic() - started)
                frames.append(image)
                starts.append(started)
                if frame_index == 1:
                    meta = frame_meta
                    if payload.get('stage') == 'baseline_auto' and self.events and getattr(self.events, 'directory', None) is not None:
                        if write_live(self.events.directory, f'auto_baseline_{name}', image, quality=85):
                            timing['first_image_mono'] = time.monotonic()
            return frames, starts, meta
        except Exception as exc:
            label = "正面" if name == "front" else "侧面"
            detail = f"{label}第 {frame_index} 帧" if frame_index else f"{label}取流"
            raise RuntimeError(f"{detail}：{exc}") from exc
        finally:
            if worker.needs_reopen:
                with self._state_lock:
                    self.blocked.add(name)

    def _prepare_camera(self, name, payload, roles, timing):
        if not self.opened:
            self._open_camera(name, roles, timing, reuse_preview=True)
        return self._capture_camera(name, payload, timing)

    def _capture_prepare(self, payload, timings):
        start = time.monotonic()
        try:
            roles = None if self.opened else self._prepare_open()
        except Exception as exc:
            self.on_stop()
            raise self._camera_error(exc) from exc
        finally:
            timings['camera_preflight_s'] = time.monotonic() - start
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='baseline-camera') as pool:
                pending = {name: pool.submit(self._prepare_camera, name, payload, roles, timings['cameras'][name])
                           for name in self.cameras}
                captured = {name: future.result() for name, future in pending.items()}
        except Exception as exc:
            # Join both pipelines before closing. Reads that timed out still
            # own the device until the existing retry check sees them return.
            self.on_stop()
            raise self._camera_error(exc) from exc
        self.opened = True
        return captured

    def _capture_serial(self, payload, camera_timings):
        for name in self.cameras:
            try:
                frames = self._capture_camera(name, payload, camera_timings[name])
            except Exception as exc:
                self.on_stop()
                raise self._camera_error(exc) from exc
            yield name, frames

    def _capture_parallel(self, payload, camera_timings):
        try:
            with ThreadPoolExecutor(max_workers=len(self.cameras), thread_name_prefix='baseline-camera') as pool:
                pending = {name: pool.submit(self._capture_camera, name, payload, camera_timings[name])
                           for name in self.cameras}
                return [(name, future.result()) for name, future in pending.items()]
        except Exception as exc:
            self.on_stop()
            raise self._camera_error(exc) from exc

    def execute(self, payload: dict[str, Any]) -> CaptureImages:
        """取得两视图；五帧请求只返回在该请求之后发起的新取图。"""
        timings = payload.get('prepare_timings')
        camera_timings = {name: {'open_s': 0., 'warmup_s': 0., 'warmup_discarded': 0,
                                 'flush_s': 0., 'flush_discarded': 0, 'frame_s': []}
                          for name in self.cameras}
        if timings is not None:
            timings['cameras'] = camera_timings
        if timings is None:
            self.open()
            if payload.get("stage") == "baseline_auto":
                captured = self._capture_parallel(payload, camera_timings)
            else:
                captured = self._capture_serial(payload, camera_timings)
        else:
            captured = self._capture_prepare(payload, timings).items()

        result = CaptureImages()
        for name, (frames, starts, meta) in captured:
            result[name] = frames[0]
            result.frames[name] = frames
            result.capture_times[name] = starts
            if str(payload.get("stage", "")).startswith("baseline_"):
                continue
            if self.events and self.events.run_directory is not None:
                sequence, capture_id = self.events.next_capture()
                archive = getattr(self.events, "archive", None)
                tray = self.events.tray_id or "none"
                iteration = payload.get("iteration", 1)
                kind, shot, view = f"calib_{name}", f"i{iteration:02d}", payload.get("view", 0)
                stem = f"{sequence:06d}_{kind}_t{tray_number(tray)}_v{view:02d}_{shot}"
                base = self.events.run_directory.relative_to(self.events.directory) / "images"
                enabled = archive is not None and archive.enabled
                meta["capture_seq"] = sequence
                self.events.emit("capture", capture_id=capture_id, xid=self.events.xid, kind=kind, tray=tray,
                                 view=view, shot=shot, task_id=payload.get("task_id"),
                                 request_func=payload.get("request_func"), actual_xyz=payload.get("actual"),
                                 target_xyz=payload.get("target"), raw_path=str(base / f"{stem}_raw.png") if enabled else None,
                                 ovl_path=str(base / f"{stem}_ovl.jpg") if enabled else None,
                                 queued_wall=self.events.clock().isoformat(), **meta)
                if archive:
                    try:
                        result.raw_paths[name] = archive.capture_raw(result[name], sequence=sequence,
                            capture_id=capture_id, kind=kind, tray=tray, view=view, shot=shot,
                            task_id=payload.get("task_id"))
                    except Exception:
                        logging.getLogger(__name__).exception("对刀原图归档失败")
            elif self.events:
                self.events.emit("capture", task_id=payload.get("task_id"), stage="对刀", role=name, **meta)
        if payload.get('camera_settings'):
            result.camera_settings = {name: camera.settings_snapshot() for name, camera in self.cameras.items()}
        return result

    def on_stop(self) -> None:
        """关闭两台相机，兼容预检失败后的重复清理。"""
        for name, camera in self.cameras.items():
            with self._preview_lock:
                retained = self._retained_previews.pop(name, None)
                if retained:
                    retained[1].cancel()
                if name not in self.blocked:
                    camera.close()
        self._opened_cameras.clear()
        self._needs_warmup.clear()
        self.opened = False
