"""两台对刀相机统一采集接口及模拟、大恒和 UVC 后端。"""

from typing import Any, Callable
import errno
import hashlib
import fcntl
import os
import logging
from pathlib import Path
from .v4l2_enum import _is_capture_device, enumerate_capture_devices, resolve_tooltip_roles
from .v4l2_controls import V4L2Controls, DEFAULTS
from .tooltip_camera_store import load_settings, measurement_for_device
import cv2
import numpy as np

from nest_clear.guard import GuardError




class CalibCamera:
    """封装单视图设备，图像统一输出为灰度 uint8。"""

    def __init__(self, name: str, config: dict, position: Callable[[], object] | None = None) -> None:
        """保存视图配置以及模拟时的平台坐标来源。"""
        self.name = name
        self.config = config
        self.backend = config.get("backend")
        self.position = position
        self.device: Any = None
        self.rng = np.random.default_rng(config.get("seed", 0))
        self.controls = None
        self.actual_settings = {}
        self.exposure_status = "未测曝光"
        self._ownership_fd = None

    def _lock_ownership(self, device=None):
        if self._ownership_fd is not None:
            return
        directory = self.config.get('_ownership_dir')
        if not directory:
            return
        identity = (self.config.get('sn') if self.backend == 'daheng' else device or self.config.get('device')) or self.config.get('sn') or self.name
        if isinstance(identity, int):
            identity = f'/dev/video{identity}'
        identity = os.path.realpath(str(identity)) if str(identity).startswith('/dev/') else str(identity)
        lockdir = Path(directory) / 'state' / 'camera_locks'
        lockdir.mkdir(parents=True, exist_ok=True)
        fd = os.open(lockdir / (hashlib.sha256(identity.encode()).hexdigest() + '.lock'), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError(f'{self.name} 对刀相机仍被父程序预览占用，请等待相机释放后重试')
        self._ownership_fd = fd

    def open(self) -> None:
        """打开指定设备，失败时报告相机身份和现场检查项。"""
        try:
            device = None
            if self.backend == 'uvc':
                resolver = self.config.get('_role_resolver')
                roles = resolver() if resolver else resolve_tooltip_roles(self.config.get('usb_vendor_id', '05a3'), self.config.get('usb_product_id', '9230'))
                device = roles[self.name]
            self._lock_ownership(device)
            if self.backend == "mock":
                if self.position is None:
                    raise ValueError("mock 需要坐标来源")
            elif self.backend == "uvc":
                self.exposure_status = '未测曝光'
                store = self.config.get('settings_path', 'config/calibration/tooltip_cameras.yaml')
                data = load_settings(store)
                label = "主" if self.name == "front" else "辅助"
                path = f"/dev/video{device}" if isinstance(device, int) else device
                if not os.path.exists(path):
                    raise FileNotFoundError(f"未找到{label}对刀相机：{path}，检查线缆与插口")
                if not _is_capture_device(path): raise ValueError(f"{path} 不是视频 capture 节点（可能是元数据节点）")
                self.device = cv2.VideoCapture(device, cv2.CAP_V4L2)
                if not self.device.isOpened(): raise OSError("VideoCapture 无法打开")
                try:
                    if not self.device.set(cv2.CAP_PROP_BUFFERSIZE, 1):
                        logging.getLogger(__name__).warning('%s 对刀相机不支持设置缓冲区大小为 1', self.name)
                except Exception as exc:
                    logging.getLogger(__name__).warning('%s 对刀相机无法设置缓冲区大小为 1: %s', self.name, exc)
                settings = {**DEFAULTS, **self.config.get("camera_controls", {})}
                self.device.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))
                self.device.set(cv2.CAP_PROP_FRAME_WIDTH, settings['width'])
                self.device.set(cv2.CAP_PROP_FRAME_HEIGHT, settings['height'])
                ok, _ = self.device.read()
                if not ok: raise OSError("启动取流失败；检查 USB 带宽和连接")
                actual_format = int(self.device.get(cv2.CAP_PROP_FOURCC))
                width, height = int(self.device.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.device.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if (width, height, actual_format) != (settings['width'], settings['height'], cv2.VideoWriter_fourcc(*'YUYV')):
                    raise ValueError(f"格式回读不一致：期望 YUYV {settings['width']}x{settings['height']}，实际 fourcc={actual_format} {width}x{height}")
                saved = measurement_for_device(data, device)
                if saved.get('measured') and saved.get('device') == device and type(saved.get('exposure')) is int:
                    settings['exposure'] = saved['exposure']; self.exposure_status = '已测曝光'
                self.controls = V4L2Controls(path)
                def settle():
                    for _ in range(3): self.capture()
                actual = self.controls.apply(settings, settle)
                self.actual_settings = {'device': device, 'format': 'YUYV', 'width': width, 'height': height, 'controls': actual, 'exposure_status': self.exposure_status}
            elif self.backend == "daheng":
                from autoweaver.sensor.camera.base import CameraConfig
                from autoweaver.sensor.camera.daheng import DahengCamera

                self.device = DahengCamera(CameraConfig(device_sn=self.config["sn"], trigger_mode=True))
                if not self.device.open():
                    raise OSError("大恒相机返回打开失败")
            else:
                raise ValueError(f"未知后端 {self.backend!r}")
        except Exception as exc:
            self.close()
            if (isinstance(exc, OSError) and exc.errno == errno.ENOSPC) or "No space left on device" in str(exc):
                exc = OSError("USB 带宽不足：请检查连接并尝试更换 USB 根端口")
            raise GuardError(
                "CALIB-CAMERA-OPEN",
                f"{self.name} 相机打开失败：{exc}",
                f"标定相机 {self.name}，后端 {self.backend}",
                "检查供电、连线、设备索引或 SN、访问权限及大恒 SDK。",
            ) from exc

    def capture(self) -> np.ndarray:
        """采集一张原始灰度图；模拟剪影随平台位姿移动。"""
        try:
            if self.backend == "mock":
                size = self.config.get("size", [480, 640])
                image = np.full(size, 255, dtype=np.uint8)
                if not self.config.get("undetectable", False):
                    position = np.asarray(self.position(), dtype=float)
                    point = np.asarray(self.config["target_uv"], dtype=float) + np.asarray(
                        self.config["jacobian"], dtype=float
                    ) @ (
                        position
                        - np.asarray(self.config["p0"], dtype=float)
                        + np.asarray(self.config.get("tip_offset", [0, 0, 0]), dtype=float)
                    )
                    point += self.rng.normal(0, self.config.get("noise_px", 0), 2)
                    x, y = np.rint(point).astype(int)
                    cv2.line(image, (x, y - 45), (x, y), 0, 4)
                if not self.config.get("ref_tip_undetectable", False):
                    h_img, w_img = image.shape
                    rx, ry = np.rint(self.config.get("ref_tip_uv", [w_img * 0.5, h_img - 30])).astype(int)
                    half_top = 6
                    half_bot = half_top + max(4, int(round((h_img - 1 - ry) * 0.55)))
                    poly = np.array(
                        [[rx - half_top, ry], [rx + half_top, ry], [rx + half_bot, h_img - 1], [rx - half_bot, h_img - 1]],
                        dtype=np.int32,
                    )
                    cv2.fillPoly(image, [poly], 0)
                return image
            if self.backend == "uvc":
                ok, image = self.device.read()
                if not ok:
                    raise OSError("读取帧失败")
            else:
                image = self.device.snapshot()
            image = np.asarray(image)
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim != 2 or image.dtype != np.uint8 or not image.size:
                raise ValueError("图像不是有效的 8 位灰度图")
            return image
        except Exception as exc:
            raise GuardError(
                "CALIB-CAMERA-CAPTURE",
                f"{self.name} 采图失败：{exc}",
                f"后端 {self.backend}",
                "检查相机连接、触发模式和图像格式。",
            ) from exc

    def set_exposure(self, value: int) -> None:
        if self.controls is None: raise RuntimeError("相机控制未打开")
        self.controls.set('exposure', value)
        actual = self.controls.get('exposure')
        if actual != value: raise ValueError(f"exposure 期望 {value}，实际 {actual}")
        self.actual_settings['controls']['exposure'] = actual

    def get_exposure(self) -> int:
        if self.controls is None: raise RuntimeError("相机控制未打开")
        return self.controls.get('exposure')

    def exposure_limits(self):
        if self.controls is None: raise RuntimeError('相机控制未打开')
        control = self.controls.query('exposure')
        return {'min': int(control.minimum), 'max': int(control.maximum), 'step': max(1, int(control.step))}

    def settings_snapshot(self) -> dict:
        from copy import deepcopy
        return deepcopy(self.actual_settings)

    def close(self) -> None:
        """释放相机资源。"""
        if self.controls is not None:
            self.controls.close()
            self.controls = None
        if self.device is not None:
            if self.backend == "uvc":
                self.device.release()
            else:
                self.device.close()
            self.device = None
        if self._ownership_fd is not None:
            fcntl.flock(self._ownership_fd, fcntl.LOCK_UN)
            os.close(self._ownership_fd)
            self._ownership_fd = None
