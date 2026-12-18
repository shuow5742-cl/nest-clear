"""在后台执行检测、平面投影和跨帧身份判定，向行为树返回本帧结果。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import logging
import math
import time
import threading
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from autoweaver.worker import AsyncRequestWorker

from nest_clear.config import VisionConfig
from nest_clear.plan.window_views import WindowViews, inset_polygon, plan_window_views
from nest_clear.vision import exposure_gate
from nest_clear.vision.exposure_shadow import ShadowJudge
from nest_clear.vision.detector import Detector, ModuleTarget, PixelTarget, postprocess
from nest_clear.vision.film_window import (
    FilmPose, FilmWindow, WindowError, WindowShift, consistent_frames, crop_window, fit_tray_pose,
)
from nest_clear.vision.geometry import Calibration, pixel_to_module, scale_um_per_px
from nest_clear.guard import GuardError
from nest_clear.vision.hair.scaling import INVENTORY
from nest_clear.vision.fine import FineResult
from nest_clear.vision.hair import HairCandidate, HairDetectConfig, detect_candidates, effective_pixel_values, scaled
from nest_clear.vision.hair_integration import Observation, measure, observation_rank
from nest_clear.vision.modes.big import BigHairMode
from nest_clear.vision.modes.frame import HairFrame, HairMode, stub_observation
from nest_clear.vision.modes.small import SmallHairMode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FilmPlan:
    """保存本盘联合位姿、可挑范围、粗拍规划和拟合记录。"""

    pose: FilmPose
    scan: WindowViews
    corners_xyz: tuple[tuple[float, float, float], ...]
    pick_window: tuple[tuple[float, float], ...]
    frame_indices: tuple[int, ...]
    residual_px: float
    calibration_token: object


class HairDetector:
    """缓存一次缩放后的毛检测参数，为视觉 Worker 提供全部候选。"""

    def __init__(self, config: HairDetectConfig, calibration: Calibration | None = None, camera_z: float = 0., scale_z_bin_mm: float = 0.1) -> None:
        self.reference = config
        self.calibration = calibration
        if not math.isfinite(scale_z_bin_mm) or scale_z_bin_mm <= 0:
            raise ValueError("scale_z_bin_mm 必须为正有限数")
        self.scale_z_bin_mm = scale_z_bin_mm
        self.cache = {}
        self._logged_keys = set()
        self.config = self.for_z(camera_z) if calibration is not None else scaled(config)
        for name, (_, category, _) in INVENTORY.items():
            before, after = getattr(config, name), getattr(self.config, name)
            kind = "面积" if category == "area" else "长度" if category in ("length", "kernel", "fiber_kernel", "radius_optional") else "无关"
            logger.info("参数 %s：%s → %s（类型：%s）", name, before, after, kind)
            k = config.reference_um_per_px / self.config.um_per_px
            floor_hit = (category == "kernel" and before * k < 3) or (category == "fiber_kernel" and before * config.fiber_ds * k / self.config.fiber_ds < 3)
            if category in ("length", "area", "kernel", "fiber_kernel") and isinstance(after, (int, float)) and (floor_hit or after <= (4 if category == "area" else 2)):
                logger.warning("参数 %s 换算后仅 %s %s，低分辨率下可能失效，需用真图复核", name, after, "px²" if category == "area" else "px")

    def for_z(self, z: float) -> HairDetectConfig:
        if not math.isfinite(z):
            raise GuardError("VISION-SCALE", f"拍照 Z 非有限值：{z}", "视觉尺度", "检查 PLC 实时坐标。")
        key = math.floor(z / self.scale_z_bin_mm + 0.5)
        bin_z = key * self.scale_z_bin_mm
        if key not in self.cache:
            scale = scale_um_per_px(self.calibration, self.calibration.plane_z, bin_z)
            expected = self.reference.expected_um_per_px
            if abs(scale / expected - 1) > self.reference.scale_tolerance:
                raise GuardError("VISION-SCALE", f"标定推出的尺度 {scale:.3f} µm/px 与配置期望 {expected:.3f} 不符", f"拍照 Z={z}", "检查标定文件/工作距离/配置。")
            if key not in self._logged_keys and len(self._logged_keys) < 16:
                logger.info("拍照 Z 分档=%s mm，标定尺度 %.5f µm/px", bin_z, scale)
                self._logged_keys.add(key)
            if len(self.cache) >= 16:
                del self.cache[next(iter(self.cache))]
            self.cache[key] = scaled(replace(self.reference, um_per_px=scale))
        return self.cache[key]

    def detect(self, image: np.ndarray) -> list[HairCandidate]:
        """将单通道图转为 BGR 后执行完整检测流水线。"""
        return detect_candidates(image, self.config)

    def detect_roi(self, image: np.ndarray, roi: tuple[int, int, int, int]) -> list[HairCandidate]:
        return detect_candidates(image, self.config, roi=roi)


class VisionWorker(AsyncRequestWorker):
    """为每帧计算物理门、挑后结果和已尝试过滤，不阻塞行为树 tick。"""

    name = "vision"
    # 识别结果可含掩膜、得分图和局部灰度块，同样只保留最近 4 条。
    max_retained_results = 4

    def __init__(self, detector: Detector | HairDetector, calibration: Calibration, radius: float,
                 maximum: int, config: VisionConfig | None = None, *, pick_accuracy: dict[str, Any] | None = None) -> None:
        """保存检测器及投影、筛选参数，兼容旧版目标后处理调用。"""
        super().__init__()
        self._calibration_lock = threading.RLock()
        self.detector = detector
        self.calibration = calibration
        self.radius = radius
        self.maximum = maximum
        self.config = config
        self._modes: dict[str, HairMode] = (
            {"big": BigHairMode(config), "small": SmallHairMode(config)} if config is not None else {}
        )
        self._big_detector = None
        self.pick_accuracy = pick_accuracy if pick_accuracy is not None else {}
        self._shadow = ShadowJudge() if config is not None and config.exposure_gate.shadow_record else None
        settings = config.film_window if config is not None else None
        self._film_window = None
        self._window_executor = None
        if settings is not None and settings.enabled:
            if settings.layout_data is None:
                raise ValueError("启用菲林内框需要已校验的布局")
            self._film_window = FilmWindow(settings.layout_data, settings.margin_mm,
                                           settings.min_markers, settings.max_residual_px)
            self._window_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="film-window")
        self._film_calibration_token = object()

    def on_stop(self) -> None:
        """关停大小毛检测线程池和影子进程池。"""
        with self._calibration_lock:
            if self._window_executor is not None:
                self._window_executor.shutdown()
            for name in ("big", "small"):
                mode = self._modes.get(name)
                if isinstance(mode, (BigHairMode, SmallHairMode)):
                    mode.shutdown()
            if self._shadow is not None:
                self._shadow.shutdown()

    def update_calibration(self, calibration: Calibration) -> None:
        with self._calibration_lock:
            self.calibration = calibration
            self._film_calibration_token = object()
            for detector in (self.detector, self._big_detector):
                if isinstance(detector, HairDetector):
                    detector.calibration = calibration
                    detector.cache.clear()
                    detector._logged_keys.clear()

    def execute(self, payload: dict[str, Any]) -> Any:
        with self._calibration_lock:
            result = self._execute(payload)
            if self._shadow is not None and payload.get("work_action") in ("coarse", "fine"):
                while (event := self._shadow.poll()) is not None:
                    result.setdefault("exposure_gate_shadow_events", []).append(event)
            return result

    def _execute(self, payload: dict[str, Any]) -> Any:
        """检测当前帧并以模组坐标复核待挑目标、过滤本盘已尝试目标。"""
        start = time.perf_counter()
        pose = payload["pose"]
        cycle = payload.get("cycle")
        stage = payload.get("work_action")
        if getattr(cycle, "film_mode", False) and stage in ("coarse", "fine", "repeat_align"):
            return self._film_detect(payload, start)
        if stage == "locate":
            return self._locate_tray(payload)
        detector = self.detector
        if self.config is not None and stage in ("coarse", "fine"):
            mode = getattr(cycle, "hair_mode", "small")
            detector = self._mode_detector(mode, pose)
            return self._hair_frame(payload, detector, self._modes[mode], start)
        if isinstance(detector, HairDetector) and detector.calibration is not None:
            detector.config = detector.for_z(pose[2])
        pixels = detector.detect(payload["image"])
        if self.config is None:
            targets = [ModuleTarget(p, pixel_to_module(p.u, p.v, pose, self.calibration)) for p in pixels]
            return postprocess(targets, self.radius, self.maximum)
        visible = [pixel for pixel in pixels if not self._ignored(pixel)]
        observations = [
            measure(pixel, pose, self.calibration, self.config.small_hair_settings.hair_detector)
            if isinstance(pixel, HairCandidate) else stub_observation(pixel, pose, self.calibration)
            for pixel in visible
        ]
        self._assign_responsibility(observations, payload)
        eligible = sorted((o for o in observations if o.status == "eligible"), key=observation_rank, reverse=True)
        return {
            "observations": observations, "eligible": eligible, "result": None, "warnings": [],
            "count": len(observations), "eligible_count": len(eligible),
            "rejections": dict(Counter(o.reason for o in observations if o.reason)),
            "ignored_count": len(pixels) - len(visible),
            "other_view_count": sum(o.status == "other_view" for o in observations),
            "failed_count": sum(o.status == "failed" for o in observations),
            "elapsed_ms": (time.perf_counter() - start) * 1000,
        }

    def _mode_detector(self, mode, pose):
        if mode != "big" or not isinstance(self.detector, HairDetector):
            return self.detector
        if self._big_detector is None:
            calibration = self.calibration if self.detector.calibration is not None else None
            self._big_detector = HairDetector(self.config.big_hair_detector, calibration, pose[2],
                                              self.config.scale_z_bin_mm)
        return self._big_detector

    def _hair_frame(self, payload, detector, mode: HairMode, start):
        cycle, stage, pose, image = (payload[key] for key in ("cycle", "work_action", "pose", "image"))
        enabled = getattr(cycle, "exposure_gate", False)
        location = crop = window_event = None
        scaled_config = None
        if isinstance(detector, HairDetector):
            if self._window_executor is not None and isinstance(mode, BigHairMode):
                gray_full = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                need_bgr = bool(enabled or self._shadow is not None)
                window = self._window_executor.submit(
                    self._prepare_film_window, image, pose, cycle,
                    gray_full=gray_full, need_bgr=need_bgr,
                )
                # 裁图及填充值决定后续全图统计。等待期间只准备与内框无关的尺度。
                try:
                    scaled_config = detector.for_z(pose[2]) if detector.calibration is not None else detector.config
                finally:
                    location, crop, window_event = window.result()
                detector.config = scaled_config
            else:
                if self._film_window is not None:
                    location, crop, window_event = self._prepare_film_window(image, pose, cycle)
                if detector.calibration is not None:
                    detector.config = detector.for_z(pose[2])
                scaled_config = detector.config

        @cache
        def frame_scale():
            if scaled_config is not None:
                return scaled_config.um_per_px
            return scale_um_per_px(self.calibration, self.calibration.plane_z, pose[2])

        @cache
        def gray_image():
            pixels = crop.masked_image(image) if crop is not None else image
            return pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)

        gate_config = self.config.exposure_gate

        def apply_exposure(observations, result):
            if enabled:
                event = exposure_gate.apply(observations, gray_image(), frame_scale(), gate_config, enabled=True)
                if "exposure_gate_event" in result:
                    result["exposure_gate_event"][1].extend(event[1])
                else:
                    result["exposure_gate_event"] = event

        def assign_responsibility(observations):
            self._assign_responsibility(observations, payload)

        detect_roi = detector.detect_roi if stage == "fine" and isinstance(mode, BigHairMode) and isinstance(detector, HairDetector) else None
        frame = HairFrame(image, pose, self.calibration, crop, location, detector.detect, scaled_config,
                          frame_scale, self._ignored, assign_responsibility, apply_exposure, cycle, detect_roi)
        result = mode.coarse(frame) if stage == "coarse" else mode.fine(frame)
        if location is not None:
            result.update(film_window=window_event, film_window_outline=location)
        if not enabled and self._shadow is not None:
            observations = result["observations"]
            shadow_image = crop.masked_image(image) if crop is not None and observations else image
            self._shadow.submit(observations, shadow_image, frame_scale(), gate_config, frame={
                "capture_id": payload.get("capture_id"), "task_id": payload.get("task_id"),
                "kind": stage, "view": getattr(cycle, "view_index", 0) + 1,
            })
        result["elapsed_ms"] = (time.perf_counter() - start) * 1000
        result["um_per_px"] = frame_scale()
        return result

    def _ignored(self, pixel):
        if isinstance(pixel, HairCandidate):
            x1, y1, x2, y2 = pixel.bbox
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
        else:
            x, y = pixel.u, pixel.v
        return any(a <= x <= c and b <= y <= d for a, b, c, d in self.config.ignore_regions_px)

    def _assign_responsibility(self, observations, payload):
        path, scan = payload.get("scan_path"), payload.get("scan")
        if self.config.responsibility_zone and path and scan is not None:
            center = pixel_to_module(self.calibration.K[0, 2], self.calibration.K[1, 2],
                                     payload["pose"], self.calibration)
            centers = [(center[0] + p[0] - scan[0], center[1] + p[1] - scan[1]) for p in path]
            for observation in observations:
                if observation.status == "eligible" and not owns_target(observation.target.xyz[:2], center[:2], centers):
                    observation.status = "other_view"

    def _require_film_calibration(self, token):
        """更新相机标定后拒绝继续使用本盘的定位帧或规划。"""
        if token is not self._film_calibration_token:
            raise GuardError("FILM-WINDOW", "相机标定已更新，本盘标定框位姿失效",
                             "标定框定位", "请重新开盘定位标定框。")

    def _locate_tray(self, payload):
        """在视觉线程识别定位标记、联合求位姿并规划视野。"""
        cycle, image, pose = payload["cycle"], payload["image"], payload["pose"]
        if cycle.locate_frames:
            self._require_film_calibration(cycle.locate_calibration_token)
        settings = self.config.film_window
        frame = self._film_window.fit_frame(image, pose, self.calibration)
        frames = (*cycle.locate_frames, frame)
        inner = self._film_window.inner
        good, differences = consistent_frames(frames, inner, settings.frame_consistency_mm)
        result = {"frame": frame, "calibration_token": self._film_calibration_token,
                  "differences": differences, "corners_xyz": (
                      frame.film_pose.corners_xyz(inner).tolist() if frame.film_pose is not None else None)}
        problem = None
        if len(good) >= settings.min_locate_frames:
            try:
                result["plan"] = self._plan_tray(payload, frames, good)
                return result
            except GuardError as exc:
                result["error"] = exc
                return result
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                problem = str(exc)
        if len(frames) >= len(cycle.locate_positions):
            result["error"] = self._locate_error(frames, differences, problem)
        return result

    def _plan_tray(self, payload, frames, good):
        """联合入选帧并生成本盘的可挑多边形和粗拍位。"""
        settings = self.config.film_window
        film, residual = fit_tray_pose([frames[i] for i in good], self.calibration)
        xyz = film.corners_xyz(self._film_window.inner)
        xy = xyz[:, :2]
        pick_window = inset_polygon(xy, settings.margin_mm)
        scan = plan_window_views(xy, self.calibration, payload["scan_z"], payload["image"].shape,
                                 payload["min_overlap_mm"], payload["travel"], payload["pose"][:2])
        return FilmPlan(film, scan, tuple(map(tuple, xyz.tolist())), pick_window, tuple(i + 1 for i in good),
                        residual, self._film_calibration_token)

    @staticmethod
    def _locate_error(frames, differences, problem):
        """汇总耗尽定位位后每张照片和每对可用帧的诊断。"""
        messages = []
        for index, frame in enumerate(frames, 1):
            residual = "不可用" if frame.residual_px is None else f"{frame.residual_px:.3f} px"
            message = f"第 {index} 张检出标记 {len(frame.markers)} 个，残差 {residual}"
            messages.append(f"{message}（{frame.reason}）" if frame.reason else message)
        pairs = "、".join(f"{a+1} 与 {b+1} 张：{diff:.2f} mm" for (a, b), diff in differences.items())
        messages.append(f"帧间四角平面最大差值：{pairs or '无可比较帧对'}")
        if problem:
            messages.append(problem)
        reason = "标定框联合位姿解算失败" if problem else "可用且一致的定位帧不足"
        return GuardError("FILM-WINDOW", reason + "；" + "；".join(messages), "标定框定位",
                          "检查料盘是否放好、标定框是否大面积被盖住或反光、照明是否打开。")

    def _prepare_film_window(self, image, pose, cycle, *, gray_full=None, need_bgr=True):
        """在标定锁内用本帧标记或开盘位姿生成图像掩膜。"""
        start = time.perf_counter()
        plan = getattr(cycle, "film_plan", None)
        if plan is not None:
            self._require_film_calibration(plan.calibration_token)
        try:
            plan_pose = plan.pose if plan else None
            location = self._film_window.locate(
                image, pose, self.calibration, plan_pose,
                self.config.film_window.tray_shift_mm, gray=gray_full,
            )
        except WindowShift as exc:
            raise GuardError("FILM-WINDOW-SHIFT", f"料盘在挑取过程中移动：{exc}", "菲林内框定位",
                             "检查料盘是否松动，重新开盘定位标定框。") from exc
        except WindowError as exc:
            raise GuardError("FILM-WINDOW", str(exc), "菲林内框定位",
                             "检查料盘是否放好、菲林是否被遮挡或反光、照明是否打开。") from exc
        crop = crop_window(image, location, gray_full=gray_full, need_bgr=need_bgr)
        event = {"source": location.source, "markers": location.markers, "residual_px": location.residual_px,
                 "shift_mm": location.shift_mm,
                 "area_ratio": crop.area_ratio, "elapsed_ms": (time.perf_counter() - start) * 1000}
        return location, crop, event

    def _film_detect(self, payload, start):
        from nest_clear.tooloffset.detection import cross_rejection_reason, detect, refine_cross_center
        cycle, pose = payload['cycle'], payload['pose']
        calibration = getattr(cycle, 'film_calibration', None)
        non_pickable_labels = getattr(cycle, 'film_non_pickable', None)
        if calibration is None or non_pickable_labels is None:
            raise GuardError('FILM-CONFIG', '菲林模式缺少平面标定或不可去目标配置', '菲林目标识别', '检查本盘测试模式配置。')
        observations = []
        image = payload['image']
        repeat = payload['work_action'] == 'repeat_align'
        fine = repeat or payload['work_action'] == 'fine'
        coarse = cycle.current_target() if fine else None
        label = getattr(coarse, 'film_label', None)
        refine_pick = repeat or (fine and self.pick_accuracy.get('target_center') == 'cross')
        regions = self.config.ignore_regions_px if self.config is not None else ()

        def ignored(u, v):
            return any(a <= u <= c and b <= v <= d for a, b, c, d in regions)

        for film in detect(image, sheet=self.pick_accuracy.get('sheet', 'v2')):
            u, v = film.ring_uv
            # 精拍待选靶用精化后的扎点检查屏蔽区。
            if not (refine_pick and film.label == label) and ignored(u, v):
                continue
            xyz = pixel_to_module(u, v, pose, calibration)
            marker = np.asarray(film.marker)
            size = max(8., float(np.linalg.norm(marker[1] - marker[0])) * 2)
            candidate = HairCandidate((u, v), None, (), (u-size, v-size, u+size, v+size),
                                      (u, v), 0, 0, None, None, 'film', 'film')
            reason = '不可去' if film.label in non_pickable_labels else None
            obs = Observation(ModuleTarget(PixelTarget(u, v, 1., film), xyz), xyz,
                              candidate, 0., 1., reason, 'rejected' if reason is not None else 'eligible')
            obs.film_label = film.label
            observations.append(obs)
        path, scan = payload.get('scan_path'), payload.get('scan')
        if (payload['work_action'] == 'coarse' and self.config is not None and
                self.config.responsibility_zone and path and scan is not None):
            center = pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)
            centers = [(center[0] + point[0] - scan[0], center[1] + point[1] - scan[1]) for point in path]
            for observation in observations:
                if observation.status == 'eligible' and not owns_target(observation.target.xyz[:2], center[:2], centers):
                    observation.status = 'other_view'
        result = {'observations': observations}
        if fine:
            choices = [o for o in observations if label is not None and o.film_label == label
                       and (repeat or o.status == 'eligible')]
            center = None
            if self.config is not None and not repeat:
                center = pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)
                choices = [o for o in choices if not cycle.is_attempted(o.identity) and
                           (refine_pick or all(abs(o.identity[axis] - center[axis]) <= self.config.fine_box_half_mm
                                               for axis in (0, 1)))]
            selected = min(choices, key=lambda o: math.dist(o.identity[:2], coarse.identity[:2]), default=None)
            reason = None
            status = 'ok'
            if selected is not None and refine_pick:
                film = selected.target.pixel.info
                uv, quality = refine_cross_center(image, film)
                rejection = cross_rejection_reason(
                    film, uv, quality,
                    gross_tol_mm=self.pick_accuracy['cross_gross_tol_mm'],
                    fit_tol_mm=self.pick_accuracy['cross_fit_tol_mm'],
                )
                if rejection is not None:
                    status, reason = 'fine_rejected', f'十字中心精化失败：{rejection}'
                else:
                    xyz = pixel_to_module(*uv, pose, calibration)
                    if ignored(*uv):
                        status, reason = 'fine_rejected', '精化十字中心位于屏蔽区'
                    elif center is not None and any(
                            abs(xyz[axis] - center[axis]) > self.config.fine_box_half_mm for axis in (0, 1)):
                        status, reason = 'fine_point_outside', '精化十字中心在精定位框外'
                    else:
                        # 扎点用十字中心，跨帧匹配继续用圆环身份点。
                        selected.target = ModuleTarget(replace(selected.target.pixel, u=uv[0], v=uv[1]), xyz)
                        selected.candidate = replace(selected.candidate, pick_uv=uv)
            if selected is None:
                result['fine_result'] = FineResult('fine_empty')
            elif reason is not None:
                selected.status, selected.reason = 'rejected', reason
                result['fine_result'] = FineResult(status, selected.candidate, box_candidate_count=len(choices), reason=reason)
            else:
                result['fine_result'] = FineResult('ok', selected.candidate, selected.candidate.pick_uv,
                                                   selected.target.xyz, identity=selected.identity,
                                                   box_candidate_count=len(choices))
        result['elapsed_ms'] = (time.perf_counter() - start) * 1000
        return result


def owns_target(target: tuple[float, ...], center: tuple[float, ...], centers: list[tuple[float, float]]) -> bool:
    """相等时本视野也负责；距离比较使用扎点的模组坐标。"""
    distance = math.dist(target, center)
    return all(distance <= math.dist(target, other) + 1e-9 for other in centers)
