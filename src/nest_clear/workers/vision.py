"""在后台执行检测、平面投影和跨帧身份判定，向行为树返回本帧结果。"""
from collections import Counter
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
    FilmPose, FilmWindow, WindowError, WindowLocation, WindowShift, candidate_in_window, consistent_frames,
    crop_window, fit_tray_pose, restore_candidate,
)
from nest_clear.vision.foreign import BBox, INSET_EROSION_PX, ForeignObject, detect_foreign, foreign_pick_reason
from nest_clear.vision.geometry import Calibration, pixel_to_module, scale_um_per_px
from nest_clear.guard import GuardError
from nest_clear.vision.hair.scaling import INVENTORY
from nest_clear.vision.fine import FineResult, fine_roi_box, select_fine_target
from nest_clear.vision.hair import HairCandidate, HairDetectConfig, detect_candidates, effective_pixel_values, scaled
from nest_clear.vision.hair_integration import Observation, boxes_intersect, gate_reason_text, measure
from nest_clear.vision.hair.steps import CoreMask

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
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return detect_candidates(image, self.config)


def stub_observation(pixel: PixelTarget, pose: tuple[float, float, float], calibration: Calibration) -> Observation:
    """将测试用像素目标适配为观察结果；分数作为排序键，不应用物理门。"""
    xyz = pixel_to_module(pixel.u, pixel.v, pose, calibration)
    candidate = HairCandidate(
        (pixel.u, pixel.v), None, (), (pixel.u - 2, pixel.v - 2, pixel.u + 2, pixel.v + 2),
        (pixel.u, pixel.v), 0, 0, None, None, "stub", "stub",
    )
    return Observation(ModuleTarget(pixel, xyz), xyz, candidate, 0, pixel.score, None)


def _foreign_candidate(obj: ForeignObject, um_per_px: float) -> HairCandidate | None:
    """将确认为毛且扎点在毛芯上的对象转为正常挑取候选。"""
    mask, pick = obj.core_mask, obj.pick_uv
    if obj.kind == "blue" or mask is None or pick is None or len(obj.contour) < 3 or not mask.contains(pick):
        return None
    contour = np.asarray(obj.contour, dtype=np.int32)
    if cv2.pointPolygonTest(contour, pick, False) < 0:
        return None
    x, y, width, height = cv2.boundingRect(contour)
    bbox = (x, y, x + width, y + height)
    mm_per_px = um_per_px / 1000
    return HairCandidate(pick, None, obj.contour, bbox, (x + width / 2, y + height / 2),
                         obj.core_length_mm / mm_per_px, round(obj.core_area_mm2 / mm_per_px**2),
                         None, None, None, "foreign", mask)


def _center_in_roi(candidate: HairCandidate, roi: BBox, mask: np.ndarray | None) -> bool:
    """检查整图候选中心是否落在精拍框与内框掩膜的交集。"""
    x1, y1, x2, y2 = roi
    left, top, right, bottom = candidate.bbox
    u, v = (left + right) / 2, (top + bottom) / 2
    return x1 <= u < x2 and y1 <= v < y2 and (mask is None or bool(mask[int(v), int(u)]))


def _legacy_outline(candidate: HairCandidate) -> tuple[CoreMask, int]:
    """将旧候选外轮廓光栅化，作为重叠和覆盖比例的基准。"""
    contour = np.asarray(candidate.polygon, dtype=np.int32)
    x, y, width, height = cv2.boundingRect(contour)
    pixels = np.zeros((height, width), np.uint8)
    cv2.fillPoly(pixels, [contour - [x, y]], 255)
    return CoreMask((x, y, x + width, y + height), pixels.tobytes()), cv2.countNonZero(pixels)


def _overlap_pixels(first: CoreMask, second: CoreMask) -> int:
    """只在两个局部掩膜相交的区域统计重叠像素。"""
    x, y, x2, y2 = first.bbox
    left, top, right, bottom = second.bbox
    u0, v0, u1, v1 = max(x, left), max(y, top), min(x2, right), min(y2, bottom)
    if u0 >= u1 or v0 >= v1:
        return 0
    a = first.array()[v0 - y:v1 - y, u0 - x:u1 - x]
    b = second.array()[v0 - top:v1 - top, u0 - left:u1 - left]
    return cv2.countNonZero(cv2.bitwise_and(a, b))


def _reject_brown_debris(legacy: list[Observation], objects: tuple[ForeignObject, ...]) -> list[Observation]:
    """拒绝过原门槛但外轮廓至少一半被低长宽比棕块覆盖的候选。"""
    debris = [obj.core_mask for obj in objects if obj.kind == "brown" and not obj.is_hair
              and obj.aspect < 3 and obj.core_mask is not None]
    result = []
    for obs in legacy:
        candidate = obs.candidate
        if obs.reason is None and len(candidate.polygon) >= 3:
            nearby = [mask for mask in debris if boxes_intersect(candidate.bbox, mask.bbox)]
            if nearby:
                outline, area = _legacy_outline(candidate)
                if any(2 * _overlap_pixels(outline, mask) >= area for mask in nearby):
                    obs = replace(obs, reason="not_hair", status="rejected")
        result.append(obs)
    return result


def _merge_foreign(legacy: list[Observation], colored: list[Observation]) -> list[Observation]:
    """同视野内优先保留过门的旧候选，颜色法候选之间保留面积大的。"""
    def close(first: Observation, second: Observation) -> bool:
        return math.dist(first.target.xyz[:2], second.target.xyz[:2]) < 1

    accepted_legacy = [obs for obs in legacy if obs.status == "eligible"]
    retained = []
    for obs in sorted((obs for obs in colored if obs.status == "eligible"), key=lambda obs: -obs.area):
        if not any(close(obs, other) for other in accepted_legacy) and not any(close(obs, other) for other in retained):
            retained.append(obs)
    legacy = [obs for obs in legacy if obs.status == "eligible" or obs.reason == "not_hair"
              or not any(close(obs, other) for other in retained)]
    return legacy + retained + [obs for obs in colored if obs.reason is not None]


class VisionWorker(AsyncRequestWorker):
    """为每帧计算物理门、挑后结果和已尝试过滤，不阻塞行为树 tick。"""

    name = "vision"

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
        self.pick_accuracy = pick_accuracy if pick_accuracy is not None else {}
        self._shadow = ShadowJudge() if config is not None and config.exposure_gate.shadow_record else None
        settings = config.film_window if config is not None else None
        self._film_window = None
        if settings is not None and settings.enabled:
            if settings.layout_data is None:
                raise ValueError("启用菲林内框需要已校验的布局")
            self._film_window = FilmWindow(settings.layout_data, settings.margin_mm,
                                           settings.min_markers, settings.max_residual_px)
        self._film_calibration_token = object()

    def on_stop(self) -> None:
        """关停影子进程池，不等待在途判别。"""
        if self._shadow is not None:
            with self._calibration_lock:
                self._shadow.shutdown()

    def update_calibration(self, calibration: Calibration) -> None:
        with self._calibration_lock:
            self.calibration = calibration
            self._film_calibration_token = object()
            if isinstance(self.detector, HairDetector):
                self.detector.calibration = calibration
                self.detector.cache.clear()
                self.detector._logged_keys.clear()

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
        location = crop = window_event = None
        if (self._film_window is not None and isinstance(self.detector, HairDetector)
                and stage in ("coarse", "fine")):
            location, crop, window_event = self._prepare_film_window(payload["image"], pose, payload["cycle"])
        if isinstance(self.detector, HairDetector) and self.detector.calibration is not None:
            self.detector.config = self.detector.for_z(pose[2])
        image = payload["image"]
        result = {}
        foreign_scale = None
        foreign_config = self.config.foreign_detector if self.config is not None else None
        target = getattr(cycle, "current_target", lambda: None)() if stage == "fine" else None
        xyz = getattr(getattr(target, "target", None), "xyz", None)
        roi = None
        if stage == "fine" and isinstance(self.detector, HairDetector):
            if xyz is not None:
                roi = fine_roi_box(xyz, image.shape, pose, self.calibration, self._frame_scale(pose))
            # 原图半开框；为空时沿用原检测范围。
            result["fine_roi"] = {"bbox_px": roi, "relaxed": False}
        near = None
        if (xyz is not None and foreign_config is not None
                and getattr(getattr(target, "candidate", None), "source", None) == "foreign"):
            near = (xyz, foreign_config.pick.fine_radius_mm)
        if location is not None and foreign_config is not None and foreign_config.enabled and (
                stage == "coarse" or (stage == "fine" and foreign_config.pick.enabled)):
            foreign_scale = self._frame_scale(pose)
            self._add_foreign(result, image, location, pose, foreign_scale, roi=roi)
        pixels = self._detect_pixels(image, crop, location, roi)
        if self.config is None:
            targets = [ModuleTarget(p, pixel_to_module(p.u, p.v, pose, self.calibration)) for p in pixels]
            return postprocess(targets, self.radius, self.maximum)
        def ignored(p: Any) -> bool:
            """按候选包围盒中心屏蔽现场针区。"""
            if isinstance(p, HairCandidate):
                x1, y1, x2, y2 = p.bbox
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
            else:
                x, y = p.u, p.v
            return any(a <= x <= c and b <= y <= d for a, b, c, d in self.config.ignore_regions_px)

        ignored_count = sum(ignored(p) for p in pixels)
        pixels = [p for p in pixels if not ignored(p)]
        observations = [
            measure(p, pose, self.calibration, self.config.hair_detector)
            if isinstance(p, HairCandidate) else stub_observation(p, pose, self.calibration)
            for p in pixels
        ]
        path = payload.get("scan_path")
        scan = payload.get("scan")
        if stage == "coarse" and self.config.responsibility_zone and path and scan is not None:
            center = pixel_to_module(self.calibration.K[0, 2], self.calibration.K[1, 2], pose, self.calibration)
            centers = [(center[0] + p[0] - scan[0], center[1] + p[1] - scan[1]) for p in path]
            for observation in observations:
                if observation.status == "eligible" and not owns_target(observation.target.xyz[:2], center[:2], centers):
                    observation.status = "other_view"

        def color_observations(objects, *, fine: bool):
            """投影通过屏蔽区和内框检查的颜色法毛芯。"""
            return [
                measure(candidate, pose, self.calibration, self.config.hair_detector,
                        foreign_reason=foreign_pick_reason(obj, foreign_config.pick, self.config.hair_detector,
                                                          fine=fine))
                for obj in objects
                if (candidate := _foreign_candidate(obj, foreign_scale)) is not None
                and not ignored(candidate) and (stage == "fine" or candidate_in_window(candidate, location))
                and (roi is None or _center_in_roi(candidate, roi, crop.mask if crop is not None else None))
            ]

        if result.get("foreign") and foreign_config.pick.enabled:
            try:
                colored = color_observations(result["foreign"], fine=near is not None)
                legacy = _reject_brown_debris(observations, result["foreign"])
                observations = _merge_foreign(legacy, colored) if near is None else legacy + colored
            except Exception as exc:
                self._foreign_failure(result, exc)
        if stage in ("coarse", "fine"):
            cycle = payload["cycle"]
            enabled = getattr(cycle, "exposure_gate", False)
            gate_config = self.config.exposure_gate
            result["observations"] = observations
            if location is not None:
                result.update(film_window=window_event, film_window_outline=location)
            scale = None
            if enabled:
                scale = self._frame_scale(pose)
                image = crop.masked_image(payload["image"]) if crop is not None else payload["image"]
                gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                result["exposure_gate_event"] = exposure_gate.apply(observations, gray, scale, gate_config, enabled=True)

            def choose_fine(observations, near):
                """用本轮候选复核扎点，并保留物理门和已尝试的拒绝原因。"""
                by_candidate = {id(o.candidate): o for o in observations}
                covered_in_box = False
                hard_in_box = False
                rejected_in_box = set()

                def passes_gate(candidate):
                    nonlocal covered_in_box, hard_in_box
                    reason = by_candidate[id(candidate)].reason
                    covered_in_box |= reason == "covered"
                    hard_in_box |= reason == "hard"
                    if near is not None and reason is not None:
                        rejected_in_box.add(gate_reason_text(reason, candidate.source))
                    return reason is None

                def foreign_attempted(xyz):
                    if not cycle.is_attempted(xyz, foreign=True):
                        return False
                    if near is not None:
                        rejected_in_box.add("已尝试")
                    return True

                def attempted(candidate):
                    obs = by_candidate[id(candidate)]
                    if candidate.source == "foreign":
                        return foreign_attempted(obs.target.xyz)
                    return cycle.is_attempted(obs.identity)

                fine = select_fine_target(
                    payload["image"], [o.candidate for o in observations], pose, self.calibration,
                    box_half_mm=self.config.fine_box_half_mm,
                    is_attempted=attempted,
                    passes_gate=passes_gate,
                    cfg=self.detector.config if isinstance(self.detector, HairDetector) else self.config.hair_detector,
                    core_area=lambda c: by_candidate[id(c)].area,
                    near=near, foreign_attempted=foreign_attempted,
                    **({"film_mask": crop.mask} if crop is not None else {}),
                )
                if fine.status == "fine_rejected":
                    if near is not None and rejected_in_box:
                        fine = replace(fine, reason=f"{fine.reason}（{'、'.join(sorted(rejected_in_box))}）")
                    if enabled and covered_in_box:
                        fine = replace(fine, status="fine_covered")
                    elif enabled and hard_in_box:
                        fine = replace(fine, status="fine_hard")
                if location is not None and fine.status == "ok" and (
                    fine.pick_uv is None or not location.contains(fine.pick_uv)
                ):
                    fine = FineResult("fine_rejected", fine.candidate, box_candidate_count=fine.box_candidate_count,
                                      reason="精定位扎点位于菲林内框识别范围外")
                return fine

            if stage == "fine":
                fine = choose_fine(observations, near)
                if (roi is not None and fine.status != "ok"
                        and foreign_scale is not None and "foreign_error" not in result):
                    result["fine_roi"]["relaxed"] = True
                    retry = {}
                    self._add_foreign(retry, payload["image"], location, pose, foreign_scale,
                                      roi=roi, relaxed=True)
                    result["foreign_elapsed_ms"] += retry["foreign_elapsed_ms"]
                    if "foreign_error" in retry:
                        result["foreign_error"] = retry["foreign_error"]
                    else:
                        new_objects = tuple(obj for obj in retry["foreign"] if obj not in result["foreign"])
                        try:
                            extra = color_observations(new_objects, fine=True)
                        except Exception as exc:
                            self._foreign_failure(retry, exc)
                            result["foreign_error"] = retry["foreign_error"]
                        else:
                            if enabled:
                                _, decisions = exposure_gate.apply(extra, gray, scale, gate_config, enabled=True)
                                result["exposure_gate_event"][1].extend(decisions)
                            result["foreign"] += new_objects
                            observations.extend(extra)
                            if extra:
                                retry_near = (xyz, foreign_config.pick.fine_radius_mm)
                                retried = choose_fine(observations, retry_near)
                                if near is not None or retried.status == "ok":
                                    fine = retried
                result["fine_result"] = fine
            if not enabled and self._shadow is not None:
                scale = self._frame_scale(pose)
                image = crop.masked_image(payload["image"]) if crop is not None and observations else payload["image"]
                self._shadow.submit(observations, image, scale, gate_config, frame={
                    "capture_id": payload.get("capture_id"), "task_id": payload.get("task_id"),
                    "kind": stage, "view": getattr(cycle, "view_index", 0) + 1,
                })
            result["elapsed_ms"] = (time.perf_counter() - start) * 1000
            result["um_per_px"] = scale if scale is not None else foreign_scale
            if result["um_per_px"] is None:
                result["um_per_px"] = self._frame_scale(pose)
            return result
        result = None
        warnings = []
        path = payload.get("scan_path")
        scan = payload.get("scan")
        if self.config.responsibility_zone and path and scan is not None:
            center = pixel_to_module(self.calibration.K[0, 2], self.calibration.K[1, 2], pose, self.calibration)
            centers = [(center[0] + p[0] - scan[0], center[1] + p[1] - scan[1]) for p in path]
            for observation in observations:
                if observation.status == "eligible" and not owns_target(observation.target.xyz[:2], center[:2], centers):
                    observation.status = "other_view"
        eligible = sorted((o for o in observations if o.status == "eligible"), key=lambda o: o.area, reverse=True)
        return {
            "observations": observations, "eligible": eligible, "result": result, "warnings": warnings,
            "count": len(observations), "eligible_count": len(eligible),
            "rejections": dict(Counter(o.reason for o in observations if o.reason)),
            "ignored_count": ignored_count, "other_view_count": sum(o.status == "other_view" for o in observations),
            "failed_count": sum(o.status == "failed" for o in observations),
            "elapsed_ms": (time.perf_counter() - start) * 1000,
        }

    def _detect_pixels(self, image, crop, location, roi: BBox | None):
        """在原检测范围内裁出带分析边距的精拍图，并恢复候选坐标。"""
        if crop is not None and crop.image is None:
            return []
        patch, (left, top) = (image, (0, 0)) if crop is None else (crop.image, crop.offset)
        if roi is None and crop is None:
            return self.detector.detect(patch)
        if roi is not None:
            x1, y1, x2, y2 = roi
            if x1 >= x2 or y1 >= y2 or (crop is not None and not crop.mask[y1:y2, x1:x2].any()):
                return []
            # 保留暗线追踪、桥接、局部背景所需的框外像素。
            cfg = self.detector.config
            pad = math.ceil(max(cfg.trace_max_steps * cfg.trace_step, cfg.bridge_max_hop,
                                4 * cfg.line_blur_sigma, cfg.line_ext_px))
            stride = math.lcm(4, cfg.fiber_ds)
            x = max(0, (x1 - left - pad) // stride * stride)
            y = max(0, (y1 - top - pad) // stride * stride)
            patch = patch[y:y2 - top + pad, x:x2 - left + pad]
            left, top = left + x, top + y
        pixels = []
        for candidate in self.detector.detect(patch):
            original = restore_candidate(candidate, (left, top))
            if roi is not None and not _center_in_roi(original, roi, crop.mask if crop is not None else None):
                continue
            if location is None or candidate_in_window(original, location):
                pixels.append(original)
        return pixels

    def _add_foreign(self, result: dict[str, Any], image: np.ndarray, location: WindowLocation,
                     pose: tuple[float, float, float], um_per_px: float, *,
                     roi: BBox | None = None, relaxed: bool = False) -> None:
        """独立识别原图中的异物，并把整图框中心投影到工作平面。"""
        start = time.perf_counter()
        try:
            mask = np.zeros(image.shape[:2], np.uint8)
            if len(location.inset) >= 3:
                polygon = np.rint(location.inset).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [polygon], 1)
                mask = cv2.erode(mask, np.ones((INSET_EROSION_PX, INSET_EROSION_PX), np.uint8))
            projected = []
            options = {} if roi is None else {"roi": roi, "relaxed": relaxed}
            for obj in detect_foreign(image, mask, um_per_px, self.config.foreign_detector, **options):
                x1, y1, x2, y2 = obj.bbox
                xyz = pixel_to_module((x1 + x2) / 2, (y1 + y2) / 2, pose, self.calibration)
                projected.append(replace(obj, xyz=xyz))
            result["foreign"] = tuple(projected)
        except Exception as exc:
            self._foreign_failure(result, exc)
        result["foreign_elapsed_ms"] = (time.perf_counter() - start) * 1000

    @staticmethod
    def _foreign_failure(result: dict[str, Any], exc: Exception) -> None:
        """记录本帧异物处理故障，继续使用旧候选。"""
        logger.warning("异物处理失败：%s", exc, exc_info=True)
        result["foreign"] = ()
        result["foreign_error"] = str(exc) or type(exc).__name__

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
        messages.append(f"帧间四角最大差值：{pairs or '无可比较帧对'}")
        if problem:
            messages.append(problem)
        reason = "标定框联合位姿解算失败" if problem else "可用且一致的定位帧不足"
        return GuardError("FILM-WINDOW", reason + "；" + "；".join(messages), "标定框定位",
                          "检查料盘是否放好、标定框是否大面积被盖住或反光、照明是否打开。")

    def _prepare_film_window(self, image, pose, cycle):
        """在标定锁内用本帧标记或开盘位姿生成图像掩膜。"""
        start = time.perf_counter()
        plan = getattr(cycle, "film_plan", None)
        if plan is not None:
            self._require_film_calibration(plan.calibration_token)
        try:
            location = self._film_window.locate(image, pose, self.calibration, plan.pose if plan else None,
                                                self.config.film_window.tray_shift_mm)
        except WindowShift as exc:
            raise GuardError("FILM-WINDOW-SHIFT", f"料盘在挑取过程中移动：{exc}", "菲林内框定位",
                             "检查料盘是否松动，重新开盘定位标定框。") from exc
        except WindowError as exc:
            raise GuardError("FILM-WINDOW", str(exc), "菲林内框定位",
                             "检查料盘是否放好、菲林是否被遮挡或反光、照明是否打开。") from exc
        crop = crop_window(image, location)
        event = {"source": location.source, "markers": location.markers, "residual_px": location.residual_px,
                 "shift_mm": location.shift_mm,
                 "area_ratio": crop.area_ratio, "elapsed_ms": (time.perf_counter() - start) * 1000}
        return location, crop, event

    def _frame_scale(self, pose):
        if isinstance(self.detector, HairDetector):
            return self.detector.config.um_per_px
        return scale_um_per_px(self.calibration, self.calibration.plane_z, pose[2])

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
