"""小毛识别、尺寸门、颜色法复认和宽松补检。"""
from dataclasses import replace
import math

import cv2
import numpy as np

from nest_clear.config import VisionConfig
from ..film_window import candidate_in_window, restore_candidate
from ..fine import fine_roi_box, select_fine_target
from ..foreign import BBox, INSET_EROSION_PX, ForeignObject, detect_foreign, foreign_pick_reason
from ..hair import HairCandidate
from ..hair.steps import CoreMask
from ..hair_integration import Observation, boxes_intersect, gate_reason_text, measure
from .frame import HairFrame, detect_legacy, enforce_window, project_foreign, foreign_failure, stub_observation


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


def _detect_in_roi(frame: HairFrame, roi: BBox):
    """在原检测范围内裁出带分析边距的精拍图，并恢复候选坐标。"""
    image, crop, location = frame.image, frame.crop, frame.location
    if crop is not None and crop.image is None:
        return []
    patch, (left, top) = (image, (0, 0)) if crop is None else (crop.image, crop.offset)
    x1, y1, x2, y2 = roi
    if x1 >= x2 or y1 >= y2 or (crop is not None and not crop.mask[y1:y2, x1:x2].any()):
        return []
    # 保留暗线追踪、桥接、局部背景所需的框外像素。
    cfg = frame.scaled_config
    pad = math.ceil(max(cfg.trace_max_steps * cfg.trace_step, cfg.bridge_max_hop,
                        4 * cfg.line_blur_sigma, cfg.line_ext_px))
    stride = math.lcm(4, cfg.fiber_ds)
    x = max(0, (x1 - left - pad) // stride * stride)
    y = max(0, (y1 - top - pad) // stride * stride)
    patch = patch[y:y2 - top + pad, x:x2 - left + pad]
    left, top = left + x, top + y
    pixels = []
    for candidate in frame.detect(patch):
        original = restore_candidate(candidate, (left, top))
        if not _center_in_roi(original, roi, crop.mask if crop is not None else None):
            continue
        if location is None or candidate_in_window(original, location):
            pixels.append(original)
    return pixels


class SmallHairMode:
    def __init__(self, config: VisionConfig):
        self.hair = config.small_hair_settings.hair_detector
        self.fine_box_half_mm = config.small_hair_settings.fine_box_half_mm
        self.foreign = config.foreign_detector

    def coarse(self, frame: HairFrame) -> dict:
        return self._process(frame, fine=False)

    def fine(self, frame: HairFrame) -> dict:
        return self._process(frame, fine=True)

    def _process(self, frame: HairFrame, *, fine: bool) -> dict:
        result = {}
        roi = near = xyz = None
        if fine:
            result.update(fine_box_half_mm=self.fine_box_half_mm,
                          foreign_display=frame.location is not None and self.foreign.enabled)
            target = getattr(frame.cycle, "current_target", lambda: None)()
            xyz = getattr(getattr(target, "target", None), "xyz", None)
            if frame.scaled_config is not None:
                if xyz is not None:
                    roi = fine_roi_box(xyz, frame.image.shape, frame.pose, frame.calibration, frame.scale())
                result["fine_roi"] = {"bbox_px": roi, "relaxed": False}
            if xyz is not None and getattr(getattr(target, "candidate", None), "source", None) == "foreign":
                near = (xyz, self.foreign.pick.fine_radius_mm)
        if frame.location is not None and self.foreign.enabled and (not fine or self.foreign.pick.enabled):
            self._detect_foreign(frame, result, roi)
        pixels = detect_legacy(frame) if roi is None else _detect_in_roi(frame, roi)
        observations = [
            measure(pixel, frame.pose, frame.calibration, self.hair)
            if isinstance(pixel, HairCandidate) else stub_observation(pixel, frame.pose, frame.calibration)
            for pixel in pixels if not frame.ignored(pixel)
        ]
        if not fine:
            frame.assign_responsibility(observations)
        if result.get("foreign") and self.foreign.pick.enabled:
            try:
                colored = self._color_observations(frame, result["foreign"], roi, fine=fine, near=near)
                legacy = _reject_brown_debris(observations, result["foreign"])
                observations = _merge_foreign(legacy, colored) if near is None else legacy + colored
            except Exception as exc:
                foreign_failure(result, exc)
        result["observations"] = observations
        frame.apply_exposure(observations, result)
        if fine:
            selected = self._choose_fine(frame, observations, near)
            if roi is not None and selected.status != "ok" and "foreign" in result and "foreign_error" not in result:
                retried = self._retry(frame, result, roi, xyz)
                if retried is not None and (near is not None or retried.status == "ok"):
                    selected = retried
            result["fine_result"] = selected
        return result

    def _detect_foreign(self, frame, result, roi, *, relaxed=False):
        options = {} if roi is None else {"roi": roi, "relaxed": relaxed}

        def detect(image, mask, scale):
            return detect_foreign(image, mask, scale, self.foreign, **options)

        project_foreign(frame, result, detect, INSET_EROSION_PX)

    def _color_observations(self, frame, objects, roi, *, fine, near):
        """投影通过屏蔽区和内框检查的颜色法毛芯。"""
        scale = frame.scale()
        mask = frame.crop.mask if frame.crop is not None else None
        return [
            measure(candidate, frame.pose, frame.calibration, self.hair,
                    foreign_reason=foreign_pick_reason(obj, self.foreign.pick, self.hair, fine=near is not None))
            for obj in objects
            if (candidate := _foreign_candidate(obj, scale)) is not None
            and not frame.ignored(candidate) and (fine or candidate_in_window(candidate, frame.location))
            and (roi is None or _center_in_roi(candidate, roi, mask))
        ]

    def _retry(self, frame, result, roi, xyz):
        result["fine_roi"]["relaxed"] = True
        retry = {}
        self._detect_foreign(frame, retry, roi, relaxed=True)
        result["foreign_elapsed_ms"] += retry["foreign_elapsed_ms"]
        if "foreign_error" in retry:
            result["foreign_error"] = retry["foreign_error"]
            return None
        new_objects = tuple(obj for obj in retry["foreign"] if obj not in result["foreign"])
        near = (xyz, self.foreign.pick.fine_radius_mm)
        try:
            extra = self._color_observations(frame, new_objects, roi, fine=True, near=near)
        except Exception as exc:
            foreign_failure(retry, exc)
            result["foreign_error"] = retry["foreign_error"]
            return None
        frame.apply_exposure(extra, result)
        result["foreign"] += new_objects
        observations = result["observations"]
        observations.extend(extra)
        return self._choose_fine(frame, observations, near) if extra else None

    def _choose_fine(self, frame, observations, near):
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
            if not frame.cycle.is_attempted(xyz, foreign=True):
                return False
            if near is not None:
                rejected_in_box.add("已尝试")
            return True

        def attempted(candidate):
            obs = by_candidate[id(candidate)]
            if candidate.source == "foreign":
                return foreign_attempted(obs.target.xyz)
            return frame.cycle.is_attempted(obs.identity)

        fine = select_fine_target(
            frame.image, [o.candidate for o in observations], frame.pose, frame.calibration,
            box_half_mm=self.fine_box_half_mm, is_attempted=attempted, passes_gate=passes_gate,
            cfg=frame.scaled_config or self.hair, core_area=lambda c: by_candidate[id(c)].area,
            near=near, foreign_attempted=foreign_attempted,
            film_mask=frame.crop.mask if frame.crop is not None else None,
        )
        if fine.status == "fine_rejected":
            if near is not None and rejected_in_box:
                fine = replace(fine, reason=f"{fine.reason}（{'、'.join(sorted(rejected_in_box))}）")
            if getattr(frame.cycle, "exposure_gate", False):
                if covered_in_box:
                    fine = replace(fine, status="fine_covered")
                elif hard_in_box:
                    fine = replace(fine, status="fine_hard")
        return enforce_window(frame, fine)
