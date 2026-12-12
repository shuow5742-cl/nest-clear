"""小毛粗拍、精拍复认与颜色法放宽补检。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math

import numpy as np

from nest_clear.config import VisionConfig
from ..film_window import candidate_in_window, restore_candidate
from ..fine import fine_roi_box, select_fine_target
from ..foreign import BBox, INSET_EROSION_PX, detect_foreign
from ..hair import HairCandidate
from ..hair_integration import gate_reason_text, observation_rank
from ..small_objects import clipped_pick, measured_mask, observe, outline_mask
from .frame import HairFrame, detect_legacy, enforce_window, project_foreign, stub_observation


def _center_in_roi(candidate: HairCandidate, roi: BBox, mask: np.ndarray | None) -> bool:
    """检查整图候选中心是否落在精拍框与内框掩膜的交集。"""
    x1, y1, x2, y2 = roi
    left, top, right, bottom = candidate.bbox
    u, v = (left + right) / 2, (top + bottom) / 2
    return x1 <= u < x2 and y1 <= v < y2 and (mask is None or bool(mask[int(v), int(u)]))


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
        if not isinstance(candidate, HairCandidate):
            continue
        original = restore_candidate(candidate, (left, top))
        if not _center_in_roi(original, roi, crop.mask if crop is not None else None):
            continue
        if location is None or candidate_in_window(original, location):
            pixels.append(original)
    return pixels


class SmallHairMode:
    def __init__(self, config: VisionConfig):
        settings = config.small_hair_settings
        self.hair = settings.hair_detector
        self.objects = settings.objects
        self.fine_objects = replace(settings.objects, classifier_enabled=False)
        self.fine_box_half_mm = settings.fine_box_half_mm
        self.foreign = config.foreign_detector
        self.ignored_regions = config.ignore_regions_px
        self._executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="small-hair-foreign")
                          if settings.parallel_detect and self.foreign.enabled else None)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()

    def coarse(self, frame: HairFrame) -> dict:
        return self._process(frame, fine=False)

    def fine(self, frame: HairFrame) -> dict:
        return self._process(frame, fine=True)

    def _process(self, frame: HairFrame, *, fine: bool) -> dict:
        result = {}
        roi = near = None
        if fine:
            result.update(fine_box_half_mm=self.fine_box_half_mm,
                          foreign_display=frame.location is not None and self.foreign.enabled)
            target = getattr(frame.cycle, 'current_target', lambda: None)()
            if frame.scaled_config is not None:
                if target is not None:
                    xyz = target.target.xyz
                    roi = fine_roi_box(xyz, frame.image.shape, frame.pose, frame.calibration, frame.scale())
                    near = (xyz, self.foreign.pick.fine_radius_mm)
                result['fine_roi'] = {'bbox_px': roi, 'relaxed': False}
        pixels = self._detect_pixels(frame, result, roi, fine=fine)
        candidates, stubs = self._legacy_masks(frame, pixels)
        colors = result.get('foreign', ())
        allowed = self._allowed(frame)
        observations = self._observe(frame, candidates, colors, stubs, allowed, roi, fine=fine, near=near)
        if not fine:
            frame.assign_responsibility(observations)
        frame.apply_exposure(observations, result)
        if fine:
            selected = self._choose_fine(frame, observations, near)
            if roi is not None and selected.status != 'ok' and 'foreign' in result and 'foreign_error' not in result:
                observations, selected = self._retry(frame, result, roi, near, candidates, stubs, allowed,
                                                     observations, selected)
            result['fine_result'] = selected
        if 'foreign' in result and self.foreign.pick.enabled:
            # 已纳入 observation 的颜色候选由统一对象画框，事件仍保留原始颜色法诊断。
            result['foreign_detections'] = result['foreign']
            result['foreign'] = tuple(obj for obj in result['foreign'] if obj.kind == 'blue')
        result['observations'] = observations
        return result

    def _detect_pixels(self, frame, result, roi, *, fine):
        future = None
        if frame.location is not None and self.foreign.enabled and (not fine or self.foreign.pick.enabled):
            if self._executor is None:
                self._detect_foreign(frame, result, roi)
            else:
                colors = {}
                future = self._executor.submit(self._detect_foreign, frame, colors, roi)
        try:
            pixels = detect_legacy(frame) if roi is None else _detect_in_roi(frame, roi)
        finally:
            # 旧线检测失败时也等待颜色法退出，避免在帧处理结束后继续访问图像。
            if future is not None:
                future.result()
                result.update(colors)
        return pixels

    @staticmethod
    def _legacy_masks(frame, pixels):
        candidates, stubs = [], []
        for pixel in pixels:
            if frame.ignored(pixel):
                continue
            if not isinstance(pixel, HairCandidate):
                stubs.append(stub_observation(pixel, frame.pose, frame.calibration))
            elif (mask := outline_mask(pixel.polygon, frame.image.shape)) is not None:
                candidates.append((mask, False))
        return candidates, stubs

    def _allowed(self, frame):
        mask = frame.crop.mask if frame.crop is not None else None
        if not self.ignored_regions:
            return mask
        mask = np.ones(frame.image.shape[:2], np.uint8) if mask is None else mask.copy()
        for left, top, right, bottom in self.ignored_regions:
            mask[max(0, math.ceil(top)):max(0, math.floor(bottom) + 1),
                 max(0, math.ceil(left)):max(0, math.floor(right) + 1)] = 0
        return mask

    def _color_masks(self, frame, objects, roi, *, fine):
        if not self.foreign.pick.enabled:
            return
        film = frame.crop.mask if frame.crop is not None else None
        for obj in objects:
            if obj.kind == 'blue':
                continue
            mask = (measured_mask(obj.core_mask) if obj.core_mask is not None
                    else outline_mask(obj.contour, frame.image.shape))
            if mask is None:
                continue
            x, y, right, bottom = mask.box
            anchor = (x + right) / 2, (y + bottom) / 2
            candidate = HairCandidate(obj.pick_uv or anchor, None, obj.contour, mask.box, anchor,
                                      0, 0, None, None, None, 'foreign')
            if not frame.ignored(candidate) and (fine or candidate_in_window(candidate, frame.location)) and (
                    roi is None or _center_in_roi(candidate, roi, film)):
                yield mask, True

    def _observe(self, frame, candidates, colors, stubs, allowed, roi, *, fine, near):
        masks = [*candidates, *self._color_masks(frame, colors, roi, fine=fine)]
        objects = self.fine_objects if fine else self.objects
        return sorted(stubs + observe(frame.image, masks, allowed, frame.scale() / 1000, objects, self.hair,
                                      frame.pose, frame.calibration, near=near), key=observation_rank, reverse=True)

    def _detect_foreign(self, frame, result, roi, *, relaxed=False):
        options = {} if roi is None else {'roi': roi, 'relaxed': relaxed}

        def detect(image, mask, scale):
            return detect_foreign(image, mask, scale, self.foreign, **options)

        project_foreign(frame, result, detect, INSET_EROSION_PX)

    def _retry(self, frame, result, roi, near, candidates, stubs, allowed, observations, selected):
        result['fine_roi']['relaxed'] = True
        retry = {}
        self._detect_foreign(frame, retry, roi, relaxed=True)
        result['foreign_elapsed_ms'] += retry['foreign_elapsed_ms']
        if 'foreign_error' in retry:
            result['foreign_error'] = retry['foreign_error']
            return observations, selected
        new_objects = tuple(obj for obj in retry['foreign'] if obj not in result['foreign'])
        if not new_objects:
            return observations, selected
        result['foreign'] += new_objects
        # 放宽得到的新片段可能与首轮对象相接，须重新归并才能判断跨度。
        observations = self._observe(frame, candidates, result['foreign'], stubs, allowed, roi, fine=True, near=near)
        result.pop('exposure_gate_event', None)
        frame.apply_exposure(observations, result)
        return observations, self._choose_fine(frame, observations, near)

    def _choose_fine(self, frame, observations, near):
        """先比较粗拍点到掩膜的距离，再比较吸光值，同距同深时选扎点更近者。"""
        by_candidate = {id(o.candidate): o for o in observations}
        rejected = set()

        def passes_gate(candidate):
            reason = by_candidate[id(candidate)].reason
            if reason is not None:
                rejected.add(reason)
            return reason is None

        def attempted(candidate):
            if frame.cycle.is_attempted(by_candidate[id(candidate)].identity):
                rejected.add('attempted')
                return True
            return False

        fine = select_fine_target(
            frame.image, [o.candidate for o in observations], frame.pose, frame.calibration,
            box_half_mm=self.fine_box_half_mm, is_attempted=attempted, passes_gate=passes_gate,
            cfg=frame.scaled_config or self.hair, core_area=lambda c: observation_rank(by_candidate[id(c)]),
            near=near, core_depth=lambda c: c.depth, core_pick=clipped_pick,
            film_mask=frame.crop.mask if frame.crop is not None else None,
        )
        if fine.status == 'fine_rejected':
            if near is not None and rejected:
                reasons = {'已尝试' if r == 'attempted' else gate_reason_text(r, '') for r in rejected}
                fine = replace(fine, reason=f"{fine.reason}（{'、'.join(sorted(reasons))}）")
            if getattr(frame.cycle, 'exposure_gate', False):
                if 'covered' in rejected:
                    fine = replace(fine, status='fine_covered')
                elif 'hard' in rejected:
                    fine = replace(fine, status='fine_hard')
        return enforce_window(frame, fine)
