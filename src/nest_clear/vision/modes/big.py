"""大毛粗拍、物理门和精定位。"""
from dataclasses import replace
from functools import partial

from nest_clear.config import VisionConfig
from ..film_window import candidate_in_window, restore_candidate
from ..hair import HairCandidate
from ..hair_integration import measure
from .big_fine import roi_bounds, select_fine_target
from .big_foreign import INSET_EROSION_PX, detect_foreign
from .big_review import contour_in_window, review_candidate
from .frame import HairFrame, detect_legacy, enforce_window, project_foreign, stub_observation


class BigHairMode:
    def __init__(self, config: VisionConfig):
        self.hair = config.big_hair_detector
        self.review = config.big_review
        self.in_window = contour_in_window if self.review.enabled else candidate_in_window
        self.foreign = config.big_foreign_detector
        self.fine_box_half_mm = config.fine_box_half_mm
        self.fine_roi_mm = config.big_fine_roi_mm

    def _observations(self, frame: HairFrame, pixels):
        observations = [
            measure(pixel, frame.pose, frame.calibration, self.hair)
            if isinstance(pixel, HairCandidate) else stub_observation(pixel, frame.pose, frame.calibration)
            for pixel in pixels if not frame.ignored(pixel)
        ]
        if self.review.enabled:
            scale_um_per_px = frame.scale()
            film_mask = frame.crop.mask if frame.crop is not None else None
            for observation in observations:
                if observation.reason is not None or observation.candidate.source == "stub":
                    continue
                reason = review_candidate(
                    frame.image,
                    observation.candidate,
                    scale_um_per_px,
                    self.review,
                    film_mask=film_mask,
                )
                if reason is not None:
                    observation.reason = reason
                    observation.status = "rejected"
        return observations

    def _detect(self, frame: HairFrame):
        if self.review.enabled:
            return detect_legacy(frame, in_window=self.in_window)
        return detect_legacy(frame)

    def coarse(self, frame: HairFrame) -> dict:
        observations = self._observations(frame, self._detect(frame))
        frame.assign_responsibility(observations)
        result = {"observations": observations}
        frame.apply_exposure(observations, result)
        if frame.location is not None and self.foreign.enabled:
            project_foreign(frame, result, partial(detect_foreign, config=self.foreign), INSET_EROSION_PX)
        return result

    def fine(self, frame: HairFrame) -> dict:
        roi = None
        if frame.detect_roi is not None and self.fine_roi_mm and self.fine_roi_mm >= self.fine_box_half_mm:
            roi = roi_bounds(frame.image.shape, frame.pose, frame.calibration, self.fine_roi_mm)
        if roi is None:
            pixels = self._detect(frame)
        elif frame.crop is None:
            pixels = frame.detect_roi(frame.image, roi)
        elif frame.crop.image is None:
            pixels = []
        else:
            x, y = frame.crop.offset
            height, width = frame.crop.image.shape[:2]
            x0, y0, x1, y1 = roi
            local = (max(0, x0 - x), max(0, y0 - y), min(width, x1 - x), min(height, y1 - y))
            pixels = [original for candidate in frame.detect_roi(frame.crop.image, local)
                      if self.in_window(original := restore_candidate(candidate, frame.crop.offset), frame.location)]
        observations = self._observations(frame, pixels)
        result = {"observations": observations, "fine_box_half_mm": self.fine_box_half_mm,
                  "foreign_display": frame.location is not None and self.foreign.enabled}
        if roi is not None and roi != (0, 0, frame.image.shape[1], frame.image.shape[0]):
            result["fine_roi"] = {"bbox_px": roi, "relaxed": False}
        frame.apply_exposure(observations, result)
        by_candidate = {id(obs.candidate): obs for obs in observations}
        covered_in_box = False
        hard_in_box = False

        def passes_gate(candidate):
            nonlocal covered_in_box, hard_in_box
            reason = by_candidate[id(candidate)].reason
            covered_in_box |= reason == "covered"
            hard_in_box |= reason == "hard"
            return reason is None

        enabled = getattr(frame.cycle, "exposure_gate", False)
        fine = select_fine_target(
            frame.image, [obs.candidate for obs in observations], frame.pose, frame.calibration,
            box_half_mm=self.fine_box_half_mm,
            is_attempted=lambda candidate: frame.cycle.is_attempted(by_candidate[id(candidate)].identity),
            passes_gate=passes_gate if enabled else lambda candidate: by_candidate[id(candidate)].reason is None,
            cfg=frame.scaled_config or self.hair,
            film_mask=frame.crop.mask if frame.crop is not None else None,
        )
        if fine.status == "fine_rejected":
            if covered_in_box:
                fine = replace(fine, status="fine_covered")
            elif hard_in_box:
                fine = replace(fine, status="fine_hard")
        result["fine_result"] = enforce_window(frame, fine)
        return result
