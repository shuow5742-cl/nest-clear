"""大毛模式，沿用 7939591 的识别、物理门和精定位。"""
from dataclasses import replace
from functools import partial

from nest_clear.config import VisionConfig
from ..hair import HairCandidate
from ..hair_integration import measure
from .big_fine import select_fine_target
from .big_foreign import INSET_EROSION_PX, detect_foreign
from .frame import HairFrame, detect_legacy, enforce_window, project_foreign, stub_observation


class BigHairMode:
    def __init__(self, config: VisionConfig):
        self.hair = config.hair_detector
        self.foreign = config.big_foreign_detector
        self.fine_box_half_mm = config.fine_box_half_mm

    def _observations(self, frame: HairFrame):
        return [
            measure(pixel, frame.pose, frame.calibration, self.hair)
            if isinstance(pixel, HairCandidate) else stub_observation(pixel, frame.pose, frame.calibration)
            for pixel in detect_legacy(frame) if not frame.ignored(pixel)
        ]

    def coarse(self, frame: HairFrame) -> dict:
        observations = self._observations(frame)
        frame.assign_responsibility(observations)
        result = {"observations": observations}
        frame.apply_exposure(observations, result)
        if frame.location is not None and self.foreign.enabled:
            project_foreign(frame, result, partial(detect_foreign, config=self.foreign), INSET_EROSION_PX)
        return result

    def fine(self, frame: HairFrame) -> dict:
        observations = self._observations(frame)
        result = {"observations": observations, "fine_box_half_mm": self.fine_box_half_mm,
                  "foreign_display": frame.location is not None and self.foreign.enabled}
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
