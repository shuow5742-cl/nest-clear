"""正常挑毛策略的帧输入及共用图像操作。"""
from collections.abc import Callable
from dataclasses import dataclass, replace
import logging
import time
from typing import Any, Protocol

import cv2
import numpy as np

from ..detector import ModuleTarget, PixelTarget
from ..film_window import WindowCrop, WindowLocation, candidate_in_window, restore_candidate
from ..fine import FineResult
from ..geometry import Calibration, pixel_to_module
from ..hair import HairCandidate, HairDetectConfig
from ..hair_integration import Observation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HairFrame:
    image: np.ndarray
    pose: tuple[float, float, float]
    calibration: Calibration
    crop: WindowCrop | None
    location: WindowLocation | None
    detect: Callable[[np.ndarray], list[HairCandidate | PixelTarget]]
    scaled_config: HairDetectConfig | None
    scale: Callable[[], float]
    ignored: Callable[[HairCandidate | PixelTarget], bool]
    assign_responsibility: Callable[[list[Observation]], None]
    apply_exposure: Callable[[list[Observation], dict], None]
    cycle: Any
    detect_roi: Callable[[np.ndarray, tuple[int, int, int, int]], list[HairCandidate]] | None = None


class HairMode(Protocol):
    def coarse(self, frame: HairFrame) -> dict: ...
    def fine(self, frame: HairFrame) -> dict: ...


def detect_legacy(frame: HairFrame, *, in_window=candidate_in_window):
    """使用整帧内框检测，恢复原图像素坐标。"""
    if frame.crop is None:
        return frame.detect(frame.image)
    source = frame.crop.gray if frame.crop.gray is not None else frame.crop.image
    if source is None:
        return []
    return [original for candidate in frame.detect(source)
            if in_window(original := restore_candidate(candidate, frame.crop.offset), frame.location)]


def project_foreign(frame: HairFrame, result: dict, detect, erosion_px: int) -> None:
    """在缩边区域内识别异物，并投影框中心供界面显示。"""
    start = time.perf_counter()
    try:
        mask = np.zeros(frame.image.shape[:2], np.uint8)
        if len(frame.location.inset) >= 3:
            polygon = np.rint(frame.location.inset).astype(np.int32)
            cv2.fillPoly(mask, [polygon], 1)
            mask = cv2.erode(mask, np.ones((erosion_px, erosion_px), np.uint8))
        projected = []
        for obj in detect(frame.image, mask, frame.scale()):
            x1, y1, x2, y2 = obj.bbox
            xyz = pixel_to_module((x1 + x2) / 2, (y1 + y2) / 2, frame.pose, frame.calibration)
            projected.append(replace(obj, xyz=xyz))
        result["foreign"] = tuple(projected)
    except Exception as exc:
        foreign_failure(result, exc)
    result["foreign_elapsed_ms"] = (time.perf_counter() - start) * 1000


def foreign_failure(result: dict, exc: Exception) -> None:
    logger.warning("异物处理失败：%s", exc, exc_info=True)
    result["foreign"] = ()
    result["foreign_error"] = str(exc) or type(exc).__name__


def enforce_window(frame: HairFrame, fine: FineResult) -> FineResult:
    if frame.location is not None and fine.status == "ok" and (
        fine.pick_uv is None or not frame.location.contains(fine.pick_uv)
    ):
        return FineResult("fine_rejected", fine.candidate, box_candidate_count=fine.box_candidate_count,
                          reason="精定位扎点位于菲林内框识别范围外",
                          prior_diagnostics=fine.prior_diagnostics)
    return fine


def stub_observation(pixel: PixelTarget, pose: tuple[float, float, float], calibration: Calibration) -> Observation:
    """将测试用像素目标适配为观察结果；分数作为排序键，不应用物理门。"""
    xyz = pixel_to_module(pixel.u, pixel.v, pose, calibration)
    candidate = HairCandidate(
        (pixel.u, pixel.v), None, (), (pixel.u - 2, pixel.v - 2, pixel.u + 2, pixel.v + 2),
        (pixel.u, pixel.v), 0, 0, None, None, "stub", "stub",
    )
    return Observation(ModuleTarget(pixel, xyz), xyz, candidate, 0, pixel.score, None)
