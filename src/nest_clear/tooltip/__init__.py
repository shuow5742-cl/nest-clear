"""导出双相机针尖标定的求解、检测和基准文件接口。"""

from .core import (
    CAMERA_DRIFT_WARN_PX,
    LARGE_CAMERA_DRIFT_WARNING,
    MISSING_REF_CONE_WARNING,
    ViewCalib,
    ToolTipBaseline,
    JacobianFit,
    CorrectionResult,
    CompensationResult,
    apply_camera_drift,
    fit_view_jacobian,
    solve_correction,
    is_aligned,
    check_quality,
    QualityResult,
    compute_compensation,
)
from .schema import ToolCalSchemaError, load_baseline, save_baseline
from .detector import TipDetector, TipDetection, SilhouetteTipDetector

__all__ = [
    "CAMERA_DRIFT_WARN_PX",
    "LARGE_CAMERA_DRIFT_WARNING",
    "MISSING_REF_CONE_WARNING",
    "ViewCalib",
    "ToolTipBaseline",
    "JacobianFit",
    "CorrectionResult",
    "CompensationResult",
    "apply_camera_drift",
    "fit_view_jacobian",
    "solve_correction",
    "is_aligned",
    "compute_compensation",
    "check_quality",
    "QualityResult",
    "ToolCalSchemaError",
    "load_baseline",
    "save_baseline",
    "TipDetector",
    "TipDetection",
    "SilhouetteTipDetector",
]
