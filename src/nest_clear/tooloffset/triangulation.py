"""主相机多视角视线最小二乘三角定位与下一视角规划。"""
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from nest_clear.vision.geometry import Calibration, pixel_to_module


@dataclass(frozen=True)
class TriangulationConfig:
    """三角定位配置参数。"""

    frames_per_shot: int = 8
    frame_std_max_px: float = 2.0
    min_views: int = 4
    max_views: int = 6
    max_ray_residual_mm: float = 0.08
    xy_loo_tol_mm: float = 0.08
    min_baseline_ratio: float = 0.15
    approx_tip_z_mm: float | None = None
    center_margin_frac: float = 0.10
    position_tolerance_mm: float = 0.1


@dataclass
class TriangulationView:
    """单个视角的拍照坐标、亚像素检测结果与三维视线。"""

    index: int
    pose: tuple[float, float, float]
    uv: tuple[float, float]
    origin: tuple[float, float, float]
    ray: tuple[float, float, float]
    frame_std_uv: tuple[float, float]
    quality: float
    raw_path: str | None = None
    overlay_path: str | None = None


@dataclass
class TriangulationResult:
    """三角定位求解结果与几何质量诊断。"""

    tip_xyz_mm: tuple[float, float, float]
    target_xy_mm: tuple[float, float]
    ray_residuals_mm: list[float]
    max_residual_mm: float
    rms_residual_mm: float
    reproj_errors_px: list[float]
    max_angle_rad: float
    max_baseline_ratio: float
    depths_mm: list[float]
    ok: bool
    reason: str = ""
    xy_loo_max_mm: float | None = None
    xy_loo_deltas_mm: dict[int, tuple[float, float]] | None = None
    xy_stable: bool | None = None


def ray_from_pixel(u: float, v: float, pose: tuple[float, float, float], calibration: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """根据 camera.yaml 内外参与拍照 PLC 坐标计算模组系下相机光心与单位视线向量。"""
    xy = cv2.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float64), calibration.K, calibration.distortion)[0, 0]
    ray = np.asarray(calibration.rotation, dtype=float) @ np.array([xy[0], xy[1], 1.0], dtype=float)
    norm = float(np.linalg.norm(ray))
    if norm < 1e-12 or not np.isfinite(norm):
        raise ValueError("相机视线向量退化")
    origin = np.asarray(pose, dtype=float) + np.asarray(calibration.translation, dtype=float)
    return origin, ray / norm


def project_point(xyz: np.ndarray | tuple[float, float, float], pose: tuple[float, float, float], calibration: Calibration) -> tuple[float, float] | None:
    """将模组系三维点投影回主相机像素坐标；点在相机后方时返回 None。"""
    origin = np.asarray(pose, dtype=float) + np.asarray(calibration.translation, dtype=float)
    pc = (np.asarray(xyz, dtype=float) - origin) @ np.asarray(calibration.rotation, dtype=float)
    if not np.isfinite(pc).all() or pc[2] <= 1e-6:
        return None
    uv, _ = cv2.projectPoints(pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), calibration.K, calibration.distortion)
    u, v = float(uv[0, 0, 0]), float(uv[0, 0, 1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (u, v)


def target_xy_from_tip(tip_xyz: tuple[float, float, float] | np.ndarray) -> tuple[float, float]:
    """将三角定位得到的标定尖三维模组坐标换算为与生产 calculate_pick_coords 一致的目标机台 XY。

    说明：
    生产视觉 `pixel_to_module(u, v, pose, cal)` 使用光心 `origin = pose + cal.translation`
    和视线 `ray = cal.rotation @ [x_n, y_n, 1]` 与工作平面求交，返回目标在 `camera.yaml`
    模组坐标系下的三维坐标 `(X, Y, Z)`；`calculate_pick_coords` 再用 `target[:2] + offset[:2]`
    下发工具坐标（已包含相机倾斜 0.6° 与畸变在射线求交中的影响）。
    由于三角定位直接在同一 `camera.yaml` 模组坐标系中求交得到标定尖三维坐标 `(X_t, Y_t, Z_t)`，
    其与在标定尖所在高度 `Z_t` 平面调用 `pixel_to_module` 的结果一致，因此目标机台 XY 即 `(X_t, Y_t)`。
    """
    return float(tip_xyz[0]), float(tip_xyz[1])


def verify_target_xy_consistency(tip_xyz: tuple[float, float, float], pose: tuple[float, float, float], uv: tuple[float, float], calibration: Calibration) -> float:
    """用标定尖高度处的水平工作面验证 pixel_to_module 与 target_xy_from_tip 的一致性（返回偏差 mm）。"""
    at_tip = replace(
        calibration,
        plane_z=float(tip_xyz[2]),
        plane_point=np.array([0.0, 0.0, float(tip_xyz[2])], dtype=float),
        plane_normal=np.array([0.0, 0.0, 1.0], dtype=float),
    )
    projected = pixel_to_module(uv[0], uv[1], pose, at_tip)
    target = target_xy_from_tip(tip_xyz)
    return float(math.hypot(projected[0] - target[0], projected[1] - target[1]))


def triangulate_rays(views: list[TriangulationView], calibration: Calibration, *,
                     max_residual_mm: float = 0.02, min_baseline_ratio: float = 0.15) -> TriangulationResult:
    """多视角视线最小二乘交点求解并执行重投影优化与质量门限检查。"""
    if len(views) < 2:
        raise ValueError("三角定位至少需要两个视角")
    A = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)
    origins = []
    rays = []
    for view in views:
        o = np.asarray(view.origin, dtype=float)
        d = np.asarray(view.ray, dtype=float)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
        origins.append(o)
        rays.append(d)
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("视线近似平行，三角定位矩阵降秩")
    x_init = np.linalg.solve(A, b)
    if not np.isfinite(x_init).all():
        raise ValueError("三角定位初始解非有限数")

    # 在三维射线初值上做重投影误差非线性最小二乘精化，使像素噪声下达到最大似然估计
    def reproj_residual(xyz: np.ndarray) -> np.ndarray:
        errs = []
        for view in views:
            proj = project_point(xyz, view.pose, calibration)
            if proj is None:
                errs.extend((1e4, 1e4))
            else:
                errs.extend((proj[0] - view.uv[0], proj[1] - view.uv[1]))
        return np.asarray(errs, dtype=float)

    opt = least_squares(reproj_residual, x_init, method="lm")
    xyz = opt.x if opt.success and np.isfinite(opt.x).all() else x_init

    ray_residuals: list[float] = []
    depths: list[float] = []
    reproj_errors: list[float] = []
    for view, o, d in zip(views, origins, rays):
        diff = xyz - o
        depth = float(np.dot(d, diff))
        depths.append(depth)
        perp = diff - depth * d
        ray_residuals.append(float(np.linalg.norm(perp)))
        proj = project_point(xyz, view.pose, calibration)
        reproj_errors.append(float(math.hypot(proj[0] - view.uv[0], proj[1] - view.uv[1])) if proj is not None else float("inf"))

    max_res = float(max(ray_residuals))
    rms_res = float(math.sqrt(sum(r * r for r in ray_residuals) / len(ray_residuals)))

    max_angle = 0.0
    max_ratio = 0.0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            dot = float(np.clip(np.dot(rays[i], rays[j]), -1.0, 1.0))
            angle = float(math.acos(dot))
            if angle > max_angle:
                max_angle = angle
            baseline = float(np.linalg.norm(origins[i] - origins[j]))
            mean_dist = 0.5 * (depths[i] + depths[j])
            if mean_dist > 1e-6:
                ratio = baseline / mean_dist
                if ratio > max_ratio:
                    max_ratio = ratio

    reasons = []
    if any(depth <= 0 for depth in depths):
        reasons.append("三角定位交点位于相机后方")
    if max_res > max_residual_mm:
        reasons.append(f"视线交点最大残差 {max_res:.4f} mm 超过阈值 {max_residual_mm:.4f} mm")
    effective_ratio = min(max_ratio, max_angle)
    if effective_ratio < min_baseline_ratio:
        reasons.append(f"视线夹角/基线比 {effective_ratio:.3f} 小于阈值 {min_baseline_ratio:.3f}")

    tip_tuple = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    return TriangulationResult(
        tip_xyz_mm=tip_tuple,
        target_xy_mm=target_xy_from_tip(tip_tuple),
        ray_residuals_mm=ray_residuals,
        max_residual_mm=max_res,
        rms_residual_mm=rms_res,
        reproj_errors_px=reproj_errors,
        max_angle_rad=max_angle,
        max_baseline_ratio=float(effective_ratio),
        depths_mm=depths,
        ok=not reasons,
        reason="；".join(reasons),
    )


def _estimate_initial_tip(view1: TriangulationView, calibration: Calibration, cfg: TriangulationConfig) -> np.ndarray:
    """仅有第 1 张视角时，结合参考高度估算标定尖大致三维位置以规划后续视角。"""
    z_hint = float(cfg.approx_tip_z_mm) if cfg.approx_tip_z_mm is not None else float(calibration.plane_z)
    o = np.asarray(view1.origin, dtype=float)
    d = np.asarray(view1.ray, dtype=float)
    if abs(d[2]) > 1e-6:
        s = (z_hint - o[2]) / d[2]
        if s > 10.0:
            return o + s * d
    return o + 110.0 * d


# Y+10 到 Y-10 已有 20 mm 基线，对角线约 22.4 mm。
# 110 mm 工作距下基线比分别约 0.18、0.20，沿用 0.15 门限。
VIEW_OFFSETS_MM = ((0, 0), (10, 0), (0, 10), (0, -10), (10, 10), (10, -10))


def in_center(uv: tuple[float, float] | None, image_size: tuple[int, int], margin: float) -> bool:
    return uv is not None and all(
        margin * size <= value <= (1.0 - margin) * size
        for value, size in zip(uv, image_size)
    )


def check_xy_stability(result: TriangulationResult, views: list[TriangulationView],
                       calibration: Calibration, tolerance_mm: float) -> None:
    """逐个去掉有效视角，比较子集交点与完整交点的 XY 距离。"""
    deltas = {}
    for i, view in enumerate(views):
        try:
            subset = triangulate_rays(views[:i] + views[i + 1:], calibration)
            if any(depth <= 0 for depth in subset.depths_mm):
                raise ValueError("留一交点位于相机后方")
        except ValueError as exc:
            detail = f"剔除视角 {view.index} 后无法评估 XY 稳定性：{exc}"
            break
        x, y = subset.target_xy_mm
        full_x, full_y = result.target_xy_mm
        deltas[view.index] = (x - full_x, y - full_y)
    else:
        result.xy_loo_max_mm = max(math.hypot(*delta) for delta in deltas.values())
        detail = f"留一法 XY 最大变化 {result.xy_loo_max_mm:.4f} mm 超过阈值 {tolerance_mm:.4f} mm"

    result.xy_loo_deltas_mm = deltas
    result.xy_stable = result.xy_loo_max_mm is not None and result.xy_loo_max_mm <= tolerance_mm
    if not result.xy_stable:
        result.ok = False
        result.reason = "；".join(filter(None, (result.reason, detail)))


class TriangulationSession:
    """按首个 PLC 90 的实际坐标规划视角，并用有效视角求解。"""

    def __init__(self, calibration: Calibration, first_pose: tuple[float, float, float],
                 image_size: tuple[int, int], config: TriangulationConfig | dict | None = None) -> None:
        if isinstance(config, dict):
            config = TriangulationConfig(**{k: v for k, v in config.items() if k in TriangulationConfig.__dataclass_fields__})
        self.cfg = config or TriangulationConfig()
        self.calibration = calibration
        self.image_size = image_size
        x, y, z = first_pose
        self.candidates = iter((x + dx, y + dy, z) for dx, dy in VIEW_OFFSETS_MM[1:])
        self.skipped_poses: list[tuple[float, float, float]] = []
        self.failed_views: list[tuple[int, str]] = []
        self.views: list[TriangulationView] = []
        self.shots = 0
        self.target_pose: tuple[float, float, float] | None = None
        self.result: TriangulationResult | None = None
        self.failure: str | None = None
        self.tip_est: np.ndarray | None = None

    def exclusion_reason(self, uv: tuple[float, float], frame_std_uv: tuple[float, float]) -> str:
        if max(frame_std_uv) > self.cfg.frame_std_max_px:
            u, v = frame_std_uv
            return f"抖动大：u/v 标准差 {u:.3f}/{v:.3f} px，阈值 {self.cfg.frame_std_max_px:g} px"
        if not in_center(uv, self.image_size, self.cfg.center_margin_frac):
            return "标定尖在画面中央范围外"
        return ""

    def add_observation(
        self,
        pose: tuple[float, float, float],
        uv: tuple[float, float],
        *,
        frame_std_uv: tuple[float, float] = (0.0, 0.0),
        quality: float = 1.0,
        raw_path: str | None = None,
        overlay_path: str | None = None,
    ) -> str:
        """处理一个视角，返回 'move' / 'done' / 'failed'。"""
        self.shots += 1
        origin, ray = ray_from_pixel(*uv, pose, self.calibration)
        view = TriangulationView(
            self.shots, pose, uv, tuple(origin), tuple(ray), frame_std_uv, quality, raw_path, overlay_path,
        )
        err = ""
        excl = self.exclusion_reason(uv, frame_std_uv)
        accepted = not excl
        if not accepted:
            self.failed_views.append((self.shots, excl))
        if self.tip_est is None or (accepted and not self.views):
            self.tip_est = _estimate_initial_tip(view, self.calibration, self.cfg)
        if accepted:
            self.views.append(view)
            if len(self.views) >= 2:
                try:
                    result = triangulate_rays(
                        self.views, self.calibration,
                        max_residual_mm=self.cfg.max_ray_residual_mm,
                        min_baseline_ratio=self.cfg.min_baseline_ratio,
                    )
                except ValueError as exc:
                    self.result = None
                    err = str(exc)
                else:
                    if (all(depth > 0 for depth in result.depths_mm)
                            and result.max_residual_mm <= self.cfg.max_ray_residual_mm):
                        self.tip_est = np.asarray(result.tip_xyz_mm)
                    if len(self.views) >= self.cfg.min_views:
                        check_xy_stability(result, self.views, self.calibration, self.cfg.xy_loo_tol_mm)
                        self.result = result
                        if result.ok:
                            self.target_pose = None
                            return "done"

        return self._advance_or_finish(err)

    def add_failed_observation(self, pose: tuple[float, float, float], reason: str) -> str:
        """记录单个识别失败的视角并继续规划下一视角，返回 'move' / 'done' / 'failed'。"""
        self.shots += 1
        self.failed_views.append((self.shots, reason))
        return self._advance_or_finish(reason)

    def _advance_or_finish(self, err: str = "") -> str:
        self.target_pose = None
        if self.shots < self.cfg.max_views:
            for pose in self.candidates:
                if self.tip_est is None:
                    self.target_pose = pose
                    return "move"
                predicted = project_point(self.tip_est, pose, self.calibration)
                if in_center(predicted, self.image_size, self.cfg.center_margin_frac):
                    self.target_pose = pose
                    return "move"
                self.skipped_poses.append(pose)

        if len(self.views) >= self.cfg.min_views and self.result is not None and self.result.ok:
            return "done"

        if len(self.views) < self.cfg.min_views:
            detail = f"至少需要 {self.cfg.min_views} 个有效视角"
            if self.failed_views:
                reasons = "；".join(f"视角 {idx}：{msg}" for idx, msg in self.failed_views)
                detail = f"{detail}（{reasons}）"
        else:
            detail = self.result.reason if self.result is not None else err
        self.failure = f"三角定位已采集 {self.shots} 个视角（有效 {len(self.views)}），无可补拍视角：{detail}"
        return "failed"
