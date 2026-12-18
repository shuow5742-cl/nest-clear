"""定位料盘菲林内框并生成正常挑毛所用的图像窗口。"""

import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from importlib.resources import files
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
import yaml

from .geometry import Calibration
from .hair import HairCandidate, _kernels


@dataclass(frozen=True)
class FilmLayout:
    """保存图纸内框和各 ArUco 标记的菲林坐标。"""

    cutout: tuple[float, float, float, float]
    marker_corners: dict[int, np.ndarray]


def _bounds(value):
    """读取按最小、最大坐标排列的矩形。"""
    if not isinstance(value, list) or len(value) != 4 or any(
        type(item) not in (int, float) or not np.isfinite(float(item)) for item in value
    ):
        raise ValueError("矩形须为四个有限数字")
    u0, v0, u1, v1 = value
    if not u0 < u1 or not v0 < v1:
        raise ValueError("矩形的最小坐标须小于最大坐标")
    return tuple(float(item) for item in value)


def _group_corners(group, dictionary):
    """按图纸的左下原点换算 ChArUco 标记角点。"""
    keys = {"name", "id_range", "bbox_uv_mm", "cols", "rows", "square_mm", "marker_mm"}
    if not isinstance(group, dict) or group.keys() != keys:
        raise ValueError("标记组字段不完整或含未知字段")
    name = group["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("标记组名须为非空字符串")
    ids = group["id_range"]
    if (not isinstance(ids, list) or len(ids) != 2 or any(type(i) is not int for i in ids)
            or not 0 <= ids[0] <= ids[1] < 1000):
        raise ValueError(f"{name} 的标记 ID 区间无效")
    cols, rows = group["cols"], group["rows"]
    if (type(cols) is not int or type(rows) is not int or min(cols, rows) < 2
            or cols * rows // 2 != ids[1] - ids[0] + 1):
        raise ValueError(f"{name} 的行列数与标记 ID 区间不符")
    square, marker = group["square_mm"], group["marker_mm"]
    if (any(type(size) not in (int, float) for size in (square, marker))
            or not 0 < marker < square or not np.isfinite(float(square))):
        raise ValueError(f"{name} 的标记及方格尺寸无效")
    u0, v0, u1, v1 = _bounds(group["bbox_uv_mm"])
    if not np.allclose((u1 - u0, v1 - v0), (cols * square, rows * square), rtol=0, atol=1e-6):
        raise ValueError(f"{name} 的外框与方格尺寸不符")
    try:
        board = cv2.aruco.CharucoBoard((cols, rows), square, marker, dictionary,
                                      np.arange(ids[0], ids[1] + 1, dtype=np.int32))
    except cv2.error as exc:
        raise ValueError(f"{name} 的标记组无法生成") from exc
    return name, {
        int(i): np.column_stack((u0 + points[:, 0], v1 - points[:, 1])).astype(np.float64)
        for i, points in zip(board.getIds().ravel(), board.getObjPoints())
    }


def load_layout(path: Path | None = None) -> FilmLayout:
    """读取并校验图纸布局，预生成所有标记角点。"""
    source = files(__package__).joinpath("film_frame_layout.yaml") if path is None else path
    with source.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    keys = {"source", "version", "dictionary", "cutout_uv_mm", "groups"}
    if not isinstance(data, dict) or data.keys() != keys:
        raise ValueError("布局字段不完整或含未知字段")
    if any(not isinstance(data[key], str) or not data[key].strip() for key in ("source", "version")):
        raise ValueError("布局须注明来源图纸和版本")
    if data["dictionary"] != "DICT_5X5_1000":
        raise ValueError("布局字典须为 DICT_5X5_1000")
    cutout = _bounds(data["cutout_uv_mm"])
    if not isinstance(data["groups"], list) or not data["groups"]:
        raise ValueError("布局须包含标记组")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    corners, names = {}, set()
    for group in data["groups"]:
        name, markers = _group_corners(group, dictionary)
        if name in names or corners.keys() & markers.keys():
            raise ValueError(f"标记组 {name} 的组名或 ID 重复")
        names.add(name)
        corners.update(markers)
    return FilmLayout(cutout, corners)


@dataclass(frozen=True)
class FilmPose:
    """保存菲林设计坐标系在模组坐标系中的刚体位姿。"""

    rotation: np.ndarray
    translation: np.ndarray

    def corners_xyz(self, corners) -> np.ndarray:
        """将菲林平面坐标投到模组系，保留标记的表观深度。"""
        return np.asarray(corners) @ self.rotation[:, :2].T + self.translation

    def camera_extrinsics(self, pose, calibration: Calibration):
        """将模组系菲林位姿换回本次拍摄的相机坐标系。"""
        inverse = calibration.rotation.T
        return inverse @ self.rotation, inverse @ (self.translation - pose)

    def homography(self, pose, calibration: Calibration) -> np.ndarray:
        """将本盘位姿投影到当前帧的去畸变图像。"""
        rotation, translation = self.camera_extrinsics(pose, calibration)
        return calibration.K @ np.column_stack((rotation[:, :2], translation))


@dataclass(frozen=True)
class LocateFrame:
    """保存一帧定位的诊断和联合拟合所需的内点。"""

    camera_pose: tuple[float, float, float]
    markers: dict[int, np.ndarray]
    residual_px: float | None
    location: "WindowLocation | None" = None
    film_pose: FilmPose | None = None
    matrix: np.ndarray | None = None
    uv: np.ndarray | None = None
    pixels: np.ndarray | None = None
    inlier_markers: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class WindowLocation:
    """保存两道边界和本帧定位诊断。"""

    inner: np.ndarray
    inset: np.ndarray
    source: str
    markers: int
    residual_px: float | None
    shift_mm: float | None = None

    def contains(self, point) -> bool:
        """检查亚像素坐标是否位于缩边轮廓内。"""
        return (len(self.inset) >= 3 and np.isfinite(point).all()
                and cv2.pointPolygonTest(self.inset, tuple(map(float, point)), False) >= 0)


@dataclass(frozen=True)
class WindowCrop:
    """保存裁剪图、原图位置以及像素掩膜。"""

    image: np.ndarray | None
    mask: np.ndarray
    offset: tuple[int, int]
    area_ratio: float
    fill: np.ndarray | None = None
    gray: np.ndarray | None = None

    def masked_image(self, original: np.ndarray) -> np.ndarray:
        """构造保持原图坐标的图像，供裸露筛选读取背景。"""
        if self.fill is None:
            return original
        x, y = self.offset
        source = self.image
        if source is None:
            h_img, w_img = self.mask.shape[:2]
            rx, ry, rw, rh = cv2.boundingRect(self.mask)
            h, w = rh, rw
            image = np.empty_like(original)
            image[...] = self.fill
            if w > 0 and h > 0:
                cv2.copyTo(original[ry:ry + rh, rx:rx + rw], self.mask[ry:ry + rh, rx:rx + rw],
                           image[ry:ry + rh, rx:rx + rw])
            return image
        h, w = source.shape[:2]
        if original.dtype == np.uint8 and original.ndim == 3 and original.shape[2] == 3:
            height, width = original.shape[:2]
            return cv2.copyMakeBorder(source, y, height - y - h, x, width - x - w,
                                      cv2.BORDER_CONSTANT | cv2.BORDER_ISOLATED,
                                      value=tuple(map(int, self.fill)))
        image = np.empty_like(original)
        image[...] = self.fill
        image[y:y+h, x:x+w] = source
        return image


class WindowError(ValueError):
    """携带标记数及残差的内框定位失败。"""


class WindowShift(WindowError):
    """报告本帧和开盘内框之间超限的可见边位移。"""


def consistent_frames(frames, corners, tolerance_mm: float):
    """两两比较四角的平面位置，选最大的一组互相一致的可用帧。

    单帧只看到框的一端，外推到另一端时高度误差可达 3 mm，不能反映料盘移动，故不参与比较。
    """
    usable = {index: frame.film_pose.corners_xyz(corners)[:, :2] for index, frame in enumerate(frames)
              if frame.film_pose is not None}
    differences = {
        (a, b): float(np.linalg.norm(usable[a] - usable[b], axis=1).max())
        for a, b in combinations(usable, 2)
    }
    for size in range(len(usable), 0, -1):
        groups = [indices for indices in combinations(usable, size)
                  if all(differences[pair] <= tolerance_mm for pair in combinations(indices, 2))]
        if groups:
            best = max(groups, key=lambda group: sum(frames[i].inlier_markers for i in group))
            return best, differences
    return (), differences


def fit_tray_pose(frames, calibration: Calibration) -> tuple[FilmPose, float]:
    """联合各帧内点用稳健重投影最小二乘拟合本盘位姿。"""
    reference = max(frames, key=lambda frame: frame.inlier_markers).film_pose
    uv_xyz = [np.column_stack((frame.uv, np.zeros(len(frame.uv)))) for frame in frames]
    initial = np.r_[cv2.Rodrigues(reference.rotation)[0].ravel(), reference.translation]

    def errors(params):
        film = FilmPose(cv2.Rodrigues(params[:3])[0], params[3:])
        residuals = []
        for frame, xyz in zip(frames, uv_xyz):
            rotation, translation = film.camera_extrinsics(frame.camera_pose, calibration)
            rvec = cv2.Rodrigues(rotation)[0]
            pixels, _ = cv2.projectPoints(xyz, rvec, translation, calibration.K, calibration.distortion)
            residuals.append((pixels.reshape(-1, 2) - frame.pixels).ravel())
        return np.concatenate(residuals)

    result = least_squares(errors, initial, loss="soft_l1", f_scale=1.)
    if not result.success or not np.isfinite(result.x).all():
        raise WindowError("本盘联合位姿求解失败")
    film = FilmPose(cv2.Rodrigues(result.x[:3])[0], result.x[3:])
    residual = float(np.median(np.linalg.norm(result.fun.reshape(-1, 2), axis=1)))
    return film, residual


def rectangle(bounds, margin: float = 0) -> np.ndarray:
    """返回从左下角开始排列的菲林矩形四角。"""
    u0, v0, u1, v1 = bounds
    return np.array([(u0 + margin, v0 + margin), (u1 - margin, v0 + margin),
                     (u1 - margin, v1 - margin), (u0 + margin, v1 - margin)])


def _project_uv(points, homography) -> np.ndarray:
    """检查投影极点后将菲林坐标换算到去畸变图像。"""
    projected = points @ homography[:, :2].T + homography[:, 2]
    depth = projected[:, 2]
    if not np.isfinite(projected).all() or not (np.all(depth > 0) or np.all(depth < 0)):
        raise ValueError("内框跨越单应投影极点")
    pixels = projected[:, :2] / depth[:, None]
    if not np.isfinite(pixels).all():
        raise ValueError("内框投影坐标无效")
    return pixels


def _project_outline(corners, homography, shape, calibration: Calibration) -> np.ndarray:
    """先裁剪去畸变平面上的内框，再沿边采样并恢复畸变。"""
    height, width = shape[:2]
    window = rectangle((-width / 2, -height / 2, width * 1.5, height * 1.5)).astype(np.float32)
    quad = _project_uv(corners, homography).astype(np.float32)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        raise ValueError("内框单应投影不是有效凸四边形")
    area, clipped = cv2.intersectConvexConvex(quad, window)
    if clipped is None or area <= 0:
        return np.empty((0, 2), np.float32)
    clipped = clipped.reshape(-1, 2).astype(np.float64)
    edges = [np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b - a) / 16))), endpoint=False)
             for a, b in zip(clipped, np.roll(clipped, -1, axis=0))]
    points = np.concatenate(edges)
    rays = _rays(points, calibration)
    distorted, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), calibration.K, calibration.distortion)
    if not np.isfinite(distorted).all() or np.max(np.abs(distorted)) > 1e6:
        raise ValueError("内框恢复畸变后坐标无效")
    return distorted.reshape(-1, 2).astype(np.float32)


def _rays(pixels, calibration: Calibration) -> np.ndarray:
    """将去畸变像素转换为相机射线。"""
    return np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(calibration.K).T


def _on_work_plane(pixels, pose, calibration: Calibration):
    """用去畸变射线求工作平面交点，供尺度和移盘量换算。"""
    rays = _rays(pixels, calibration) @ calibration.rotation.T
    origin = np.asarray(pose) + calibration.translation
    denominator = rays @ calibration.plane_normal
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("菲林投影射线与工作面平行")
    distance = (calibration.plane_normal @ (calibration.plane_point - origin)) / denominator
    if np.any(distance <= 0):
        raise ValueError("菲林投影的工作面交点在相机后方")
    return origin + rays * distance[:, None]


def _scale_ratio(uv, pixels, pose, calibration: Calibration) -> float:
    """拟合菲林到工作面的仿射尺度，取两轴尺度的几何平均。"""
    axes = _on_work_plane(pixels, pose, calibration)
    coefficients, _, rank, _ = np.linalg.lstsq(uv - uv.mean(axis=0), axes - axes.mean(axis=0), rcond=None)
    if rank < 2:
        return float("nan")
    scales = np.linalg.svd(coefficients, compute_uv=False)
    return float(np.sqrt(scales.prod()))


def visible_edge_shift(corners, matrices, locations, shape, pose, calibration: Calibration) -> float:
    """将可见边换算到工作面 XY，双向比较到另一内框真边的距离。"""
    height, width = shape[:2]
    maximum = 0.
    for location, other in zip(locations, reversed(matrices)):
        pixels = location.inner
        visible = pixels[(pixels >= 0).all(axis=1) & (pixels < [width, height]).all(axis=1)]
        if not len(visible):
            continue
        projected = cv2.undistortPoints(visible.astype(np.float64), calibration.K, calibration.distortion,
                                        P=calibration.K).reshape(-1, 2)
        xy = _on_work_plane(projected, pose, calibration)[:, :2]
        polygon = _on_work_plane(_project_uv(corners, other), pose, calibration)[:, :2].astype(np.float32)
        maximum = max(maximum, max(abs(cv2.pointPolygonTest(polygon, tuple(p), True)) for p in xy))
    return maximum


class FilmWindow:
    """用本帧标记或同盘参考位姿定位菲林内框。"""

    def __init__(self, layout: FilmLayout, margin_mm: float, min_markers: int, max_residual_px: float):
        """初始化标记检测参数和两道图纸边界。"""
        self.layout = layout
        self.inner = rectangle(layout.cutout)
        self.inset = rectangle(layout.cutout, margin_mm)
        self.min_markers = min_markers
        self.max_residual_px = max_residual_px
        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMax = 43
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

    def _detect(self, image, *, gray=None):
        """收集布局内标记的图纸坐标和原图像素。"""
        if gray is None:
            gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        found = {}
        if ids is not None:
            for marker, pixels in zip(ids.ravel(), corners):
                if marker in self.layout.marker_corners:
                    found.setdefault(marker, pixels[0])
        return found

    def _fit_homography(self, found, pose, calibration, diagnostics):
        """拟合单应并剔除外点，检查内点残差和尺度。"""
        if len(found) < self.min_markers:
            raise ValueError("标记不足")
        uv = np.concatenate([self.layout.marker_corners[marker] for marker in found])
        pixels = np.concatenate(list(found.values())).astype(np.float64)
        undistorted = cv2.undistortPoints(pixels, calibration.K, calibration.distortion,
                                         P=calibration.K).reshape(-1, 2)
        matrix, mask = cv2.findHomography(uv, undistorted, cv2.RANSAC, 3.0)
        if matrix is None:
            raise ValueError("单应拟合失败")
        inliers = mask.ravel().astype(bool)
        uv, pixels, undistorted = uv[inliers], pixels[inliers], undistorted[inliers]
        residual = float(np.median(np.linalg.norm(_project_uv(uv, matrix) - undistorted, axis=1)))
        diagnostics["residual_px"] = residual
        inlier_markers = int(np.count_nonzero(inliers.reshape(-1, 4).sum(axis=1) >= 3))
        diagnostics["inlier_markers"] = inlier_markers
        if inlier_markers < self.min_markers:
            raise ValueError(f"内点标记不足（{inlier_markers} 个）")
        if residual > self.max_residual_px:
            raise ValueError("单应残差超限")
        scale = _scale_ratio(uv, undistorted, pose, calibration)
        if not 0.90 <= scale <= 1.05:
            raise ValueError(f"菲林与工作面标定尺度比超限（{scale:.3f}）")
        return matrix, uv, pixels

    def _solve_pose(self, uv, pixels, pose, calibration):
        """用相机内外参把单帧菲林位姿换算到模组坐标系。"""
        points = np.column_stack((uv, np.zeros(len(uv))))
        ok, rvec, tvec = cv2.solvePnP(points, pixels, calibration.K, calibration.distortion)
        if not ok:
            raise ValueError("菲林位姿求解失败")
        rotation = cv2.Rodrigues(rvec)[0]
        depth = self.inner @ rotation[2, :2] + tvec[2, 0]
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError("菲林位姿不在相机前方")
        return FilmPose(calibration.rotation @ rotation, np.asarray(pose) + calibration.rotation @ tvec.ravel())

    def _location(self, matrix, shape, calibration, source, diagnostics):
        """投影内框和缩边轮廓。"""
        inner = _project_outline(self.inner, matrix, shape, calibration)
        inset = _project_outline(self.inset, matrix, shape, calibration)
        return WindowLocation(inner, inset, source, **diagnostics)

    def fit_frame(self, image, pose, calibration: Calibration, *, solve_pose: bool = True, gray=None) -> LocateFrame:
        """独立解算一张定位照片，保留失败诊断和检测到的标记。"""
        found = self._detect(image, gray=gray)
        diagnostics = {"residual_px": None, "inlier_markers": 0}
        try:
            matrix, uv, pixels = self._fit_homography(found, pose, calibration, diagnostics)
            film = self._solve_pose(uv, pixels, pose, calibration) if solve_pose else None
            location = self._location(matrix, image.shape, calibration, "markers",
                                      dict(markers=len(found), residual_px=diagnostics["residual_px"]))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            return LocateFrame(tuple(pose), found, **diagnostics, reason=str(exc))
        return LocateFrame(tuple(pose), found, **diagnostics, location=location, film_pose=film,
                           matrix=matrix, uv=uv, pixels=pixels)

    def _predict(self, reference, shape, pose, calibration, diagnostics):
        """从开盘位姿推算当前帧边界，并守卫相机前方深度。"""
        matrix = reference.homography(pose, calibration)
        if np.any(self.inner @ matrix[2, :2] + matrix[2, 2] <= 0):
            raise ValueError("推算的菲林位姿不在相机前方")
        return matrix, self._location(matrix, shape, calibration, "tray_pose", diagnostics)

    def locate(self, image, pose, calibration: Calibration, reference: FilmPose | None = None,
               tray_shift_mm: float | None = None, *, gray=None) -> WindowLocation:
        """正常挑毛优先用本帧标记，标记不足时使用开盘位姿。"""
        frame = self.fit_frame(image, pose, calibration, solve_pose=False, gray=gray)
        diagnostics = dict(markers=len(frame.markers), residual_px=frame.residual_px)
        reason = frame.reason
        if reference is not None:
            try:
                matrix, predicted = self._predict(reference, image.shape, pose, calibration, diagnostics)
                if frame.location is None:
                    return predicted
                shift = visible_edge_shift(self.inner, (frame.matrix, matrix), (frame.location, predicted),
                                           image.shape, pose, calibration)
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                if tray_shift_mm is None and frame.location is not None:
                    return frame.location
                reason = f"{reason or '开盘位姿无法复核'}；同盘位姿推算失败：{exc}"
            else:
                if tray_shift_mm is None:
                    return replace(frame.location, shift_mm=shift)
                if shift > tray_shift_mm:
                    raise WindowShift(f"内框可见边最大偏差 {shift:.2f} mm，超过 {tray_shift_mm:.2f} mm")
                return frame.location
        elif frame.location is not None:
            return frame.location
        residual = frame.residual_px
        residual_text = "不可用" if residual is None else f"{residual:.3f} px"
        raise WindowError(f"{reason}，检出标记 {len(frame.markers)} 个，残差 {residual_text}")


_HIST_POOL: ThreadPoolExecutor | None = None


def _get_hist_pool() -> ThreadPoolExecutor:
    global _HIST_POOL
    if _HIST_POOL is None:
        _HIST_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fw-hist")
        atexit.register(_HIST_POOL.shutdown, wait=False)
    return _HIST_POOL


def _median(image, mask, area):
    """按通道求掩膜内中位数，八位图使用直方图避免复制前景。"""
    if image.dtype != np.uint8:
        return np.median(image[mask != 0], axis=0)
    channels = 1 if image.ndim == 2 else image.shape[2]
    middle = [(area - 1) // 2, area // 2]

    if _kernels.njit is not None and channels == 3 and area >= 100_000 and area < 2**24:
        h = mask.shape[0]
        if h >= 256:
            pool = _get_hist_pool()
            step = (h + 3) // 4
            futures = [pool.submit(_kernels.window_histograms_rows, image, mask, r, min(h, r + step))
                       for r in range(0, h, step)]
            histograms = sum(f.result() for f in futures).cumsum(axis=1)
        else:
            histograms = _kernels.window_histograms(image, mask).cumsum(axis=1)
        return np.array([np.searchsorted(hist, middle, side="right").mean() for hist in histograms],
                        dtype=image.dtype)

    def channel_median(channel: int):
        hist = cv2.calcHist([image], [channel], mask, [256], [0, 256]).cumsum()
        return np.searchsorted(hist, middle, side="right").mean()

    if channels > 1 and area >= 100_000:
        vals = [f.result() for f in [_get_hist_pool().submit(channel_median, c) for c in range(channels)]]
    else:
        vals = [channel_median(c) for c in range(channels)]
    return np.array(vals, dtype=image.dtype)


def crop_window(image: np.ndarray, location: WindowLocation, *,
                gray_full: np.ndarray | None = None, need_bgr: bool = True) -> WindowCrop:
    """裁剪掩膜外接矩形，并以框内中位数填充框外像素。"""
    h_img, w_img = image.shape[:2]
    mask = None
    sub = None
    px0 = py0 = area = x = y = w = h = rx = ry = 0
    if len(location.inset) >= 3:
        inset = np.asarray(location.inset)
        min_xy = np.floor(inset.min(axis=0)).astype(int)
        max_xy = np.ceil(inset.max(axis=0)).astype(int) + 1
        px0 = max(0, int(min_xy[0]) - 2)
        py0 = max(0, int(min_xy[1]) - 2)
        px1 = min(w_img, int(max_xy[0]) + 2)
        py1 = min(h_img, int(max_xy[1]) + 2)
        if px0 < px1 and py0 < py1:
            sub = np.zeros((py1 - py0, px1 - px0), np.uint8)
            pts = np.rint(inset * 256).astype(np.int32) - (px0 * 256, py0 * 256)
            cv2.fillPoly(sub, [pts], 255, shift=8)
            # 去除多边形栅格化时四舍五入到边界外的一圈像素。
            cv2.erode(sub, _ERODE_3X3, dst=sub)
            area = cv2.countNonZero(sub)
            if area:
                rx, ry, w, h = cv2.boundingRect(sub)
                x, y = rx + px0, ry + py0
                if sub.shape == (h_img, w_img):
                    mask = sub
                else:
                    mask = np.zeros((h_img, w_img), np.uint8)
                    mask[py0:py1, px0:px1] = sub
    if mask is None:
        mask = np.zeros((h_img, w_img), np.uint8)
    if area < 16 or min(w, h) < 3:
        return WindowCrop(None, mask, (x, y), area / mask.size)
    pixels = image[y:y + h, x:x + w]
    fill = None
    crop = None
    gray_crop = None
    if area < mask.size:
        local_mask = sub[ry:ry + h, rx:rx + w]
        fill = _median(pixels, local_mask, area)
        if (not need_bgr and gray_full is not None and _kernels.njit is not None
                and pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] == 3):
            fill_gray = np.uint8(cv2.cvtColor(np.asarray(fill, dtype=np.uint8).reshape(1, 1, 3),
                                              cv2.COLOR_BGR2GRAY)[0, 0])
            gray_crop = np.empty((h, w), dtype=np.uint8)
            if h >= 256:
                pool = _get_hist_pool()
                step = (h + 3) // 4
                futures = [pool.submit(_kernels.fill_gray_rows, gray_full, local_mask, x, y,
                                       fill_gray, gray_crop, r, min(h, r + step))
                           for r in range(0, h, step)]
                for future in futures:
                    future.result()
            else:
                _kernels.fill_gray_rows(gray_full, local_mask, x, y, fill_gray, gray_crop, 0, h)
        elif pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] == 3:
            crop = np.empty(pixels.shape, dtype=np.uint8)
            cv2.rectangle(crop, (0, 0), (w - 1, h - 1), tuple(map(int, fill)), cv2.FILLED)
            cv2.copyTo(pixels, local_mask, crop)
        else:
            crop = pixels.copy()
            crop[local_mask == 0] = fill
    else:
        if not need_bgr and gray_full is not None:
            gray_crop = gray_full[y:y + h, x:x + w].copy()
        else:
            crop = pixels.copy()
    return WindowCrop(crop, mask, (x, y), area / mask.size, fill, gray_crop)


_ERODE_3X3 = np.ones((3, 3), np.uint8)


def restore_candidate(candidate: HairCandidate, offset: tuple[int, int]) -> HairCandidate:
    """把裁剪图的检测轮廓和各坐标还原到原图。"""
    x, y = offset

    def shift(point):
        return point[0] + x, point[1] + y

    return replace(candidate, pick_uv=shift(candidate.pick_uv), identity_uv=shift(candidate.identity_uv),
                   polygon=tuple(map(shift, candidate.polygon)),
                   bbox=shift(candidate.bbox[:2]) + shift(candidate.bbox[2:]))


def candidate_in_window(candidate: HairCandidate, location: WindowLocation) -> bool:
    """复核形态学处理后的候选包围盒和扎点，丢弃跨边界结果。"""
    x0, y0, x1, y1 = candidate.bbox
    return all(location.contains(point) for point in (
        (x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1), candidate.pick_uv, candidate.identity_uv
    ))
