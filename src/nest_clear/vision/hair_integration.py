"""将毛候选投影到工作平面、应用物理门并绘制操作画面。"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING

import cv2
import numpy as np

from nest_clear.guard import GuardError
from .detector import ModuleTarget, PixelTarget
from .film_window import LocateFrame, WindowLocation
from .foreign import ForeignObject
from .geometry import Calibration, pixel_to_module, pixels_to_module
from .hair import HairCandidate, HairDetectConfig

if TYPE_CHECKING:
    from .fine_prior import FinePrior


@dataclass
class Observation:
    """关联一个候选的扎点、身份、物理尺寸和当前帧状态。"""

    target: ModuleTarget  # 扎点像素及其模组 XYZ，供工具补偿后下发
    identity: tuple[float, float, float]  # bbox 中心投影后的模组 XYZ，供跨帧匹配
    candidate: HairCandidate  # 原始轮廓、暗度和像素尺寸
    length: float  # 局部尺度近似的长度，mm
    area: float  # 投影轮廓的面积，mm²；stub 用分数作为排序键
    reason: str | None  # 筛选拒绝原因；通过时为 None
    status: str = "eligible"
    rank_value: float | None = None  # 小异物按跨度排序；缺省保持面积排序
    fine_prior: FinePrior | None = field(default=None, repr=False, compare=False)


def observation_rank(obs: Observation) -> float:
    value = getattr(obs, "rank_value", None)
    return obs.area if value is None else value


def gate_reason_text(reason: str | None, source: str) -> str | None:
    """将粗精拍共用的物理门原因转换为中文。"""
    if reason == "thin" and source == "foreign":
        return "毛芯过厚"
    return {"short": "过短", "small": "面积过小", "thin": "过细", "pale": "颜色过浅",
            "big_review_saturation": "大毛复核饱和度不足",
            "big_review_absorbance": "大毛复核蓝红吸光不足",
            "big_review_glare_bg": "大毛复核背景反光过亮",
            "big_review_edge_gradient": "大毛复核边缘梯度不足",
            "covered": "层下", "hard": "难挑", "not_hair": "不是毛", "tiny": "太小不挑",
            "edge": "疑似燕窝边缘", "clump": "缩成一团", "not_foreign": "非异物"}.get(reason, reason)


def _observation_from_projected(c: HairCandidate, center_xyz: tuple[float, float, float],
                                x_xyz: tuple[float, float, float], y_xyz: tuple[float, float, float],
                                pick_xyz: tuple[float, float, float], poly_xyz: np.ndarray | None,
                                cfg: HairDetectConfig, foreign_reason: str | None = None) -> Observation:
    scale = (math.dist(center_xyz[:2], x_xyz[:2]) + math.dist(center_xyz[:2], y_xyz[:2])) / 2
    length = c.length_px * scale
    if c.source == "foreign":
        area = c.area_px * scale**2
        reason = foreign_reason
    else:
        if poly_xyz is not None and len(poly_xyz) >= 3:
            xs, ys = poly_xyz[:, 0], poly_xyz[:, 1]
            cross = float(np.sum(xs[:-1] * ys[1:] - xs[1:] * ys[:-1])) + (xs[-1] * ys[0] - xs[0] * ys[-1])
            area = abs(cross) / 2
        elif poly_xyz is not None and len(poly_xyz) > 0:
            pts = poly_xyz.tolist()
            area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))) / 2
        else:
            area = 0.0
        width = area / length if length > 0 else 0
        reason = ("short" if length < cfg.min_length_mm else
                  "small" if area < cfg.min_area_mm2 else
                  "thin" if width < cfg.min_width_mm else
                  "pale" if (c.gray_ratio is not None and c.dark_frac is not None and
                             (c.gray_ratio > cfg.max_gray_ratio or c.dark_frac < cfg.min_dark_frac)) else None)
    pixel = PixelTarget(*c.pick_uv, 1.0, c)
    return Observation(ModuleTarget(pixel, pick_xyz), center_xyz, c, length, area, reason,
                       "rejected" if reason else "eligible")


def measure_batch(candidates: Sequence[HairCandidate], pose: tuple[float, float, float],
                  calibration: Calibration, cfg: HairDetectConfig) -> list[Observation]:
    """一次批量去畸变投影全部候选点及轮廓顶点，输出与逐个调用 measure 等价。"""
    if not candidates:
        return []
    points_uv: list[tuple[float, float]] = []
    spans: list[tuple[int, int]] = []
    for c in candidates:
        start = len(points_uv)
        points_uv.append(c.identity_uv)
        points_uv.append((c.identity_uv[0] + 1, c.identity_uv[1]))
        points_uv.append((c.identity_uv[0], c.identity_uv[1] + 1))
        points_uv.append(c.pick_uv)
        if c.source != "foreign" and c.polygon:
            points_uv.extend(c.polygon)
        spans.append((start, len(points_uv)))
    projected = pixels_to_module(np.asarray(points_uv, dtype=np.float64), pose, calibration)
    observations: list[Observation] = []
    for c, (start, end) in zip(candidates, spans):
        center_xyz = tuple(float(v) for v in projected[start])
        x_xyz = tuple(float(v) for v in projected[start + 1])
        y_xyz = tuple(float(v) for v in projected[start + 2])
        pick_xyz = tuple(float(v) for v in projected[start + 3])
        poly_xyz = projected[start + 4:end] if c.source != "foreign" else None
        observations.append(_observation_from_projected(c, center_xyz, x_xyz, y_xyz, pick_xyz, poly_xyz, cfg))
    return observations


def measure(c: HairCandidate, pose: tuple[float, float, float], calibration: Calibration,
            cfg: HairDetectConfig, *, foreign_reason: str | None = None) -> Observation:
    """将像素几何换算成物理尺寸，按候选来源应用门槛。"""
    points_uv = [
        c.identity_uv,
        (c.identity_uv[0] + 1, c.identity_uv[1]),
        (c.identity_uv[0], c.identity_uv[1] + 1),
        c.pick_uv,
    ]
    if c.source != "foreign" and c.polygon:
        points_uv.extend(c.polygon)
    projected = pixels_to_module(np.asarray(points_uv, dtype=np.float64), pose, calibration)
    center_xyz = tuple(float(v) for v in projected[0])
    x_xyz = tuple(float(v) for v in projected[1])
    y_xyz = tuple(float(v) for v in projected[2])
    pick_xyz = tuple(float(v) for v in projected[3])
    poly_xyz = projected[4:] if c.source != "foreign" else None
    return _observation_from_projected(c, center_xyz, x_xyz, y_xyz, pick_xyz, poly_xyz, cfg, foreign_reason)


# OpenCV BGR：绿=要挑，黄=物理门拒绝，红=挑取失败；青=曾判成功但又出现（仍跳过并告警）。
COLORS = {"eligible": (0, 255, 0), "rejected": (0, 255, 255),
          "failed": (0, 0, 255), "fine_failed": (0, 165, 255), "attempted": (255, 255, 0), "other_view": (128, 128, 128), "out_of_range": (255, 0, 0),
          "covered": (255, 0, 255), "hard": (0, 128, 255)}
LABELS = {"eligible": "PICK", "rejected": "skip", "failed": "FAILED", "fine_failed": "FINE FAIL", "attempted": "PENDING", "other_view": "OTHER", "out_of_range": "OUT", "covered": "COVERED", "hard": "HARD"}
_fonts = local()


def _chinese(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int], size: int) -> None:
    """在小画布绘制中文，避免转换整张高分辨率图片。"""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font_path = next(path for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                            "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
                            "C:/Windows/Fonts/msyh.ttc") if Path(path).exists())
        fonts = getattr(_fonts, "by_size", None)
        if fonts is None:
            fonts = _fonts.by_size = {}
        key = (font_path, size)
        if key not in fonts:
            if len(fonts) >= 16:
                fonts.clear()
            fonts[key] = ImageFont.truetype(font_path, size)
        font = fonts[key]
        x, y = origin
        x, y = max(0, x), max(0, y)
        width, height = min(image.shape[1]-x, size * (len(text)+1)), min(image.shape[0]-y, size*2)
        if width <= 0 or height <= 0:
            return
        canvas = Image.fromarray(cv2.cvtColor(image[y:y+height, x:x+width], cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(canvas).text((0, 0), text, font=font, fill=tuple(reversed(color)))
        image[y:y+height, x:x+width] = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    except (ImportError, OSError, StopIteration):
        pass


def _legend(image: np.ndarray, entries: tuple[tuple[str, tuple[int, int, int]], ...], factor: float) -> None:
    """在右下角放置带色块的图例，浅色和深色画面均可阅读。"""
    if image.shape[1] < 200 or image.shape[0] < 150:
        return
    font = max(.35, .43 * factor)
    thickness = max(1, round(factor))
    step = max(16, round(21 * factor))
    swatch = max(8, round(12 * factor))
    text_width = max(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)[0][0] for label, _ in entries)
    width = min(image.shape[1], text_width + swatch + round(25 * factor))
    height = min(image.shape[0], step * len(entries) + round(12 * factor))
    left, top = image.shape[1] - width, image.shape[0] - height
    cv2.rectangle(image, (left, top), (image.shape[1] - 1, image.shape[0] - 1), (32, 32, 32), -1)
    for index, (label, color) in enumerate(entries):
        y = top + round(8 * factor) + step * index
        x = left + round(6 * factor)
        cv2.rectangle(image, (x, y), (x + swatch, y + swatch), color, -1)
        cv2.putText(image, label, (x + swatch + round(6 * factor), y + swatch),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thickness, cv2.LINE_AA)


COARSE_LEGEND = (("PICK", COLORS["eligible"]), ("GATE", COLORS["rejected"]),
                 ("FAILED", COLORS["failed"]), ("FINE FAIL", COLORS["fine_failed"]),
                 ("PENDING", COLORS["attempted"]), ("OTHER", COLORS["other_view"]), ("OUT", COLORS["out_of_range"]),
                 (LABELS["covered"], COLORS["covered"]))
_COARSE_BASE_LEGEND = COARSE_LEGEND[:-1]
BOX_COLORS = {"pick": COLORS["eligible"], "foreign": (0, 255, 255), "out": COLORS["out_of_range"],
              "covered": COLORS["covered"], "hard": COLORS["hard"]}
_BOX_PRIORITY = {"pick": 0, "covered": 1, "hard": 1, "out": 2, "foreign": 3}
_CANDIDATE_BOXES = {"eligible": "pick", "out_of_range": "out", "covered": "covered", "hard": "hard",
                    "failed": "foreign", "fine_failed": "foreign", "attempted": "foreign"}
OverlayBox = tuple[tuple[float, float, float, float], str]


def boxes_intersect(first: Sequence[float], second: Sequence[float]) -> bool:
    """判断两个像素外接框是否相交，边界相接也算相交。"""
    x1, y1, x2, y2 = first
    left, top, right, bottom = second
    return x1 <= right and left <= x2 and y1 <= bottom and top <= y2


def select_coarse_boxes(observations: Sequence[Observation], foreign: Sequence[ForeignObject],
                        in_pick_region: Callable[[tuple[float, float, float]], bool], *,
                        exposure_gate: bool = False) -> list[OverlayBox]:
    """按状态和可挑范围选框，重叠时优先保留可挑及优先级更高的框。"""
    candidates = []
    other_view = []
    for obs in observations:
        if obs.candidate is None:
            continue
        bbox = obs.candidate.bbox
        if obs.status == "other_view":
            other_view.append(bbox)
        small = getattr(obs, "rank_value", None) is not None
        category = _CANDIDATE_BOXES.get(obs.status)
        if obs.reason == "not_foreign":
            category = None
        elif obs.reason == "not_hair" or (small and obs.status == "rejected"):
            category = "foreign"
        elif small and obs.status == "other_view":
            # 跨视野归属只影响本帧下发，仍显示达到跨度的对象。
            category = "pick"
        if category is not None and (exposure_gate or category not in ("covered", "hard")):
            candidates.append((bbox, category, small and obs.status == "rejected"))
    for obj in foreign:
        out = obj.xyz is not None and not in_pick_region(obj.xyz)
        if out:
            candidates.append((obj.bbox, "out", False))
        elif not any(boxes_intersect(obj.bbox, bbox) for bbox in other_view):
            candidates.append((obj.bbox, "foreign", False))
    # 排序保持同级候选原有顺序，生产候选优先于同级颜色识别框。
    candidates.sort(key=lambda item: _BOX_PRIORITY[item[1]])
    boxes = []
    for bbox, category, small_rejected in candidates:
        if category == "pick" or small_rejected or not any(boxes_intersect(bbox, drawn) for drawn, _ in boxes):
            boxes.append((bbox, category))
    return boxes


def _draw_window_line(image: np.ndarray, outline: np.ndarray, color: tuple[int, int, int],
                      thickness: int) -> None:
    if len(outline) >= 3:
        points = np.rint(outline * 16).astype(np.int32)
        cv2.polylines(image, [points], True, color, thickness, cv2.LINE_AA, shift=4)


def draw_film_window(image: np.ndarray, window: WindowLocation, *, line_width: int | None = None) -> None:
    """以青色和黄色细线绘制菲林内框及缩边识别范围。"""
    thickness = max(1, round(image.shape[1] / 1920)) if line_width is None else line_width
    for outline, color in ((window.inner, (255, 255, 0)), (window.inset, (0, 255, 255))):
        _draw_window_line(image, outline, color, thickness)


def render_film_locate(image: np.ndarray, frame: LocateFrame) -> np.ndarray:
    """在定位照片上画出检出的标记和已解算的内框。"""
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    if frame.markers:
        corners = [points.reshape(1, 4, 2) for points in frame.markers.values()]
        ids = np.asarray(list(frame.markers), dtype=np.int32).reshape(-1, 1)
        cv2.aruco.drawDetectedMarkers(output, corners, ids, (0, 255, 0))
    if frame.location is not None:
        draw_film_window(output, frame.location)
    return output


def _hair_mode_label(info: dict) -> str:
    return {"big": "当前：大毛", "small": "当前：小毛"}.get(info.get("hair_mode"), "")


def _coarse_header(image: np.ndarray, info: dict | None, factor: float, counts: Counter | None = None) -> None:
    info = info or {}
    font, thickness = max(.45, .55 * factor), max(1, round(factor))

    def display(key: str) -> str:
        value = info.get(key)
        return "--" if value is None or value == "" else str(value)

    lines = [f"CAPTURE {display('capture_id')}", f"TIME {display('wall')}",
             f"TRAY {display('tray')}  VIEW {display('view')}  SHOT {display('shot')}  TASK {display('task_id')}"]
    if counts is None:
        lines.append(f"ELIGIBLE {display('eligible')}  RED {display('failed')}  SCALE {display('um_per_px')} um/px")
    else:
        lines.append(f"PICK {counts['pick']}  FOREIGN {counts['foreign']}  OUT {counts['out']}")
    mode = _hair_mode_label(info)
    mode_size = max(12, round(18 * factor))
    width = min(image.shape[1], max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)[0][0]
                                   for line in lines) + round(20*factor))
    if mode:
        width = min(image.shape[1], max(width, 6 * mode_size))
    height = round(95 * factor) + (2 * mode_size if mode else 0)
    cv2.rectangle(image, (0, 0), (width, min(image.shape[0] - 1, height)), (32, 32, 32), -1)
    for i, line in enumerate(lines, 1):
        cv2.putText(image, line, (round(10*factor), round(22*i*factor)), cv2.FONT_HERSHEY_SIMPLEX,
                    font, (255, 255, 255), thickness, cv2.LINE_AA)
    if mode:
        _chinese(image, mode, (round(10 * factor), round(92 * factor)), (255, 255, 255), mode_size)


def _draw_coarse_boxes(image: np.ndarray, boxes: Sequence[OverlayBox], targets: Sequence[Observation],
                       selected: Observation | None, factor: float, *, box_width: int | None = None) -> None:
    thickness = max(1, round(factor)) if box_width is None else box_width
    for bbox, category in reversed(boxes):
        x1, y1, x2, y2 = map(round, bbox)
        pad = 10 if category == "foreign" else 0
        cv2.rectangle(image, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), BOX_COLORS[category], thickness)
    green = {bbox for bbox, category in boxes if category == "pick"}
    for index, target in enumerate(targets, 1):
        if target.candidate.bbox in green:
            x, y = map(round, target.candidate.bbox[:2])
            cv2.putText(image, str(index), (x, min(image.shape[0] - 1, y + round(20*factor))),
                        cv2.FONT_HERSHEY_SIMPLEX, .6*factor, BOX_COLORS["pick"], thickness, cv2.LINE_AA)
    if selected is not None and selected.candidate.bbox in green:
        point = tuple(map(round, selected.candidate.pick_uv))
        cv2.drawMarker(image, point, BOX_COLORS["pick"], cv2.MARKER_CROSS, max(7, round(18*factor)), thickness)
        cv2.circle(image, point, max(3, round(6*factor)), BOX_COLORS["pick"], thickness)


def render(image: np.ndarray, observations: list[Observation], selected: Observation | None = None,
           ignore_regions: tuple[tuple[float, ...], ...] = (), targets: tuple[Observation, ...] = (), *,
           info: dict | None = None, legend: bool = True, header: bool = True, pick_region=None,
           pose=None, calibration=None, film_window: WindowLocation | None = None,
           coarse_boxes: Sequence[OverlayBox] | None = None, exposure_gate: bool = False) -> np.ndarray:
    """按画面尺寸缩放标注，显示每个候选和本次选中目标的扎点。"""
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    factor = max(0.5, image.shape[1] / 1280.0)
    show_header = header and (info is not None or (image.shape[1] >= 200 and image.shape[0] >= 150))
    if coarse_boxes is not None:
        if film_window is not None:
            _draw_window_line(image, film_window.inset, (255, 255, 0), max(1, round(image.shape[1] / 1920)))
        _draw_coarse_boxes(image, coarse_boxes, targets, selected, factor)
        if show_header:
            _coarse_header(image, info, factor, Counter(category for _, category in coarse_boxes))
        if legend:
            categories = ("pick", "foreign", "out", "covered", "hard") if exposure_gate else ("pick", "foreign", "out")
            _legend(image, tuple((category.upper(), BOX_COLORS[category]) for category in categories), factor)
        return image
    font_scale = 0.38 * factor
    thickness = max(1, round(factor))
    line_width = max(1, round(2 * factor))
    legend_entries = _COARSE_BASE_LEGEND
    has_hard = False
    for x1, y1, x2, y2 in ignore_regions:
        x1, y1, x2, y2 = map(round, (x1, y1, x2, y2))
        dash = max(4, round(10 * factor))
        for x in range(x1, x2, 2 * dash):
            cv2.line(image, (x, y1), (min(x + dash, x2), y1), (128, 128, 128), 1)
            cv2.line(image, (x, y2), (min(x + dash, x2), y2), (128, 128, 128), 1)
        for y in range(y1, y2, 2 * dash):
            cv2.line(image, (x1, y), (x1, min(y + dash, y2)), (128, 128, 128), 1)
            cv2.line(image, (x2, y), (x2, min(y + dash, y2)), (128, 128, 128), 1)
    if pick_region is not None and pose is not None and calibration is not None:
        (xmin, xmax), (ymin, ymax) = pick_region
        normal, plane_point = calibration.plane_normal, calibration.plane_point
        if abs(normal[2]) < 1e-12:
            raise ValueError("工作平面无法按 XY 投影可挑范围")
        corners = np.array([(x, y, plane_point[2] - (normal[0] * (x - plane_point[0]) + normal[1] * (y - plane_point[1])) / normal[2])
                            for x, y in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))])
        camera = (corners - (np.asarray(pose) + calibration.translation)) @ calibration.rotation
        if np.all(camera[:, 2] > 1e-12):
            uv, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), calibration.K, calibration.distortion)
            points = uv.reshape(-1, 2)
            if np.isfinite(points).all() and np.max(np.abs(points)) < 1e7:
                points = np.rint(points).astype(int)
                dash = max(4, round(10 * factor))
                for a, b in zip(points, np.roll(points, -1, axis=0)):
                    visible, start, end = cv2.clipLine((0, 0, image.shape[1], image.shape[0]), tuple(a), tuple(b))
                    if visible:
                        start, end = np.array(start), np.array(end)
                        length = float(np.linalg.norm(end - start))
                        if length:
                            for d in np.arange(0, length, 2 * dash):
                                p1 = start + (end - start) * (d / length)
                                p2 = start + (end - start) * (min(d + dash, length) / length)
                                cv2.line(image, tuple(np.rint(p1).astype(int)), tuple(np.rint(p2).astype(int)), (255, 0, 0), line_width)
    if film_window is not None:
        draw_film_window(image, film_window)
    for observation in observations:
        candidate = getattr(observation, "candidate", None)
        if candidate is None:
            continue
        status = getattr(observation, "status", "other_view")
        if status == "covered":
            legend_entries = COARSE_LEGEND
        elif status == "hard":
            has_hard = True
        color = COLORS.get(status, COLORS["other_view"])
        poly = np.asarray(candidate.polygon, dtype=np.int32)
        if len(poly) >= 3 and observation.status != "other_view":
            layer = image.copy()
            cv2.fillPoly(layer, [poly], color)
            image = cv2.addWeighted(layer, 0.2, image, 0.8, 0)
        x1, y1, x2, y2 = map(round, candidate.bbox)
        if observation.status == "fine_failed":
            dash = max(4, round(10 * factor))
            for x in range(x1, x2, 2 * dash):
                cv2.line(image, (x, y1), (min(x + dash, x2), y1), color, line_width)
                cv2.line(image, (x, y2), (min(x + dash, x2), y2), color, line_width)
            for y in range(y1, y2, 2 * dash):
                cv2.line(image, (x1, y), (x1, min(y + dash, y2)), color, line_width)
                cv2.line(image, (x2, y), (x2, min(y + dash, y2)), color, line_width)
        else:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1 if observation.status == "other_view" else line_width)
        label = LABELS.get(status, "OTHER")
        if observation.reason and observation.status == "rejected":
            label += f" {observation.reason}"
        target_id = getattr(observation, "target_id", None)
        target_tail = str(target_id).split("-")[-1] if target_id else "--"
        label += f" #{target_tail} A={observation.area:.2f}mm2"
        baseline = max(round(28 * factor), y1 - round(6 * factor))
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0]
        left = max(0, min(x1, image.shape[1] - text_width - 1))
        cv2.putText(image, label, (left, baseline), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + max(2, round(2*factor)), cv2.LINE_AA)
        cv2.putText(image, label, (left, baseline), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        for index, target in enumerate(targets, 1):
            if index <= 10 and observation is target:
                cv2.putText(image, str(index), (x1, min(image.shape[0]-1, y1 + round(20*factor))), cv2.FONT_HERSHEY_SIMPLEX, 0.6*factor, (255, 255, 255), line_width)
        point = tuple(map(round, candidate.pick_uv))
        cv2.drawMarker(image, point, color, cv2.MARKER_CROSS, max(7, round(18 * factor)), line_width)
        if observation.status == "out_of_range":
            _chinese(image, "范围外", (x1, y2 + 2), color, max(12, round(20*factor)))
        if observation.status == "fine_failed":
            _chinese(image, "精定位失败", (x1, y2 + 2), color, max(12, round(20*factor)))
        if observation is selected:
            cv2.circle(image, point, max(3, round(6 * factor)), (0, 0, 255), line_width)
    if show_header:
        _coarse_header(image, info, factor)
    if legend:
        if has_hard:
            legend_entries += ((LABELS["hard"], COLORS["hard"]),)
        _legend(image, legend_entries, factor)
    return image


FINE_VIEW_COLOR = (72, 255, 170)  # BGR，亮黄绿


def draw_fine_view(image: np.ndarray, pose: tuple[float, float, float],
                   calibration: Calibration, half_mm: float, *, box_thickness: int | None = None) -> None:
    """在已分配的 BGR 叠加图上画出精定位在工作平面上的搜索范围。"""
    if calibration is None or abs(calibration.plane_normal[2]) < 1e-12:
        return
    try:
        center = pixel_to_module(calibration.K[0, 2], calibration.K[1, 2], pose, calibration)
    except GuardError:
        return
    origin = np.asarray(pose) + calibration.translation
    nx, ny, nz = calibration.plane_normal
    corners = np.array([(center[0] + x, center[1] + y, center[2] - (nx*x + ny*y) / nz)
                        for x, y in ((-half_mm, -half_mm), (half_mm, -half_mm),
                                     (half_mm, half_mm), (-half_mm, half_mm))])
    camera = (corners - origin) @ calibration.rotation
    if np.any(camera[:, 2] <= 1e-12):
        return
    uv, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), calibration.K, calibration.distortion)
    points = uv.reshape(-1, 2)
    if not np.isfinite(points).all() or np.max(np.abs(points)) >= 1e7:
        return
    polygon = np.rint(points).astype(np.int32)
    height, width = image.shape[:2]
    x, y, box_width, box_height = cv2.boundingRect(polygon)
    if x >= width or y >= height or x + box_width <= 0 or y + box_height <= 0:
        return
    if image.dtype == np.uint8 and 0 <= x <= width - box_width and 0 <= y <= height - box_height:
        # 对完整落在画面内的框，仅保存多边形的外接矩形。
        roi = image[y:y + box_height, x:x + box_width]
        original = roi.copy()
        inside = np.zeros((box_height, box_width), np.uint8)
        cv2.fillPoly(inside, [polygon], 255, offset=(-x, -y))
        cv2.convertScaleAbs(image, dst=image, alpha=.65)
        cv2.copyTo(original, inside, roi)
    else:
        outside = np.full((height, width), 255, np.uint8)
        cv2.fillPoly(outside, [polygon], 0)
        dark = cv2.convertScaleAbs(image, alpha=.65)
        cv2.copyTo(dark, outside, image)
    line_width = max(2, round(width / 256)) if box_thickness is None else box_thickness
    cv2.polylines(image, [polygon], True, FINE_VIEW_COLOR, line_width)
    factor = max(.5, width / 1280)
    size = max(12, round(23 * factor))
    x, y = polygon[np.argmin(polygon.sum(axis=1))]
    _chinese(image, f"精定位视野 {2*half_mm:g}×{2*half_mm:g}mm",
             (min(int(x), width - size * 10), int(y) - size - line_width),
             FINE_VIEW_COLOR, size)


def _fine_callout(image, anchor, occupied, size, color, *, point=None):
    """把标签放在候选框外，引线与标记对齐。"""
    left, top, right, bottom = map(round, anchor)
    width, height = size
    u, v = point or ((left + right) // 2, (top + bottom) // 2)
    margin = max(16, height // 2)
    for distance in (margin, 2 * margin, 4 * margin):
        placements = (
            (right + distance, v - height // 2, (right + 2, v), (right + distance - 2, v)),
            (left - distance - width, v - height // 2, (left - 2, v), (left - distance + 2, v)),
            (u - width // 2, bottom + distance, (u, bottom + 2), (u, bottom + distance - 2)),
            (u - width // 2, top - distance - height, (u, top - 2), (u, top - distance + 2)),
        )
        for x, y, start, end in placements:
            box = (x, y, x + width, y + height)
            leader = (*map(min, zip(start, end)), *map(max, zip(start, end)))
            if (0 <= x and box[2] < image.shape[1] and 0 <= y and box[3] < image.shape[0]
                    and not any(boxes_intersect(box, other) or boxes_intersect(leader, other)
                                for other in occupied)):
                cv2.line(image, start, end, color, 1, cv2.LINE_AA)
                return box
    return None


def render_fine(image: np.ndarray, observations: list[Observation], result: object,
                pose: tuple[float, float, float], calibration: Calibration, half_mm: float,
                *, info: dict | None = None, coarse_uv: tuple[float, float] | None = None,
                film_window: WindowLocation | None = None, foreign_display: bool = False,
                foreign_boxes: Sequence[OverlayBox] | None = None) -> np.ndarray:
    """投影工作面精定位框，标出选中轮廓与裁剪后的新扎点。"""
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    pick = None
    if result.pick_uv is not None:
        x, y = pick = tuple(map(round, result.pick_uv))
        center = np.s_[max(0, y - 3):max(0, y + 3), max(0, x - 3):max(0, x + 3)]
        clear_pixels = output[center].copy()
    draw_fine_view(output, pose, calibration, half_mm, box_thickness=2)
    if film_window is not None:
        draw_film_window(output, film_window, line_width=2)
    factor = max(.5, image.shape[1] / 1280)
    simplified = foreign_display and film_window is not None
    target_bbox = result.candidate.bbox if result.candidate is not None else None
    selected_bbox = target_bbox if result.status == "ok" else None
    for obs in observations:
        if obs.candidate is None:
            continue
        if simplified and (obs.status in ("rejected", "other_view") or
                           (foreign_boxes is not None and obs.status == "eligible") or
                           (obs.candidate is result.candidate and result.status == "ok")):
            continue
        bbox = tuple(map(round, obs.candidate.bbox))
        cv2.rectangle(output, bbox[:2], bbox[2:], COLORS.get(obs.status, COLORS["other_view"]), 2)
    if simplified:
        boxes = [(bbox, category) for bbox, category in foreign_boxes or ()
                 if selected_bbox is None or not boxes_intersect(selected_bbox, bbox)]
        if selected_bbox is not None:
            boxes.append((selected_bbox, "pick"))
        _draw_coarse_boxes(output, boxes, (), None, factor, box_width=2)
    labels = [target_bbox] if target_bbox is not None else []
    if coarse_uv is not None and np.isfinite(coarse_uv).all():
        x, y = coarse = tuple(map(round, coarse_uv))
        if 0 <= x < output.shape[1] and 0 <= y < output.shape[0]:
            gray = (140, 140, 140)
            cv2.circle(output, coarse, 6, gray, 1, cv2.LINE_AA)
            size = max(12, round(14 * factor))
            coarse_box = (x - 6, y - 6, x + 6, y + 6)
            anchor = coarse_box
            if target_bbox is not None and boxes_intersect(coarse_box, target_bbox):
                left, top, right, bottom = target_bbox
                anchor = (min(x - 6, left), min(y - 6, top), max(x + 6, right), max(y + 6, bottom))
            box = _fine_callout(output, anchor, labels, (4 * size + 4, 2 * size), gray, point=coarse)
            if box is not None:
                _chinese(output, "粗拍预估", box[:2], (105, 105, 105), size)
                labels.append(box)
            labels.append(coarse_box)
    if pick is not None:
        x, y = pick
        color = (255, 255, 0)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cv2.line(output, (x + 5 * dx, y + 5 * dy), (x + 13 * dx, y + 13 * dy), color, 2)
        if result.target_xyz is not None:
            text = str(tuple(round(v, 3) for v in result.target_xyz))
            font, thickness = .55 * factor, max(1, round(factor))
            (width, height), descent = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)
            anchor = target_bbox or (x - 13, y - 13, x + 13, y + 13)
            box = _fine_callout(output, anchor, labels, (width + 4, height + descent + 4), color, point=pick)
            if box is not None:
                origin = (box[0] + 2, box[1] + height + 2)
                cv2.putText(output, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font, (32, 32, 32),
                            thickness + 2, cv2.LINE_AA)
                cv2.putText(output, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font, color, thickness, cv2.LINE_AA)
    if info:
        tool1, tool2 = info.get("tool1"), info.get("tool2")
        lines = [str(info.get("attempt_id") or "--"), f"Task_ID={info.get('task_id')}"]
        if tool1 is not None and tool2 is not None:
            lines.append(f"T1={tool1} T2={tool2}")
        else:
            reason = info.get("not_sent_reason") or getattr(result, "status", "unknown")
            lines.append(f"NOT SENT: {reason}")
        panel_width = min(output.shape[1] - 1, max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .55*factor, max(1, round(factor)))[0][0] for text in lines) + round(20*factor))
        mode = _hair_mode_label(info)
        mode_size = max(12, round(18 * factor))
        base_height = round((110 if tool1 is None or tool2 is None else 85) * factor)
        panel_height = min(output.shape[0] - 1, base_height + (2 * mode_size if mode else 0))
        if mode:
            panel_width = min(output.shape[1] - 1, max(panel_width, 6 * mode_size))
        cv2.rectangle(output, (0, 0), (panel_width, panel_height), (32, 32, 32), -1)
        for i, text in enumerate(lines, 1):
            cv2.putText(output, text, (round(10*factor), round(25*i*factor)), cv2.FONT_HERSHEY_SIMPLEX, .55*factor, (255,255,255), max(1,round(factor)), cv2.LINE_AA)
        if tool1 is None or tool2 is None:
            reason = info.get("not_sent_reason") or getattr(result, "status", "unknown")
            reasons = {"fine_empty": "空框", "fine_rejected": "门拒", "fine_point_outside": "点在框外", "fine_out_of_range": "超出可挑范围",
                       "fine_covered": "层下", "fine_hard": "难挑", "ok": "等待下发", "reply_failed": "应答未提交"}
            _chinese(output, f"未下发：{reasons.get(reason, reason)}", (round(10*factor), round(80*factor)), (255,255,255), max(12,round(18*factor)))
        if mode:
            _chinese(output, mode, (round(10 * factor), base_height), (255, 255, 255), mode_size)
    entries = ((f"FINE VIEW {2*half_mm:g}x{2*half_mm:g}mm", FINE_VIEW_COLOR), ("FINE PICK", (255, 255, 0)))
    if simplified and foreign_boxes is not None:
        entries += (("PICK", BOX_COLORS["pick"]), ("FOREIGN", BOX_COLORS["foreign"]))
        if any(category == "out" for _, category in foreign_boxes):
            entries += (("OUT", BOX_COLORS["out"]),)
    _legend(output, entries, factor)
    if pick is not None:
        output[center] = clear_pixels
    return output
