"""Replay raw main-camera cone frames and save per-frame diagnostics offline.

From the repository root:
    PYTHONPATH=src python tools/eval_reftip_field.py --debug RUN_DIR [RUN_DIR ...]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np

from nest_clear.tooloffset import ref_tip_top_rings as rings
from nest_clear.tooloffset.triangulation import (
    TriangulationConfig,
    TriangulationView,
    check_xy_stability,
    ray_from_pixel,
    triangulate_rays,
)
from nest_clear.vision.geometry import load_calibration

RAW_NAME = re.compile(r"tri_s\d+(?:_a\d+)?_f\d+_raw\.png|s\d+_raw\.png|maincam_\d+us_\d+\.png|frame_\d+_\d+\.\d+\.png")
DETECTOR = rings


def initialize(baseline):
    global DETECTOR
    cv2.setNumThreads(1)
    DETECTOR = rings
    if baseline:
        spec = importlib.util.spec_from_file_location("reftip_baseline", baseline)
        DETECTOR = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = DETECTOR
        spec.loader.exec_module(DETECTOR)
    DETECTOR.set_openblas_single_thread()


def frame_inputs(directory):
    frames = {}
    for log in sorted(directory.rglob("events.jsonl")):
        paths = {p.name: p for p in sorted(log.parent.rglob("tri_*_raw.png"))}
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                triangulation = event.get("triangulation") or {}
                views = (triangulation.get("result") or {}).get("views", [])
                for view in views:
                    for attempt in view.get("attempts", []):
                        for frame in attempt.get("frames", []):
                            if not frame.get("raw_path"):
                                continue
                            name = Path(frame["raw_path"])
                            path = log.parent.joinpath(*name.parts[-3:])
                            if not path.is_file():
                                path = paths.get(name.name)
                            if path is not None:
                                frames[str(path)] = {
                                    "path": str(path), "view": view["index"],
                                    "attempt": attempt["attempt"], "pose": attempt["pose"],
                                    "roi": attempt.get("search_roi"), "recorded": frame,
                                }
    for path in sorted(directory.rglob("*.png")):
        if RAW_NAME.fullmatch(path.name):
            frames.setdefault(str(path), {"path": str(path), "group": str(path.parent.relative_to(directory))})
    return list(frames.values())


def calibration_for(directory, explicit_path, output):
    if explicit_path:
        return load_calibration(explicit_path), hashlib.sha256(explicit_path.read_bytes()).hexdigest()
    meta = directory / "meta.json"
    if not meta.is_file():
        return None, None
    snapshot = json.loads(meta.read_text(encoding="utf-8")).get("calibration", {})
    if not snapshot.get("content"):
        return None, None
    content = snapshot["content"].encode()
    digest = hashlib.sha256(content).hexdigest()
    if snapshot.get("sha256") != digest:
        raise ValueError(f"{meta}: 相机标定快照 SHA-256 不匹配")
    path = output / f"{directory.name}-camera.yaml"
    path.write_bytes(content)
    return load_calibration(path), digest


def trace_detection(detector, image, roi):
    """Record detector locals for either revision without changing its production API."""
    trace = {"crops": [], "crop_scores": []}
    current = []
    points = []

    def profile(frame, event, result):
        if frame.f_globals is not vars(DETECTOR) or event not in ("call", "return"):
            return
        name = frame.f_code.co_name
        loc = frame.f_locals
        if name == "_fit_candidate" and event == "call":
            current.append({"alignments": [], "fits": [], "recovery_scores": []})
        if not current:
            if name == "_collect_and_fit" and event == "return":
                trace.setdefault("candidate_windows", []).extend(loc["crop_candidates"])
            if name == "_candidate_score" and event == "return":
                trace["crop_scores"].append({"uv": loc["tip"], "score": result})
            if name == "_detect_impl" and event == "return":
                for key in ("coarse_centers", "dw_centers"):
                    trace[key] = [(x + loc["rx0"], y + loc["ry0"]) for x, y in loc.get(key, [])]
            return
        entry = current[-1]
        if name == "_joint_align_cone" and event == "return":
            entry["alignments"].append({
                "seed": [loc[k] for k in ("tx0", "ty0", "bx0", "by0")],
                "alignment": result,
                "passes": loc["n_passes"],
                "sector_normalized": loc.get("gradients") is not None,
            })
        if name == "_ring_coherence_score" and event == "return" and frame.f_back.f_code.co_name == "_fit_candidate":
            if entry["alignments"]:
                entry["alignments"][-1].setdefault("coherence", result)
        if name == "_candidate_score" and event == "return":
            entry["recovery_scores"].append({"uv": loc["tip"], "score": result})
        if name == "_fit_individual_rings_and_extrapolate" and event == "return":
            if result is not None:
                entry["fits"].append({
                    "uv": result[0], "extrap_rms_px": result[1], "ring_count": len(result[-1]),
                    "base_center": [loc["bx"] + loc["x0"], loc["by"] + loc["y0"]],
                    "ring_points": points.copy(),
                })
            points.clear()
        if name == "_extract_ring_points_vectorized" and event == "return" and frame.f_back.f_code.co_name == "_fit_individual_rings_and_extrapolate":
            if result is not None and len(result[0]):
                points.append(np.column_stack(result).round(2).tolist())
        if name == "_fit_candidate" and event == "return":
            entry.update({
                "origin": [loc["ox"], loc["oy"]],
                "mask_center": [loc["bx_mask"], loc["by_mask"]],
                "vote_seed": loc.get("vote_seed"),
                "blob_seed": loc.get("blob_seed"),
                "seeds": loc.get("refined_seeds", []),
                "selected_alignment": loc.get("best_align"),
                "selected_score": loc.get("best_align_score"),
                "apex": loc.get("apex"),
                "ring_count": result.ring_count,
                "ring_point_counts": [r.n_points for r in result.rings],
                "base_center": result.cone_center_uv,
                "uv": result.point_uv,
                "extrap_rms_px": result.extrap_rms_px,
            })
            if result.rings:
                circularity = np.mean([r.semi_minor_px / r.semi_major_px for r in result.rings])
                entry["crop_score"] = float(result.ring_count * circularity / (1 + result.extrap_rms_px))
            for alignment in entry["alignments"]:
                if "coherence" in alignment:
                    alignment["score"] = alignment["coherence"] * alignment["alignment"][6] ** 0.5
            for alignment, scored in zip(entry["alignments"], loc.get("alignments", [])):
                alignment["score"] = scored[1]
                alignment["apex_error_px"] = scored[2]
            selected_fit = next((f for f in entry["fits"] if tuple(f["base_center"]) == result.cone_center_uv), None)
            entry["ring_points"] = selected_fit["ring_points"] if selected_fit else []
            for fit in entry["fits"]:
                del fit["ring_points"]
            trace["crops"].append(entry)
            current.pop()

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        result = detector.detect(image, roi=roi)
    finally:
        sys.setprofile(previous)
    trace["selected_crop"] = next(
        (i for i, c in enumerate(trace["crops"]) if result.point_uv is not None and c["uv"] == result.point_uv), None,
    )
    return result, trace


def evaluate(job):
    frame, debug = job
    image = cv2.imread(frame["path"])
    if image is None:
        raise OSError(f"无法读取 {frame['path']}")
    roi = frame.get("roi")
    if roi is None and re.match(r"(tri_s|s\d)", Path(frame["path"]).name):
        h, w = image.shape[:2]
        roi = (round(0.1 * w), round(0.1 * h), round(0.9 * w), round(0.9 * h))
    # Current production configuration defaults, including the disabled platform clamp.
    detector = DETECTOR.RefTipTopRingsDetector({"min_rings": 8} if roi is not None else None)
    if debug and "view" in frame:
        result, trace = trace_detection(detector, image, roi)
    else:
        result, trace = detector.detect(image, roi=roi), None
    return {
        **frame, "roi": roi, "uv": result.point_uv, "ring_count": result.ring_count,
        "extrap_rms_px": result.extrap_rms_px, "base_center": result.cone_center_uv,
        "ring_point_counts": [r.n_points for r in result.rings],
        "elapsed_ms": result.elapsed_ms, "quality": result.quality,
        "diagnostic": result.diagnostic, "trace": trace,
    }


def overlay(row, destination):
    trace = row["trace"]
    anchor = row["base_center"] or row["uv"] or row["median_uv"]
    if not trace or anchor is None:
        return
    image = cv2.imread(row["path"])
    x0, y0 = np.maximum(np.rint(anchor).astype(int) - 185, 0)
    canvas = image[y0:y0 + 370, x0:x0 + 370].copy()
    offset = np.array([x0, y0])

    def mark(uv, color, style):
        center = tuple(np.rint(np.asarray(uv) - offset).astype(int))
        cv2.drawMarker(canvas, center, color, style, 16, 1, cv2.LINE_AA)

    for i, candidate in enumerate(trace["crops"]):
        origin = np.array(candidate["origin"])
        selected = i == trace["selected_crop"]
        if selected:
            for ring in candidate["ring_points"]:
                for point in np.rint(np.asarray(ring) + origin - offset).astype(int):
                    cv2.circle(canvas, tuple(point), 1, (0, 200, 235), -1)
        for seed in candidate["seeds"]:
            mark(np.asarray(seed[:2]) + origin, (255, 100, 40), cv2.MARKER_TILTED_CROSS)
        if candidate["apex"]:
            mark(np.asarray(candidate["apex"]) + origin, (0, 255, 255), cv2.MARKER_STAR)
        if candidate["base_center"]:
            mark(candidate["base_center"], (240, 80, 240), cv2.MARKER_DIAMOND)
        if candidate["uv"]:
            mark(candidate["uv"], (0, 255, 80) if selected else (100, 100, 255), cv2.MARKER_CROSS)
    cv2.imwrite(str(destination), canvas)


def summarize(rows, cal, overlay_directory):
    groups = {}
    for row in rows:
        if "view" in row:
            groups.setdefault((row["view"], row["attempt"]), []).append(row)
    shots, views = {}, {}
    for (view, attempt), group in sorted(groups.items()):
        good = [f for f in group if f["uv"] is not None]
        uv = np.asarray([f["uv"] for f in good])
        median = np.median(uv, axis=0) if len(uv) else None
        std = np.std(uv, axis=0) if len(uv) else None
        distances = np.linalg.norm(uv - median, axis=1) if len(uv) else []
        key = f"s{view:02d}" + (f"_a{attempt}" if attempt > 1 else "")
        shots[key] = {
            "frame_count": len(group), "detected": len(good),
            "within_3px": int(np.count_nonzero(np.asarray(distances) <= 3)),
            "median_uv": median.tolist() if median is not None else None,
            "std_uv": std.tolist() if std is not None else None,
            "std_2d_px": float(np.linalg.norm(std)) if std is not None else None,
        }
        for row in group:
            row["median_uv"] = shots[key]["median_uv"]
            distance = None if row["uv"] is None else float(np.linalg.norm(row["uv"] - median))
            row["distance_from_median_px"] = distance
            recorded = row["recorded"]
            if overlay_directory and (recorded.get("outlier") or (distance is not None and distance > 3)):
                overlay_directory.mkdir(parents=True, exist_ok=True)
                overlay(row, overlay_directory / Path(row["path"]).name)
            if row["trace"]:
                for crop in row["trace"]["crops"]:
                    crop.pop("ring_points", None)  # The overlay already contains the sampled points.
        if cal and median is not None:
            # Mirror production's first-valid-frame outlier rule and keep the first passing attempt.
            cfg = TriangulationConfig()
            retained = uv[np.linalg.norm(uv - uv[0], axis=1) <= 10]
            if len(retained) >= 5 and np.max(np.std(retained, axis=0)) <= cfg.frame_std_max_px:
                center = tuple(np.median(retained, axis=0))
                pose = tuple(group[0]["pose"])
                origin, ray = ray_from_pixel(*center, pose, cal)
                views.setdefault(view, TriangulationView(
                    view, pose, center, tuple(origin), tuple(ray), tuple(np.std(retained, axis=0)),
                    float(np.median([f["quality"] for f in good])),
                ))
    solution = None
    if len(views) >= 2:
        cfg = TriangulationConfig()
        all_views = list(views.values())
        result = triangulate_rays(all_views, cal, max_residual_mm=cfg.max_ray_residual_mm)
        check_xy_stability(result, all_views, cal, cfg.xy_loo_tol_mm)
        solution = {"views": sorted(views), **asdict(result)}
    return shots, solution


def compare_baseline(rows, baseline_path):
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["frames"]
    before = {r["path"]: r for r in baseline}
    groups = {}
    for row in baseline:
        key = (row.get("group"), row.get("view"), row.get("attempt"))
        groups.setdefault(key, []).append(row)
    stable = set()
    # Five adjacent detections with at most 1 px of per-axis scatter indicate
    # a stable original interval. Short recorded batches use all available frames.
    for group in groups.values():
        group.sort(key=lambda r: r["path"])
        count = min(5, len(group))
        if count < 3:
            continue
        for start in range(len(group) - count + 1):
            window = group[start:start + count]
            if all(r["uv"] is not None for r in window) and np.max(np.std([r["uv"] for r in window], axis=0)) <= 1:
                stable.update(r["path"] for r in window)

    for row in rows:
        old = before[row["path"]]
        row["baseline_uv"] = old["uv"]
        row["baseline_stable"] = row["path"] in stable
        row["center_delta_px"] = (
            math.dist(old["uv"], row["uv"]) if old["uv"] is not None and row["uv"] is not None else None
        )
    both = [r for r in rows if r["center_delta_px"] is not None]
    return {
        "before_successes": sum(r["baseline_uv"] is not None for r in rows),
        "after_successes": sum(r["uv"] is not None for r in rows),
        "lost": sum(r["baseline_uv"] is not None and r["uv"] is None for r in rows),
        "stable": len(stable),
        "stable_max_delta_px": max((r["center_delta_px"] for r in both if r["baseline_stable"]), default=None),
        "stable_over_1px": sum(r["baseline_stable"] and r["center_delta_px"] > 1 for r in both),
        "all_over_1px": sum(r["center_delta_px"] > 1 for r in both),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("reports/reftip-field"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--baseline-source", type=Path, help="unchanged detector source from the baseline revision")
    parser.add_argument("--compare-to", type=Path, help="directory of saved baseline JSON reports")
    parser.add_argument("--debug", action="store_true", help="collect candidate traces and render jump frames")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(args.baseline_source,)) as pool:
        for directory in args.directories:
            cal, digest = calibration_for(directory, args.calibration, args.output)
            frames = frame_inputs(directory)
            rows = list(pool.map(evaluate, ((f, args.debug) for f in frames), chunksize=2))
            overlays = args.output / directory.name / "jumps" if args.debug else None
            shots, solution = summarize(rows, cal, overlays)
            report = {
                "directory": str(directory), "calibration_sha256": digest, "shots": shots,
                "triangulation": solution, "profiled": args.debug, "frames": rows,
            }
            if args.compare_to:
                report["comparison"] = compare_baseline(rows, args.compare_to / f"{directory.name}.json")
            (args.output / f"{directory.name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{directory.name}: {len(rows)} frames, {len(shots)} shots", flush=True)


if __name__ == "__main__":
    main()
