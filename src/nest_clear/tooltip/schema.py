"""读写带版本号的工具针尖基准 YAML。"""

from pathlib import Path
import yaml
from nest_clear.guard import GuardError

from .core import ToolTipBaseline, ViewCalib


class ToolCalSchemaError(GuardError):
    """基准文件格式或读写错误，兼容原公开异常名称。"""

    def __init__(self, message: str) -> None:
        """记录基准文件错误和现场排查建议。"""
        super().__init__("TOOLTIP-SCHEMA", f"基准文件错误：{message}", "tooltip.schema", "检查基准 YAML 路径、字段、数值和文件权限")


class _Loader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _mapping(loader: _Loader, node: yaml.Node) -> dict:
    """处理针尖标定数据，供对刀流程调用。
       Construct a mapping while validating its keys."""
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ToolCalSchemaError("mapping keys must be strings")
        if key in result:
            raise ToolCalSchemaError(f"duplicate key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _fields(value: object, required: set[str], optional: set[str], context: str) -> None:
    """处理针尖标定数据，供对刀流程调用。
       Validate required and allowed mapping fields."""
    if not isinstance(value, dict):
        raise ToolCalSchemaError(f"{context} must be a mapping")
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing or unknown:
        raise ToolCalSchemaError(
            f"{context}: missing fields {sorted(missing)}; unknown fields {sorted(unknown)}"
        )


def load_baseline(path: str | Path) -> ToolTipBaseline:
    """处理针尖标定数据，供对刀流程调用。
       Read a version 1 baseline; invalid files raise ToolCalSchemaError."""
    try:
        with Path(path).open(encoding="utf-8") as f:
            raw = yaml.load(f, Loader=_Loader)
        _fields(
            raw,
            {"version", "tool_name", "p0", "offset_xyz", "views"},
            {
                "timestamp",
                "note",
                "jacobian_pending",
                "jacobian_measured_at",
                "jacobian_session",
                "jacobian_quality",
                "camera_settings",
                "detector",
                "manual_override",
                "baseline_rule",
                "focus_criteria",
                "ref_cone_uv",
                "ref_cone_frames",
                "tool_offset_lineage_id",
                "baseline_chain_id",
            },
            "baseline",
        )
        if type(raw["version"]) is not int or raw["version"] != 1:
            raise ToolCalSchemaError("version must be 1")
        if not isinstance(raw["views"], list):
            raise ToolCalSchemaError("views must be a list")
        views = []
        for i, v in enumerate(raw["views"]):
            _fields(
                v,
                {"name", "target_uv"},
                {
                    "jacobian",
                    "width_px",
                    "click",
                    "manual_override",
                    "axis_rms_px",
                    "edge_width_px",
                    "override_note",
                    "focus_percent",
                    "focus_peak",
                    "peak_confirmed",
                },
                f"views[{i}]",
            )
            try:
                views.append(ViewCalib(**v))
            except (GuardError, TypeError) as exc:
                raise ToolCalSchemaError(f"views[{i}]: {exc}") from exc
        return ToolTipBaseline(
            raw["tool_name"],
            raw["p0"],
            views,
            raw["offset_xyz"],
            raw.get("timestamp", ""),
            raw.get("note", ""),
            raw.get("jacobian_pending", False),
            raw.get("jacobian_measured_at", ""),
            raw.get("jacobian_session", ""),
            raw.get("detector"),
            raw.get("manual_override", False),
            raw.get("baseline_rule"),
            raw.get("focus_criteria"),
            raw.get("jacobian_quality"),
            ref_cone_uv=raw.get("ref_cone_uv"),
            ref_cone_frames=raw.get("ref_cone_frames"),
            tool_offset_lineage_id=raw.get("tool_offset_lineage_id"),
            baseline_chain_id=raw.get("baseline_chain_id"),
        )
    except (yaml.YAMLError, GuardError, ValueError, TypeError, OSError) as exc:
        raise ToolCalSchemaError(f"{path}: {exc}") from exc


def chain_fields(baseline: ToolTipBaseline) -> dict:
    return {name: value for name in ("tool_offset_lineage_id", "baseline_chain_id")
            if (value := getattr(baseline, name)) is not None}


def ref_cone_fields(baseline: ToolTipBaseline) -> dict:
    """Serialize the optional reference pixels and capture statistics."""
    fields = {}
    if baseline.ref_cone_uv is not None:
        fields["ref_cone_uv"] = {name: list(uv) for name, uv in baseline.ref_cone_uv.items()}
    if baseline.ref_cone_frames is not None:
        fields["ref_cone_frames"] = dict(baseline.ref_cone_frames)
    return fields


def save_baseline(baseline: ToolTipBaseline, path: str | Path) -> None:
    """处理针尖标定数据，供对刀流程调用。
       Write a baseline as version 1 YAML; filesystem errors raise ToolCalSchemaError."""
    raw = {
        "version": 1,
        "tool_name": baseline.tool_name,
        "p0": list(baseline.p0),
        "offset_xyz": list(baseline.offset_xyz),
        "timestamp": baseline.timestamp,
        "note": baseline.note,
        **({"jacobian_pending": True} if baseline.jacobian_pending else {}),
        **({"jacobian_measured_at": baseline.jacobian_measured_at} if baseline.jacobian_measured_at else {}),
        **({"jacobian_session": baseline.jacobian_session} if baseline.jacobian_session else {}),
        **({"jacobian_quality": dict(baseline.jacobian_quality)} if baseline.jacobian_quality else {}),
        **({"detector": baseline.detector} if baseline.detector else {}),
        **({"manual_override": True} if baseline.manual_override else {}),
        **({"baseline_rule": baseline.baseline_rule} if baseline.baseline_rule else {}),
        **({"focus_criteria": dict(baseline.focus_criteria)} if baseline.focus_criteria else {}),
        **ref_cone_fields(baseline),
        **chain_fields(baseline),
        "views": [
            {
                "name": v.name,
                "target_uv": list(v.target_uv),
                "jacobian": [list(row) for row in v.jacobian] if v.jacobian is not None else None,
                **({"width_px": v.width_px} if v.width_px is not None else {}),
                **({"click": v.click} if v.click is not None else {}),
                **({"manual_override": True} if v.manual_override else {}),
                **({"axis_rms_px": v.axis_rms_px} if v.axis_rms_px is not None else {}),
                **({"edge_width_px": v.edge_width_px} if v.edge_width_px is not None else {}),
                **({"override_note": v.override_note} if v.override_note else {}),
                **({"focus_percent": v.focus_percent} if v.focus_percent is not None else {}),
                **({"focus_peak": v.focus_peak} if v.focus_peak is not None else {}),
                **({"peak_confirmed": v.peak_confirmed} if v.peak_confirmed is not None else {}),
            }
            for v in baseline.views
        ],
    }
    try:
        with Path(path).open("w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False)
    except (OSError, yaml.YAMLError) as exc:
        raise ToolCalSchemaError(f"写入基准失败：路径 {path}，原因 {exc}") from exc
