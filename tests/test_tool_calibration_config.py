"""验证对刀配置及补偿文件的启动预检。"""

from pathlib import Path
import yaml
import pytest

from nest_clear.config import load_config
from nest_clear.guard import GuardError

ROOT = Path(__file__).resolve().parents[1]


def test_missing_tools_uses_placeholder_template(tmp_path: Path) -> None:
    """缺少补偿文件时引导复制占位模板。"""
    data = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text())
    data["tool_calibration"]["directory"] = str(tmp_path)
    path = tmp_path / "config.yaml"
    data["tool_calibration"].pop("max_moves")
    data["tool_calibration"].pop("change_z_min_mm")
    data["tool_calibration"].pop("consistency_relative_ratio")
    data["tool_calibration"]["max_iterations"] = 20
    data["tool_calibration"]["max_total_mm"] = 3.0
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(path).tool_calibration
    assert cfg.max_moves == 60 and cfg.change_z_min_mm == -42.0
    assert cfg.consistency_relative_ratio == 0.10
    assert (tmp_path / "tools.yaml").read_bytes() == (ROOT / "config/calibration/examples/tools.yaml").read_bytes()


@pytest.mark.parametrize("field,value", [("change_z_min_mm", 0), ("change_z_min_mm", float("nan")), ("max_moves", 0), ("max_moves", True), ("tip_tolerance_mm", -1), ("max_condition", 0.5), ("consistency_relative_ratio", -0.01)])
def test_bad_calibration_config(tmp_path: Path, field: str, value: object) -> None:
    """非法迭代次数、容差及质量阈值均在启动前拒绝。"""
    data = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text())
    data["tool_calibration"][field] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match="配置项"):
        load_config(path)


def test_tooloffset_align_clearance_default_and_minimum(tmp_path: Path) -> None:
    data = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text())
    align = data["tool_offset"]["align"]
    align.pop("align_clearance_mm")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    assert load_config(path, require_tools=False).tool_offset["align"]["align_clearance_mm"] == 2.0

    align["align_clearance_mm"] = align["min_gap_mm"]
    path.write_text(yaml.safe_dump(data))
    assert load_config(path, require_tools=False).tool_offset["align"]["align_clearance_mm"] == align["min_gap_mm"]

    align["align_clearance_mm"] = align["min_gap_mm"] - 0.1
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuardError, match=r"tool_offset\.align\.align_clearance_mm") as err:
        load_config(path, require_tools=False)
    assert "min_gap_mm" in err.value.what


def test_ref_tip_side_backend_and_ref_cone_overrides(tmp_path: Path) -> None:
    """tool_offset.ref_tip_side.backend 默认 ref_cone、支持 legacy，ref_cone 支持在两处配置覆盖并做校验。"""
    from nest_clear.tooloffset.ref_tip_side import RefTipSideDetector, resolve_ref_tip_side_config
    from nest_clear.tooltip.ref_cone import RefConeConfig

    cfg_default = load_config(ROOT / "config/nest_clear.yaml", require_tools=False)
    assert cfg_default.tool_offset["ref_tip_side"]["backend"] == "ref_cone"
    assert cfg_default.tool_offset["ref_cone"] == {}
    assert cfg_default.tool_calibration.ref_cone == {}
    assert RefTipSideDetector(cfg_default.tool_offset["ref_tip_side"]).ref_cone_config == RefConeConfig()

    data = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text())
    data["tool_calibration"]["directory"] = str(tmp_path)
    data["tool_offset"]["ref_tip_side"]["backend"] = "legacy"
    data["tool_offset"]["ref_cone"] = {"min_contrast": 38.0, "max_platform_width_px": 42.0}
    data["tool_calibration"]["ref_cone"] = {"min_contrast": 41.0, "roi": [10, 20, 300, 400]}
    path = tmp_path / "override.yaml"
    path.write_text(yaml.safe_dump(data))
    cfg_over = load_config(path)
    assert cfg_over.tool_offset["ref_tip_side"]["backend"] == "legacy"
    assert cfg_over.tool_offset["ref_cone"] == {"min_contrast": 38.0, "max_platform_width_px": 42.0}
    assert cfg_over.tool_calibration.ref_cone == {"min_contrast": 41.0, "roi": (10, 20, 300, 400)}

    resolved_cal = resolve_ref_tip_side_config(
        {"backend": "ref_cone"},
        cfg_over.tool_offset["ref_cone"],
        cfg_over.tool_calibration.ref_cone,
    )
    det_cal = RefTipSideDetector(resolved_cal)
    assert det_cal.ref_cone_config.min_contrast == 41.0
    assert det_cal.ref_cone_config.max_platform_width_px == 42.0
    assert det_cal.ref_cone_config.roi == (10, 20, 300, 400)

    # 非法 backend 与非法 ref_cone 参数均应拒绝
    bad_backend = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text())
    bad_backend["tool_calibration"]["directory"] = str(tmp_path)
    bad_backend["tool_offset"]["ref_tip_side"]["backend"] = "unknown"
    bad_path = tmp_path / "bad_backend.yaml"
    bad_path.write_text(yaml.safe_dump(bad_backend))
    with pytest.raises(GuardError, match="ref_tip_side.backend"):
        load_config(bad_path)

    bad_rc = yaml.safe_load((ROOT / "config/nest_clear.yaml").read_text())
    bad_rc["tool_calibration"]["directory"] = str(tmp_path)
    bad_rc["tool_calibration"]["ref_cone"] = {"min_half_angle_deg": 60.0, "max_half_angle_deg": 30.0}
    bad_rc_path = tmp_path / "bad_rc.yaml"
    bad_rc_path.write_text(yaml.safe_dump(bad_rc))
    with pytest.raises(GuardError, match="ref_cone"):
        load_config(bad_rc_path)
