"""Synthetic calibration artifacts for tests that enter a gated workflow."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import yaml

from nest_clear.pickaccuracy.store import save as save_pick
from nest_clear.tooloffset.store import save_result
from nest_clear.tooltip.core import ToolTipBaseline, ViewCalib
from nest_clear.tooltip.store import initialize_tools, save_baseline, save_tools


# Station camera calibration for the 11-29/11-30 field recordings.
LEGACY_STATION_UM_PER_PX = {'front': 12.7, 'side': 13.5}
LEGACY_STATION_MM_PER_PX = {name: scale / 1000.0 for name, scale in LEGACY_STATION_UM_PER_PX.items()}


def write_camera(path, calibration=None):
    if calibration is None:
        example = Path(__file__).resolve().parents[1] / 'config/calibration/examples/camera.yaml'
        data = yaml.safe_load(example.read_text())
        data['placeholder'] = False
    else:
        data = dict(K=calibration.K.tolist(), distortion=calibration.distortion.tolist(),
                    rotation=calibration.rotation.tolist(), translation=calibration.translation.tolist(),
                    plane_z=float(calibration.plane_z), placeholder=calibration.placeholder)
    path.write_text(yaml.safe_dump(data))
    return path


def references(camera, tool):
    return dict(camera_calibration_sha256=sha256(camera.read_bytes()).hexdigest(),
                tool_offset_lineage_id=f'test-offset-{tool}', baseline_chain_id=f'test-baseline-{tool}')


def seed_offset(directory, camera, tool, xyz):
    tools_path = directory / 'tools.yaml'
    if not tools_path.exists():
        initialize_tools(tools_path)
    save_tools(tools_path, tool, xyz, source='测试标定')
    ids = references(camera, tool)
    save_result(directory / 'tool_offset.yaml', tool, dict(
        offset_xy_mm=list(xyz[:2]), camera_calibration_sha256=ids['camera_calibration_sha256'],
        lineage_id=ids['tool_offset_lineage_id'],
    ))


def with_chain(baseline, tool):
    return replace(baseline, tool_offset_lineage_id=f'test-offset-{tool}', baseline_chain_id=f'test-baseline-{tool}')


def seed_pick(directory, camera, tool, xyz, z=-5., **fields):
    save_pick(directory / 'pick_compensation.yaml', tool, dict(
        type='constant', constant_xy=[0., 0.], z_type='constant', z_mm=z + xyz[2], z_ref=xyz[2],
        **references(camera, tool),
    ) | fields)


def seed_chain(directory, camera, offsets, *, pick=True, z=-5.):
    for tool, xyz in enumerate(offsets, 1):
        seed_offset(directory, camera, tool, xyz)
        views = tuple(ViewCalib(name, (100., 100.)) for name in ('front', 'side'))
        baseline = with_chain(ToolTipBaseline(f'tool{tool}', (0., 0., 0.), views, xyz), tool)
        save_baseline(baseline, directory / f'tool{tool}_baseline.yaml', tool=tool, source='测试标定')
        if pick:
            seed_pick(directory, camera, tool, xyz, z)
