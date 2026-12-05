"""Keep default configuration calibration paths private to each test."""
import os
from pathlib import Path
import shutil

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'config/calibration/examples'

# 自测进程（含子进程）关键帧推送只允许本机地址，绝不推到现场电气上位机。
os.environ['NEST_CLEAR_IMAGE_PUSH_LOOPBACK_ONLY'] = '1'


@pytest.fixture
def legacy_station_scales(monkeypatch):
    """Use the old station camera scales for replays and fixed-scale simulations."""
    from calibration_fixtures import LEGACY_STATION_UM_PER_PX
    from nest_clear.flow import auto_baseline, calibration, tool_offset

    view_settings = calibration.view_settings

    def legacy_view_settings():
        return {
            **view_settings(),
            'main_um_per_px': LEGACY_STATION_UM_PER_PX['front'],
            'aux_um_per_px': LEGACY_STATION_UM_PER_PX['side'],
        }

    for module in (auto_baseline, calibration, tool_offset):
        monkeypatch.setattr(module, 'view_settings', legacy_view_settings)


@pytest.fixture
def calibration_dir(tmp_path_factory):
    """A writable copy of the repository's placeholder calibration templates."""
    directory = tmp_path_factory.mktemp('test_calibration')
    shutil.copytree(EXAMPLES, directory, dirs_exist_ok=True)
    camera = directory / 'camera.yaml'
    data = yaml.safe_load(camera.read_text())
    # At scan Z=-3 this synthetic geometry gives 26.2 µm/px.
    data['translation'][2] = 125.1968
    camera.write_text(yaml.safe_dump(data))
    return directory


@pytest.fixture(autouse=True)
def isolate_default_calibration(calibration_dir, tmp_path_factory, monkeypatch):
    """Redirect default paths while leaving explicitly supplied test paths intact."""
    import nest_clear.baseline.preparation as preparation
    import nest_clear.devices.calib_cameras as calib_cameras
    import nest_clear.devices.tooltip_camera_store as tooltip_camera_store

    runs_dir = tmp_path_factory.mktemp('test_runs')
    original = yaml.safe_load

    def load(stream):
        data = original(stream)
        if isinstance(data, dict) and isinstance(data.get('vision'), dict) and isinstance(data.get('tool_calibration'), dict):
            vision = data['vision']
            tool = data['tool_calibration']
            record = data.get('record')
            source = getattr(stream, 'name', None)
            is_default_config = source is not None and Path(source).resolve() == ROOT / 'config/nest_clear.yaml'
            if vision.get('calibration') == 'config/calibration/camera.yaml' or (
                vision.get('calibration') == 'calibration/camera.yaml' and is_default_config
            ):
                vision['calibration'] = str(calibration_dir / 'camera.yaml')
            if tool.get('directory') == 'config/calibration':
                tool['directory'] = str(calibration_dir)
            if isinstance(record, dict) and record.get('directory') == 'runs' and is_default_config:
                record['directory'] = str(runs_dir)
        return data

    monkeypatch.setattr(yaml, 'safe_load', load)

    original_load_settings = tooltip_camera_store.load_settings
    default_tooltip_settings = ROOT / 'config/calibration/tooltip_cameras.yaml'

    def isolated_load_settings(path):
        if Path(path).resolve() == default_tooltip_settings:
            path = calibration_dir / 'tooltip_cameras.yaml'
        return original_load_settings(path)

    for module in (tooltip_camera_store, calib_cameras, preparation):
        monkeypatch.setattr(module, 'load_settings', isolated_load_settings)


@pytest.fixture(autouse=True)
def isolate_default_video_discovery(tmp_path, monkeypatch):
    """Keep implicit V4L discovery away from host devices and sysfs."""
    from nest_clear.devices import v4l2_enum

    by_path = tmp_path / 'empty-by-path'
    sys_class = tmp_path / 'empty-video4linux'
    by_path.mkdir()
    sys_class.mkdir()
    monkeypatch.setattr(v4l2_enum.enumerate_capture_devices, '__defaults__', (by_path,))
    monkeypatch.setattr(v4l2_enum.usb_ids, '__defaults__', (sys_class,))
    monkeypatch.setattr(v4l2_enum.resolve_tooltip_roles, '__kwdefaults__',
                        {'directory': by_path, 'sys_class': sys_class})


@pytest.fixture
def calibrated_default_chain(calibration_dir):
    """Opt in to complete synthetic calibration for tests of production workflows."""
    from calibration_fixtures import seed_chain

    camera = calibration_dir / 'camera.yaml'
    data = yaml.safe_load(camera.read_text())
    data['placeholder'] = False
    camera.write_text(yaml.safe_dump(data))
    seed_chain(calibration_dir, camera, ((0., 0., 0.), (0., 0., 0.)))
    return calibration_dir
