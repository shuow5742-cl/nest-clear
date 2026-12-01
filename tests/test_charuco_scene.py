import cv2
import numpy as np
import pytest
from types import SimpleNamespace

from sim.charuco_scene import (CharucoScene, SimulatedCharucoCamera, K, DISTORTION, ROTATION,
                               BOARD_ORIGIN, BOARD_ROTATION)
from nest_clear.camcal.session import _board


@pytest.mark.parametrize('pose', [(0, 0, 110), (15, -15, 110), (-10, 10, 105)])
def test_rendered_corners_match_projection(pose):
    scene = CharucoScene()
    image = scene.render(pose)
    assert image.shape == (3036, 4024)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(_board(scene.config)).detectBoard(image)
    assert ids is not None and len(ids) > 50
    points = _board(scene.config).getChessboardCorners()[ids.ravel()]
    camera_points = (points @ BOARD_ROTATION.T + BOARD_ORIGIN - pose) @ ROTATION
    expected = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), K, DISTORTION)[0].reshape(-1, 2)
    assert np.max(np.linalg.norm(corners.reshape(-1, 2) - expected, axis=1)) < .1


def test_simulated_camera_uses_stable_feedback_when_physical_pose_is_unavailable():
    camera = SimulatedCharucoCamera.__new__(SimulatedCharucoCamera)
    camera.plc = SimpleNamespace()
    samples = iter([(4., 0., 110.), (.1, 0., 110.), (-.1, 0., 110.)] + [(0., 0., 110.)] * 4)

    def read(address, count):
        assert (address, count) == (40911, 3)
        return next(samples)

    camera.io = SimpleNamespace(contract={'actual_x': SimpleNamespace(address=40911)},
                                read_real32_block=read)
    camera.scene = SimpleNamespace(render=lambda xyz, **kwargs: tuple(xyz))
    camera.frames = 0
    camera.glare_frames = camera.overexposed_frames = set()
    assert camera.snapshot() == (0., 0., 110.)
    assert next(samples, None) is None
    camera.plc.physical_xyz = (3., 5., 100.)
    assert camera.snapshot() == camera.plc.physical_xyz
