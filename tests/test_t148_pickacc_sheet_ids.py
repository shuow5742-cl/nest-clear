from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nest_clear.pickaccuracy.layout import (
    TRAY_TARGET_CROSS_HALF_MM,
    TRAY_TARGET_MARKER_MM,
    v3_nominal_targets,
    v4_paper_targets,
    v5_paper_targets,
    v6_paper_targets,
)
from nest_clear.record.events import EventRecorder
from nest_clear.workers.tooloffset import ToolOffsetWorker


def render_targets(paper_targets, dictionary_id):
    ppmm = 20
    half = round(TRAY_TARGET_CROSS_HALF_MM * ppmm)
    marker_size = round(TRAY_TARGET_MARKER_MM * ppmm)
    pixels = np.array(list(paper_targets.values())) * [ppmm, -ppmm]
    margin = half + marker_size + ppmm
    centers = np.rint(pixels - pixels.min(axis=0)).astype(int) + margin
    width, height = centers.max(axis=0) + margin
    image = np.full((height, width), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    for index, (x, y) in zip(paper_targets, centers):
        cv2.circle(image, (x, y), round(1.85 * ppmm), 0, 6, cv2.LINE_AA)
        cv2.line(image, (x - half, y), (x + half, y), 0, 2, cv2.LINE_AA)
        cv2.line(image, (x, y - half), (x, y + half), 0, 2, cv2.LINE_AA)
        marker = cv2.aruco.generateImageMarker(dictionary, index, marker_size)
        image[y - half - marker_size:y - half, x + half:x + half + marker_size] = marker
    return image


@pytest.mark.parametrize('session_fields, paper_targets, expected', [
    pytest.param({'kind': 'pickacc', 'sheet': 'v6'}, v6_paper_targets, range(44), id='v6'),
    pytest.param({'kind': 'pickacc', 'sheet': 'v5'}, v5_paper_targets, range(44), id='v5'),
    pytest.param({'kind': 'pickacc', 'sheet': 'v4'}, v4_paper_targets, range(44), id='v4'),
    pytest.param({'kind': 'pickacc', 'sheet': 'v3'}, v3_nominal_targets, (1, 72), id='v3'),
    pytest.param({'kind': 'pickacc', 'sheet': 'v2'}, v4_paper_targets, range(32), id='v2'),
    pytest.param({'kind': 'pickacc'}, v4_paper_targets, range(32), id='missing-sheet'),
    pytest.param({'kind': 'tooloffset', 'sheet': 'v6'}, v6_paper_targets, range(32), id='tooloffset'),
])
def test_worker_detects_valid_ids_for_session_sheet(tmp_path, session_fields, paper_targets, expected):
    layout = paper_targets()
    dictionary = cv2.aruco.DICT_4X4_50
    if session_fields.get('sheet') == 'v3':
        dictionary = cv2.aruco.DICT_4X4_100
        layout = {index: layout[index] for index in (1, 72)}
    image = render_targets(layout, dictionary)
    height, width = image.shape
    context = SimpleNamespace(
        events=EventRecorder(tmp_path),
        calibration=SimpleNamespace(K=np.array([[2000., 0., width / 2], [0., 2000., height / 2], [0., 0., 1.]])),
    )
    session = dict(session_fields, shots=0, engine=SimpleNamespace(current=None))

    result = ToolOffsetWorker().execute({
        'captured': (image, {}), 'context': context, 'session': session, 'task_id': 1,
    })

    assert sorted(target.index for target in result['targets']) == list(expected)
