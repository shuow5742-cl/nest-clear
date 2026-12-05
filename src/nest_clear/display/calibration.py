"""标定关键帧的左右窗映射。"""

import cv2
import numpy as np


def _status_image(text, color):
    image = np.full((128, 384, 3), 28, dtype=np.uint8)
    cv2.putText(image, text, (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.7, color, 3, cv2.LINE_AA)
    image.flags.writeable = False
    return image


_PASSED = _status_image('PASS', (130, 230, 140))
_FAILED = _status_image('FAIL', (130, 130, 245))


VIEWS = {
    'front': ('cam1', '正面'),
    'side': ('cam2', '侧面'),
}


def calibration_publisher(owner):
    publisher = getattr(owner, 'publisher', None)
    if publisher is not None and getattr(publisher, 'enabled', True):
        return publisher
    return None


def publish_view(publisher, view, image, title, batch_id, *, final=False):
    camera, label = VIEWS[view]
    publisher.publish(camera, image, title=f'{title} {label}', batch_id=batch_id, final=final)


def publish_pair(publisher, images, title, batch_id, *, final=False):
    for view in VIEWS:
        publish_view(publisher, view, images[view], title, batch_id, final=final)


def publish_result(owner, title, batch_id, *, passed, image=None, camera='main'):
    """沿用现成结果图，无图时用状态图；标题携带实际业务结论。"""
    publisher = calibration_publisher(owner)
    if publisher is not None:
        if image is None:
            image = _PASSED if passed else _FAILED
        publisher.publish(camera, image, title=title, batch_id=batch_id, final=True)
