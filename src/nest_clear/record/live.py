import logging
import os

import cv2

from nest_clear.baseline.tip_display import hold_image_path, publish_hold_deadline
from nest_clear.paths import live_image_file

logger = logging.getLogger(__name__)


def write_live(root, name, image, *, held=False, quality=None):
    try:
        path = live_image_file(root, name)
        if held:
            path = hold_image_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        params = [] if quality is None else [cv2.IMWRITE_JPEG_QUALITY, quality]
        ok, data = cv2.imencode('.jpg', image, params)
        if not ok:
            raise ValueError('JPEG 编码失败')
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(data.tobytes())
        os.replace(tmp, path)
        return True
    except Exception:
        logger.exception('写实时图片失败')
        return False


def write_tip_images(root, name, image, *, held_image=None, hold=None, quality=None):
    path = live_image_file(root, name)
    use_hold = held_image is not None and write_live(root, name, held_image, held=True, quality=quality)
    if use_hold:
        try:
            publish_hold_deadline(path, hold)
        except OSError:
            logger.exception('写针尖保持状态失败')
    write_live(root, name, image, quality=quality)
    if not use_hold:
        try:
            publish_hold_deadline(path, None)
        except OSError:
            logger.exception('清除针尖保持状态失败')
