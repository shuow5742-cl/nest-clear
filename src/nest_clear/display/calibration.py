"""标定关键帧的左右窗映射。"""

VIEWS = {
    'front': ('cam1', '正面'),
    'side': ('cam2', '侧面'),
}


def calibration_publisher(owner):
    publisher = getattr(owner, 'publisher', None)
    if publisher is not None and getattr(publisher, 'enabled', True):
        return publisher
    return None


def publish_view(publisher, view, image, title, batch_id):
    camera, label = VIEWS[view]
    publisher.publish(camera, image, title=f'{title} {label}', batch_id=batch_id)


def publish_pair(publisher, images, title, batch_id):
    for view in VIEWS:
        publish_view(publisher, view, images[view], title, batch_id)
