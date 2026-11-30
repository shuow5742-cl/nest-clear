"""Synchronous preview handoff before camera-using work."""

from nest_clear.preview.eligibility import MODE_CAMERAS

# Only requests whose branch can capture; mode entry is handled separately.
REQUEST_CAMERAS = {
    1: frozenset({'main'}), 20: frozenset({'main'}), 80: frozenset({'main'}),
    90: frozenset({'main'}), 160: frozenset({'main'}),
    150: frozenset({'main'}), 155: frozenset({'main'}),
    100: frozenset({'front', 'side'}),
    110: frozenset({'front', 'side'}),
}


def close_previews_for(events, cameras, reason, task_id=None, func=None, *, mode=None, retain_for_auto=False):
    """Release previews before business captures; main host can supply a stop callback."""
    cameras = set(cameras)
    stopped = []
    preparation = getattr(events, 'tooltip_preparation', None)
    if preparation and cameras.intersection(('front', 'side')):
        if reason == 'plc_request' and hasattr(preparation, 'runout'):
            preparation.runout.interrupt('被 PLC 请求中断')
        handoff = getattr(preparation, 'handoff_auto', None) if retain_for_auto else None
        stop = handoff or preparation.stop_previews
        stopped.extend(stop(cameras.intersection(('front', 'side'))))
    stop_main = getattr(events, 'stop_main_preview', None)
    if 'main' in cameras and stop_main and stop_main():
        stopped.append('main')
    for camera in stopped:
        events.emit('preview_auto_close', camera=camera, mode=mode, task_id=task_id,
                    func=func, reason=reason)


def close_for_mode(events, mode, task_id=None, func=None):
    close_previews_for(events, MODE_CAMERAS[mode], 'mode_entry', task_id, func, mode=mode)
