"""纯 Python 针尖显示迟滞。只为画面和状态条保留上次读数。"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

HOLD_TEXT = '暂未识别'
HOLD_FG = '#667085'


@dataclass(frozen=True)
class TipDisplayConfig:
    loss_frames: int = 5
    loss_timeout_s: float = 0.5

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or values.keys() - {'loss_frames', 'loss_timeout_s'}:
            raise ValueError('tip_display 须为已知显示参数映射')
        cfg = cls(**values)
        if type(cfg.loss_frames) is not int or cfg.loss_frames < 1:
            raise ValueError('loss_frames 须为正整数')
        if (type(cfg.loss_timeout_s) not in (int, float) or not math.isfinite(cfg.loss_timeout_s)
                or cfg.loss_timeout_s <= 0):
            raise ValueError('loss_timeout_s 须为有限正数')
        return cfg


class TipDisplay:
    def __init__(self, config=TipDisplayConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self.last = None
        self.losses = 0
        self.first_loss = None

    def observe(self, values, *, frames=None, now=None):
        """Record each distinct observation. A batch may supply its per-frame hits."""
        now = time.time() if now is None else now
        if values.get('tip_uv') is not None:
            self.last = dict(values)
            self.losses = 0
            self.first_loss = None
            return None

        for frame_time, uv in frames if frames is not None else [(now, None)]:
            if uv is not None:
                self.losses = 0
                self.first_loss = None
            else:
                self.losses += 1
                if self.first_loss is None:
                    self.first_loss = frame_time
        if self.last is None:
            return None
        # A batch with a final hit may still lack a usable median.
        if self.first_loss is None:
            self.first_loss, self.losses = now, 1
        if self.losses >= self.config.loss_frames:
            return None
        hold = {'until': self.first_loss + self.config.loss_timeout_s, 'values': self.last}
        return hold if active_hold(hold, now=now) else None


def active_hold(hold, *, now=None):
    if not isinstance(hold, dict) or not isinstance(hold.get('until'), (int, float)):
        return None
    return hold if (time.time() if now is None else now) < hold['until'] else None


def hold_image_path(path):
    path = Path(path)
    return path.with_suffix('.hold' + path.suffix)


def hold_state_path(path):
    return Path(path).with_suffix('.hold.json')


def publish_hold_deadline(path, hold):
    path = hold_state_path(path)
    if hold:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'until': hold['until']}), encoding='utf-8')
        temporary.replace(path)
    else:
        path.unlink(missing_ok=True)


def display_frames(frame_uvs, capture_times):
    """Translate camera monotonic exposure times to the UI's wall-clock deadline."""
    now = time.time()
    if not capture_times or len(frame_uvs) != len(capture_times):
        return [(now, uv) for uv in frame_uvs]
    offset = now - time.monotonic()
    return [(offset + stamp, uv) for stamp, uv in zip(capture_times, frame_uvs)]
