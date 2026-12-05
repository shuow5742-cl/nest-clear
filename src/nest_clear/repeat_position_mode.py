"""与菲林共用盘登记和切换锁的重复定位开关。"""
import json
from pathlib import Path

from nest_clear.film_mode import (
    _write_state, may_change_mode as may_change_mode, mode_lock as mode_lock,
    read_mode as film_enabled, tray_active as tray_active,
)


def state_path(root):
    return Path(root) / 'state' / 'repeat_position.json'


def read_mode(root):
    try:
        value = json.loads(state_path(root).read_text(encoding='utf-8'))
        if not isinstance(value, dict) or type(value.get('enabled')) is not bool:
            raise ValueError
    except FileNotFoundError:
        return False
    except ValueError as exc:
        raise ValueError('重复定位测试状态 state/repeat_position.json 无效，请检查 enabled 是否为布尔值。') from exc
    return value['enabled']


def write_mode(root, enabled):
    """在菲林模式锁内写入，确保开盘与开关切换互斥。"""
    if type(enabled) is not bool:
        raise ValueError('重复定位测试开关须为布尔值。')
    if enabled and not film_enabled(root):
        raise ValueError('重复定位测试依赖菲林片识别，请先开启主流程测试模式（菲林片）。')
    _write_state(state_path(root), {'enabled': enabled})
