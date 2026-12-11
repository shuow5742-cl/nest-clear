"""大毛开关，复用主流程的活动盘登记。"""
from .film_mode import may_change_mode as may_change_mode
from .film_mode import tray_active as tray_active
from .tray_mode import TrayLockedMode

MODE = TrayLockedMode("big_hair", "大毛/小毛模式")
read_mode = MODE.read
write_mode = MODE.write
mode_lock = MODE.lock


def start_tray(root) -> str:
    return "big" if MODE.start_tray(root) else "small"
