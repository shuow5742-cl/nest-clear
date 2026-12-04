"""裸露筛选开关，复用菲林模式的活动盘登记。"""
from .film_mode import may_change_mode as may_change_mode
from .film_mode import tray_active as tray_active
from .tray_mode import TrayLockedMode

MODE = TrayLockedMode('exposure_gate', '裸露筛选模式')
read_mode = MODE.read
write_mode = MODE.write
mode_lock = MODE.lock
start_tray = MODE.start_tray
