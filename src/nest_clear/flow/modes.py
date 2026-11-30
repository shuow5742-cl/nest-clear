"""主程序工作模式及允许的切换规则，不依赖设备或行为树。"""

from enum import Enum

from nest_clear.guard import GuardError


class Mode(Enum):
    """区分空闲、挑毛和两把工具各自的对刀会话。"""

    IDLE = "空闲"
    PICKING = "挑毛中"
    CAMERA_CALIBRATING = "相机标定中"
    TOOL_OFFSET = "工具偏移标定中"
    DEPTH_CALIB = "下针深度标定中"
    PICK_ACCURACY = "挑取精度标定中"
    AUTO_BASELINE = "对刀基准自动建立中"
    BASELINE = "对刀基准建立中"
    CALIBRATING_1 = "对刀中(工具1)"
    CALIBRATING_2 = "对刀中(工具2)"


_ALLOWED = {
    Mode.IDLE: frozenset((Mode.PICKING, Mode.CALIBRATING_1, Mode.CALIBRATING_2, Mode.CAMERA_CALIBRATING, Mode.TOOL_OFFSET, Mode.PICK_ACCURACY, Mode.DEPTH_CALIB, Mode.BASELINE, Mode.AUTO_BASELINE)),
    Mode.DEPTH_CALIB: frozenset((Mode.IDLE,)),
    Mode.AUTO_BASELINE: frozenset((Mode.IDLE,)),
    Mode.BASELINE: frozenset((Mode.IDLE,)),
    Mode.CAMERA_CALIBRATING: frozenset((Mode.IDLE,)),
    Mode.TOOL_OFFSET: frozenset((Mode.IDLE,)),
    Mode.PICK_ACCURACY: frozenset((Mode.IDLE,)),
    Mode.PICKING: frozenset((Mode.IDLE,)),
    Mode.CALIBRATING_1: frozenset((Mode.IDLE,)),
    Mode.CALIBRATING_2: frozenset((Mode.IDLE,)),
}


def transition(current: Mode, target: Mode) -> Mode:
    """检查一次实际模式切换；非法切换交由调用方记录和处理。"""
    if not isinstance(current, Mode) or not isinstance(target, Mode) or target not in _ALLOWED[current]:
        raise GuardError(
            "MODE-TRANSITION",
            f"不允许从 {current} 切换到 {target}",
            "工作模式",
            "先结束当前挑毛或对刀会话，再开始新会话。",
        )
    return target
