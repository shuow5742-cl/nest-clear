"""主程序与界面共用的显示文案和数值格式。"""


def format_number(value, digits=3, *, signed=False):
    """四舍五入后将负零显示为正零。"""
    return format(float(value), f'{"+" if signed else ""}z.{digits}f')


def pick_z_fallback_notice(tool, *, calibrated=False):
    detail = '的挑取精度标定下针 Z 未启用' if calibrated else ' 尚无挑取精度标定的下针 Z'
    return f'提示：工具{tool}{detail}，主流程暂用 pick_depth_z'
