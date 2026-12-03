"""主程序与界面共用的显示文案和数值格式。"""


def format_number(value, digits=3, *, signed=False):
    """四舍五入后将负零显示为正零。"""
    return format(float(value), f'{"+" if signed else ""}z.{digits}f')
