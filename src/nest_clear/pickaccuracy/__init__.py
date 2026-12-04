DEFAULT_FEELER_GAUGE_MM = 0.10


def feeler_instruction(feeler_gauge_mm, button):
    return f'请点动针尖下降，直到 {feeler_gauge_mm:g} mm 塞尺刚好塞不进去，再按【{button}】'
