"""标准尖测量接口。正、侧面均以毫米报告工具尖到标准尖顶部的竖直间隙。"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ConeGap:
    mm: float | None
    reason: str = ''


@dataclass(frozen=True)
class ConeClearance:
    front: ConeGap
    side: ConeGap

    @property
    def difference_mm(self):
        if not all(gap.mm is not None and math.isfinite(gap.mm) for gap in (self.front, self.side)):
            return None
        return abs(self.front.mm - self.side.mm)

    def minimum(self, tolerance_mm):
        delta = self.difference_mm
        if delta is None:
            missing = [f'{label}：{gap.reason or "无标准尖间隙"}' for label, gap in
                       (('正面', self.front), ('侧面', self.side))
                       if gap.mm is None or not math.isfinite(gap.mm)]
            raise ValueError('；'.join(missing))
        if delta > tolerance_mm + 1e-9:
            raise ValueError(f'两路标准尖间隙不一致（相差 {delta:.3f}mm，允许 {tolerance_mm:g}mm）')
        return min(self.front.mm, self.side.mm)


def measure_ref_cone(frames, tip_detections, mm_per_px) -> ConeClearance:
    """接收双路最新帧序列、双路针尖检测及各路竖直比例尺。

    检测字典含中值 uv，比例尺可由该路 Z 雅可比列或相机标定给出。
    上线识别器前保持闭锁。调用方须检查两路结果及一致性。
    """
    missing = ConeGap(None, '标准尖识别未就绪')
    return ConeClearance(missing, missing)
