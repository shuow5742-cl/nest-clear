"""用低优先级子进程记录裸露筛选的影子判定。"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from types import SimpleNamespace

import cv2

from . import exposure_gate


def _initialize():
    """降低影子进程优先级，并限制 OpenCV 并行度。"""
    os.nice(19)
    cv2.setNumThreads(1)


def _judge_frame(frame, crops, um_per_px, cfg):
    """在子进程调用同步判定，返回同样的影子记录字段。"""
    decisions = []
    for identity, roi in crops:
        image, polygon = roi
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 and image.size else image
        verdict, features = exposure_gate.judge(gray, SimpleNamespace(polygon=polygon), um_per_px, cfg)
        decisions.append(exposure_gate.decision(identity, verdict, features, cfg, enabled=False))
    return dict(frame, candidates=decisions)


class ShadowJudge:
    """只保留一帧在途任务，由视觉 worker 串行提交和回收。"""

    def __init__(self):
        self.dropped = 0
        self._executor = None
        self._pending = None
        self._events = deque()
        self._closed = False

    def submit(self, observations, image, um_per_px, cfg, *, frame) -> bool:
        """有上一帧在途时直接丢帧，否则复制候选的小图后提交。"""
        if self._closed:
            return False
        if self._pending is not None:
            if not self._pending[0].done():
                self.dropped += 1
                return False
            self._collect()
            if self._closed:
                return False
        frame = dict(frame)
        try:
            pad = exposure_gate.crop_padding(image.shape, um_per_px, cfg)
            crops = []
            for obs in exposure_gate.eligible_candidates(observations):
                roi = exposure_gate.candidate_crop(image, obs.candidate.polygon, pad)
                if roi is None:
                    # 空轮廓仍需记录为无法测量。
                    roi = image[:0, :0], ()
                crop, polygon = roi
                crops.append((obs.identity, (crop.copy(order="C"), polygon)))
            if not crops:
                self._events.append(("exposure_gate_shadow", dict(frame, candidates=[], dropped=self.dropped)))
                return False
            if self._executor is None:
                self._executor = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"),
                                                     initializer=_initialize)
            self._pending = self._executor.submit(_judge_frame, frame, crops, um_per_px, cfg), frame
            return True
        except Exception as exc:
            self._disable(frame, exc)
            return False

    def _collect(self):
        """只读取已完成的 future。"""
        future, frame = self._pending
        self._pending = None
        try:
            self._events.append(("exposure_gate_shadow", dict(future.result(), dropped=self.dropped)))
        except Exception as exc:
            self._disable(frame, exc)

    def poll(self):
        """立即返回一条已完成事件，或返回 None。"""
        if not self._events and self._pending is not None and self._pending[0].done():
            self._collect()
        return self._events.popleft() if self._events else None

    def _disable(self, frame, exc):
        self.shutdown()
        self._events.append(("exposure_gate_shadow_warning",
                             dict(frame, dropped=self.dropped, reason=f"{type(exc).__name__}: {exc}")))

    def shutdown(self):
        """停止提交并取消尚未开始的任务。"""
        self._closed = True
        executor, self._executor = self._executor, None
        self._pending = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
