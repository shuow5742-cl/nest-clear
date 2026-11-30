"""稳定实时坐标采样和非阻塞设备调用，共用于标定与对刀流程。"""

import time

from autoweaver.motion_policy.nodes.node import Status, TreeNode

from nest_clear.comm.position import PositionSettleResult, PositionSettler, settle_params_from_config
from .leaves import CallWorker


class DeviceSampling(TreeNode):
    def start_call(self, target, payload, result):
        """发起非阻塞 Worker 调用。"""
        self.call = CallWorker(self.ctx.board, target, payload, result, name=f'{self.name}设备调用')
        self.call.set_blackboard(self._blackboard)

    def tick_call(self):
        """推进一次 Worker 调用。"""
        status = self.call.tick(self.snapshot, self.tick_ctx)
        if status != Status.RUNNING:
            self.call = None
        return status

    def begin_settle(
        self,
        *,
        interval_s: float | None = None,
        samples: int | None = None,
        jitter_mm: float | None = None,
        timeout_s: float | None = None,
        target=None,
        tol_mm: float | None = None,
        axes: tuple[int, ...] = (0, 1, 2),
        timeout_statistic: str = 'mean',
        clock=time.monotonic,
    ) -> PositionSettler:
        """初始化一次非阻塞稳定坐标读取会话。"""
        base = settle_params_from_config(getattr(self.ctx, 'config', None))
        settler = PositionSettler(
            interval_s=base['interval_s'] if interval_s is None else interval_s,
            samples=base['samples'] if samples is None else samples,
            jitter_mm=base['jitter_mm'] if jitter_mm is None else jitter_mm,
            timeout_s=base['timeout_s'] if timeout_s is None else timeout_s,
            target=target,
            tol_mm=tol_mm,
            axes=axes,
            timeout_statistic=timeout_statistic,
            clock=clock,
        )
        self._settler = settler
        self.last_settle = None
        return settler

    def step_settle(self, result_key: str = 'stable_actual') -> PositionSettleResult | None:
        """推进一次非阻塞稳定坐标读取，稳定或超时返回 PositionSettleResult。"""
        settler: PositionSettler = self._settler
        now = settler.clock()
        if self.call:
            status = self.tick_call()
            if status == Status.FAILURE:
                raise ValueError('读取实时坐标失败：' + str(self._blackboard.read('error')))
            if status == Status.RUNNING:
                return None
            value = self._blackboard.read(result_key)
            res = settler.add_sample(value, now=settler.clock())
            if res is not None:
                self.last_settle = res
                self._settler = None
                return res
            return None
        timed = settler.check_timeout(now)
        if timed is not None:
            self.last_settle = timed
            self._settler = None
            return timed
        if settler.ready_to_sample(now):
            self.start_call('plc', {'operation': 'actual'}, result_key)
        return None

    def settle(self, target=None, tol_mm: float | None = None):
        """非阻塞滑动窗口等待 PLC 实时坐标稳定，稳定返回 xyz 均值，超时返回 False。"""
        if getattr(self, '_settler', None) is None:
            cfg = self.settle_config
            n = int(cfg['settle_samples'])
            window_s = float(cfg['settle_window_s'])
            interval_s = window_s / max(1, n - 1)
            timeout_s = float(cfg.get('arrival_timeout_s', max(window_s * 3.0, 0.25)))
            self.begin_settle(
                interval_s=interval_s,
                samples=n,
                jitter_mm=float(cfg['jitter_tol_mm']),
                timeout_s=timeout_s,
                target=target,
                tol_mm=tol_mm if target is not None else None,
            )
        res = self.step_settle('stable_actual')
        if res is None:
            return None
        if res.timed_out:
            return False
        return res.xyz
