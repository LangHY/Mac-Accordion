"""风箱物理模型: 屏幕角速度 -> 气囊 -> 音量包络。

三层结构 (模仿真实手风琴的风箱):
  1. 角速度 vel (deg/s): 开合屏幕越快, "拉风箱"越用力;
     推与拉都出声 -> 取绝对值 (真实手风琴同)
  2. 气囊 air (0..1): 充气 fill_rate / 漏气 leak_rate 的积分;
     停止动作后空气慢慢漏掉, 音量自然衰减, 如同松开风箱
  3. 包络 bellows (0..1): 对 air 做非对称指数平滑;
     rise_a 小 -> 起音快, fall_a 大 -> 收音慢 (簧片余振感)

默认参数取自 MacacaGames/MacbookAccordion (MIT) 的调优结果。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass
class BellowsParams:
    vel_max: float = 80.0    # 满速角速度 (deg/s), 归一化上限 (降低=更灵敏)
    deadzone: float = 0.010  # 死区: 归一化强度低于此视为静止 (滤手抖/传感器噪声)
    fill_rate: float = 3.0   # 充气速率 (1/s)
    leak_rate: float = 0.12  # 漏气速率 (1/s), 停止开合后空气衰减的速度
    rise_a: float = 0.70     # 包络上升平滑系数 (越大越缓)
    fall_a: float = 0.96     # 包络下降平滑系数 (越大余音越长)


class Bellows:
    """状态机: 每帧 update() 一次, `bellows` 属性即当前气流包络 (0..1)。

    两种喂法:
      update(angle, ts)   —— lid 路径: 内部对角度做差分求角速度;
                             angle=None 表示本帧无新样本 (角速度视为 0)
      update_vel(vel)     —— gyro 路径: 直接给角速度 (deg/s), 如三轴模长
    """

    def __init__(self, params: BellowsParams | None = None):
        self.p = params or BellowsParams()
        self.vel = 0.0          # 最近角速度 (deg/s, 带符号; 正=屏幕张开)
        self.air = 0.0          # 气囊存量 0..1
        self.bellows = 0.0      # 输出包络 0..1
        self._prev_angle: float | None = None
        self._prev_ts = 0.0
        self._last_now = time.monotonic()

    def update(self, angle: float | None, ts: float, now: float | None = None) -> float:
        if angle is not None:
            if self._prev_angle is not None and ts > self._prev_ts:
                self.vel = (angle - self._prev_angle) / (ts - self._prev_ts)
            self._prev_angle, self._prev_ts = angle, ts
        else:
            self.vel = 0.0
        return self._integrate(now)

    def update_vel(self, vel: float, now: float | None = None) -> float:
        self.vel = vel
        return self._integrate(now)

    def _integrate(self, now: float | None = None) -> float:
        if now is None:
            now = time.monotonic()
        dt = max(1e-4, now - self._last_now)
        self._last_now = now

        p = self.p
        b_raw = min(1.0, abs(self.vel) / max(1e-6, p.vel_max))
        if b_raw < p.deadzone:
            b_raw = 0.0
        self.air = max(0.0, min(1.0, self.air + (b_raw * p.fill_rate - p.leak_rate) * dt))

        # 非对称平滑: 上升用 rise_a, 下降用 fall_a。
        # 系数按 dt 归一化 (指数衰减的时间连续形式), 帧率无关:
        # 参考实现的系数隐含 60fps 假设, 直接照搬会在帧率波动时行为漂移。
        a = p.rise_a if self.air > self.bellows else p.fall_a
        a_eff = a ** (dt * 60.0)
        self.bellows = self.bellows * a_eff + self.air * (1.0 - a_eff)
        return self.bellows

    @staticmethod
    def gyro_speed(gyro: tuple[float, float, float]) -> float:
        """三轴角速度模长 (deg/s) —— gyro 路径的风箱强度来源。"""
        return math.sqrt(gyro[0] ** 2 + gyro[1] ** 2 + gyro[2] ** 2)
