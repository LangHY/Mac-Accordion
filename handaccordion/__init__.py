"""HandAccordion: MacBook 屏幕角度 + 键盘模拟手风琴。

传感器链路:
  lid angle sensor (las) --root+wake--> 30Hz 角度 --> 风箱模型 --> 合成器音量
  无 root 时降级为 hidapi 1Hz 读取 (体验下降但仍可玩)。
"""

__version__ = "0.1.0"
