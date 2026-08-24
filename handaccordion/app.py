"""主程序: 组装传感器 -> 风箱 -> 键盘 -> 合成器, 附终端实时 UI。

运行: python -m handaccordion  (或安装后 handaccordion)

  首次启动会弹系统管理员窗口拉起 root 传感器 daemon (密码只交给 macOS);
  拒绝授权则自动降级 hidapi 1Hz; 两者皆不可用则使用固定气流。
  终端需要"输入监控"权限 (系统设置 -> 隐私与安全性)。

演奏:
  开合 MacBook 屏幕 = 拉风箱 (音量/气流), 键盘四排 = 音键,
  Shift 松开 +1 八度, Ctrl 松开 -1 八度, Tab 归零, Esc/Ctrl-C 退出。
"""

from __future__ import annotations

import signal
import sys
import threading
import time

import sounddevice as sd

from .bellows import Bellows
from .client import SensorClient
from .keys import Keyboard, midi_to_name
from .synth import AccordionSynth

SAMPLE_RATE = 44100
BLOCK_SIZE = 256     # 音频块 ~5.8ms, 满足实时性
TICK = 0.02          # 主循环 50Hz: 传感器轮询 + 风箱积分
UI_INTERVAL = 0.1    # 终端 UI 10Hz 刷新
FIXED_BELLOWS = 0.65  # 传感器全不可用时的固定气流

BAR_W = 26

MODE_LABEL = {
    "daemon": "root daemon · lid 30Hz + IMU 2400Hz",
    "hidapi": "hidapi 降级 · lid 1Hz (建议授权 root daemon)",
    "none": "传感器不可用 · 固定气流 (仅键盘演奏)",
}


def _bar(v: float) -> str:
    n = int(round(max(0.0, min(1.0, v)) * BAR_W))
    return "█" * n + "░" * (BAR_W - n)


class App:
    def __init__(self):
        self.client = SensorClient()
        self.synth = AccordionSynth(SAMPLE_RATE)
        self.bellows = Bellows()
        self.kb: Keyboard | None = None
        self.quit = threading.Event()
        self._prev_lid_ts = 0.0
        self._prev_gyro_ts = 0.0

    # ---------- 生命周期 ----------

    def run(self) -> int:
        # SIGTERM 默认行为是直接终止 (不跑 finally, shm 会泄漏);
        # 转成 quit 事件, 走正常清理路径
        signal.signal(signal.SIGTERM, lambda *_: self.quit.set())

        print("启动传感器 (首次运行会弹系统管理员窗口, 密码只交给 macOS)…", flush=True)
        mode = self.client.start()
        if mode == "none":
            print("警告: 高频传感器不可用, 使用固定气流 (可当普通键盘乐器演奏)")

        self.kb = Keyboard(
            on_note_on=self.synth.note_on,
            on_note_off=self.synth.note_off,
            on_escape=self.quit.set,
        )
        self.kb.start()

        stream = sd.OutputStream(
            samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1,
            dtype="float32", callback=self._audio_callback)
        stream.start()

        try:
            print("\033[2J\033[?25l", end="")  # 清屏 + 隐藏光标
            last_ui = 0.0
            while not self.quit.is_set():
                self._tick_bellows(mode)
                now = time.monotonic()
                if now - last_ui >= UI_INTERVAL:
                    last_ui = now
                    self._render(mode)
                time.sleep(TICK)
        except KeyboardInterrupt:
            pass
        finally:
            print("\033[?25h", end="", flush=True)  # 恢复光标
            stream.stop()
            stream.close()
            self.kb.stop()
            self.client.stop()
        return 0

    # ---------- 每帧逻辑 ----------

    def _tick_bellows(self, mode: str) -> None:
        if mode == "none":
            self.synth.set_bellows(FIXED_BELLOWS)
            return
        f = self.client.read()
        if f.lid_ts > 0:  # lid 路径 (主): 角度差分求速度
            if f.lid_angle is not None and f.lid_ts != self._prev_lid_ts:
                b = self.bellows.update(f.lid_angle, f.lid_ts)
                self._prev_lid_ts = f.lid_ts
            else:           # 无新样本: 速度归零, 气囊照常漏气
                b = self.bellows.update(None, 0.0)
        elif f.gyro_ts > 0 and f.gyro is not None:  # gyro 兜底: 模长
            if f.gyro_ts != self._prev_gyro_ts:
                b = self.bellows.update_vel(Bellows.gyro_speed(f.gyro))
                self._prev_gyro_ts = f.gyro_ts
            else:
                b = self.bellows.update_vel(0.0)
        else:
            b = 0.0
        self.synth.set_bellows(b)

    def _audio_callback(self, outdata, frames, _time_info, _status) -> None:
        outdata[:, 0] = self.synth.generate_frames(frames)

    # ---------- 终端 UI ----------

    def _render(self, mode: str) -> None:
        bl = self.bellows
        f = self.client.read()
        angle = f"{f.lid_angle:5.1f}°" if f.lid_angle is not None else "  —  "
        notes = " ".join(midi_to_name(m) for _, m in self.kb.snapshot()) or "—"
        octv = self.kb.octave_off
        lines = [
            "Hand Accordion — MacBook 屏幕风琴",
            f"传感器: {MODE_LABEL[mode]}",
            "",
            f"屏幕角度 {angle}   开合速度 {bl.vel:+7.1f}°/s",
            f"气囊  [{_bar(bl.air)}] {bl.air:5.2f}",
            f"风箱  [{_bar(bl.bellows)}] {bl.bellows:5.2f}",
            f"按住音符 {notes}   八度 {octv:+d}",
            "",
            "  数字排黑键   1  2   4  5  6   8  9  0",
            "  白键        Q  W  E  R  T  Y  U  I  O  P   (C4–E5)",
            "  ASDF 排黑键  A  S  D  F  G  H  J  K  L  ;   (C#5–D6)",
            "  白键        Z  X  C  V  B  N  M  ,  .  /   (C5–E6)",
            "",
            "开合屏幕=拉风箱 | Shift松开+1八度 Ctrl松开-1八度 Tab归零 Esc退出",
        ]
        print("\033[H" + "\n".join(lines), end="\033[J\n", flush=True)


def main() -> int:
    return App().run()


if __name__ == "__main__":
    sys.exit(main())
