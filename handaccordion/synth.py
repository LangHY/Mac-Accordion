"""手风琴簧片合成引擎 (基于 sounddevice 回调拉取)。

音色模型 (每个音 = 一片"簧片"):
  双失谐锯齿波 0.6*saw(f*(1-detune)) + 0.4*saw(f*(1+detune))
  -> tanh 软削波 (模拟簧片非线性受迫振动, 比硬削波更暖)
  -> ADSR 中仅 A/R: attack 起音 / release 余振 (风琴类乐器无 S/D 概念)
  气流噪声: 高斯白噪 × bellows, 模拟风箱漏气声
  总音量 × bellows: 风箱包络直接驱动响度 (这就是"屏幕当风箱")

线程模型:
  set_bellows/note_on/note_off 来自 pynput/UI 线程,
  generate_frames 来自 PortAudio 实时回调 —— 双快照模式:
  先持锁快照参数 -> 无锁做整块 DSP -> 持锁写回相位/包络,
  回调内持锁时间只有两次 memcpy 级操作, 不至于欠载。

参数默认值取自 MacacaGames/MacbookAccordion (MIT) 的调优结果。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


def midi_to_freq(midi: int) -> float:
    """MIDI 音符号 -> 频率 (Hz), A4=440 十二平均律。"""
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


@dataclass
class _Voice:
    """一个发音簧片: 双振荡器相位 + 包络。"""

    freq: float
    p1: float = 0.0   # osc1 相位 0..1
    p2: float = 0.0   # osc2 相位 0..1
    env: float = 0.0  # 包络 0..1


@dataclass
class SynthParams:
    master: float = 0.55      # 总增益
    attack: float = 0.015     # 起音 (s)
    release: float = 0.140    # 余振 (s)
    detune: float = 0.008     # 双簧片失谐 (±0.8%, 产生"拍频"湿感)
    noise_amount: float = 0.010  # 气流噪声量
    loud_exp: float = 0.65    # 气流→响度幂指数 (<1 = 小气流扩展, 见 loudness())


def loudness(bellows: float, exp: float = 0.65) -> float:
    """气流→响度的非线性映射: b**exp。

    线性映射下 30% 气流只有 30% 音量 (几乎听不见, 用户被迫用力甩屏);
    幂映射模拟真实簧片"小气流即起振"的特性: 30% 气流 → 46% 响度,
    同时保留大气流的动态余量 (满气量仍为 100%)。
    """
    return float(bellows) ** exp if bellows > 0.0 else 0.0


class AccordionSynth:
    """复音手风琴合成器。非 RT 线程调 set_* / note_*; RT 线程调 generate_frames。"""

    def __init__(self, sample_rate: int = 44100, params: SynthParams | None = None):
        self.sr = sample_rate
        self.p = params or SynthParams()
        self._voices: dict[str, _Voice] = {}
        self._held: set[str] = set()
        self._bellows = 0.0
        self._lock = threading.Lock()

    # ---------- 控制接口 (非实时线程) ----------

    def set_bellows(self, b: float) -> None:
        with self._lock:
            self._bellows = float(max(0.0, min(1.0, b)))

    def note_on(self, key: str, midi: int) -> None:
        """按下/retune: 同一 key 再次 note_on 只改频率 (八度切换滑音)。"""
        f = midi_to_freq(midi)
        with self._lock:
            self._held.add(key)
            v = self._voices.get(key)
            if v is None:
                self._voices[key] = _Voice(freq=f)
            else:
                v.freq = f

    def note_off(self, key: str) -> None:
        with self._lock:
            self._held.discard(key)

    def active_voices(self) -> int:
        with self._lock:
            return len(self._voices)

    # ---------- 实时渲染 (PortAudio 回调) ----------

    def generate_frames(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)

        # 1) 快照: 回调内持锁仅此一次
        with self._lock:
            held = set(self._held)
            bellows = self._bellows
            snapshot = list(self._voices.items())
            master, attack, release = self.p.master, self.p.attack, self.p.release
            detune, noise = self.p.detune, self.p.noise_amount

        # 2) 无锁整块 DSP
        idx = np.arange(frames, dtype=np.float32)
        att_step = frames / max(1e-6, attack * self.sr)
        rel_step = frames / max(1e-6, release * self.sr)

        updated: list[tuple[str, _Voice]] = []
        remove: list[str] = []
        for k, v in snapshot:
            if k in held:
                e_end = min(1.0, v.env + att_step)
            else:
                e_end = max(0.0, v.env - rel_step)
            if e_end <= 0.0 and k not in held:
                remove.append(k)
                continue

            env = np.linspace(v.env, e_end, frames, dtype=np.float32)
            f1, f2 = v.freq * (1.0 - detune), v.freq * (1.0 + detune)
            inc1, inc2 = f1 / self.sr, f2 / self.sr
            sig = (0.6 * (2.0 * ((v.p1 + inc1 * idx) % 1.0) - 1.0)
                   + 0.4 * (2.0 * ((v.p2 + inc2 * idx) % 1.0) - 1.0))
            sig = np.tanh(1.6 * sig)
            out += sig * env
            updated.append((k, _Voice(
                freq=v.freq,
                p1=(v.p1 + inc1 * frames) % 1.0,
                p2=(v.p2 + inc2 * frames) % 1.0,
                env=float(e_end),
            )))

        # 3) 写回: 期间若 note_on 改过频率, 保留新频率 (优先响应控制事件)
        with self._lock:
            for k, nv in updated:
                cur = self._voices.get(k)
                if cur is not None and cur.freq != nv.freq:
                    nv.freq = cur.freq
                self._voices[k] = nv
            for k in remove:
                if k not in self._held:
                    self._voices.pop(k, None)
            bellows = self._bellows  # 再读一次: 用最新风箱值收尾

        # 4) 风箱调制: 气流噪声 + 总响度 (信号与噪声走同一幂曲线, 保持音色平衡)
        loud = loudness(bellows, self.p.loud_exp)
        if loud > 0.0 and noise > 0.0:
            out += np.random.randn(frames).astype(np.float32) * noise * (loud * 0.7)
        out *= master * loud
        return np.clip(out, -1.0, 1.0).astype(np.float32)
