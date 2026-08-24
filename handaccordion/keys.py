"""键盘 -> 手风琴音区映射 + pynput 全局监听。

布局 (借鉴 MacbookAccordion, 覆盖 C4..E6 两个八度多):
  数字排  1 2 3 4 5 6 7 8 9 0  : 上排"黑键" (1=C#4 2=D#4 4=F#4 ...)
  QWERTY 排 q..p                : 白键 C4..E5
  ASDF 排   a s d f g h j k l ; : 黑键 C#5..D6
  ZXCV 排   z x c v b n m , . / : 白键 C5..E6

八度切换 (按键松开时生效, 与参考实现一致):
  Shift 松开 -> +1 个八度;  Ctrl 松开 -> -1 个八度;  Tab -> 归零
  按住的音符会实时 retune (滑到新八度), 如同真实手风琴换排簧片。

macOS 权限: 需要在 系统设置 -> 隐私与安全性 -> 输入监控 中
勾选运行本程序的终端 (第一次运行系统会弹窗引导)。
"""

from __future__ import annotations

import threading

from pynput import keyboard

# char -> base midi (60 = C4, 中央 C)
KEY_MIDI: dict[str, int] = {
    # 数字排黑键
    "1": 61, "2": 63, "4": 66, "5": 68, "6": 70, "8": 73, "9": 75, "0": 78,
    # qwerty 白键 C4..E5
    "q": 60, "w": 62, "e": 64, "r": 65, "t": 67, "y": 69, "u": 71,
    "i": 72, "o": 74, "p": 76,
    # asdf 黑键 C#5..D6
    "a": 73, "s": 75, "d": 78, "f": 80, "g": 82, "h": 85, "j": 87,
    "k": 90, "l": 92, ";": 94,
    # zxcv 白键 C5..E6
    "z": 72, "x": 74, "c": 76, "v": 77, "b": 79, "n": 81, "m": 83,
    ",": 84, ".": 86, "/": 88,
}

_SHIFT_KEYS = (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r)
_CTRL_KEYS = (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r)
OCTAVE_LIMIT = 24  # 最多 ±2 个八度


def midi_to_name(m: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[m % 12]}{m // 12 - 1}"


class Keyboard:
    """全局键盘监听 -> 事件回调。线程安全; 事件来自 pynput 线程。

    回调:
      on_note_on(char, midi)   琴键按下 / 八度变化时 retune
      on_note_off(char)         琴键松开
      on_octave(offset)         八度变化 (半音数, ±12 的倍数)
      on_escape()               按 Esc (app 用它退出)
    """

    def __init__(self, on_note_on, on_note_off, on_octave=None, on_escape=None):
        self._on_note_on = on_note_on
        self._on_note_off = on_note_off
        self._on_octave = on_octave or (lambda _off: None)
        self._on_escape = on_escape or (lambda: None)
        self.octave_off = 0
        self._pressed: dict[str, int] = {}  # char -> base_midi (不含八度偏移)
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None

    # ---------- 生命周期 ----------

    def start(self) -> None:
        self._listener = keyboard.Listener(
            on_press=self._handle_press, on_release=self._handle_release)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def snapshot(self) -> list[tuple[str, int]]:
        """当前按住的 (char, 实际 midi) 列表, 供 UI 显示。"""
        with self._lock:
            return [(c, m + self.octave_off) for c, m in self._pressed.items()]

    # ---------- pynput 事件 ----------

    def _handle_press(self, key) -> None:
        if key == keyboard.Key.esc:
            self._on_escape()
            return
        if key == keyboard.Key.tab:
            self._set_octave(0)
            return
        ch = self._char_of(key)
        if ch is None:
            return
        midi = KEY_MIDI.get(ch)
        if midi is None:
            return
        with self._lock:
            if ch in self._pressed:
                return  # 系统 key-repeat 产生的重复按下, 忽略
            self._pressed[ch] = midi
            off = self.octave_off
        self._on_note_on(ch, max(0, min(127, midi + off)))

    def _handle_release(self, key) -> None:
        # 八度切换放在 release: 避免 Shift 与琴键组合成大写/符号的歧义
        if key in _SHIFT_KEYS:
            self._set_octave(self.octave_off + 12)
            return
        if key in _CTRL_KEYS:
            self._set_octave(self.octave_off - 12)
            return
        ch = self._char_of(key)
        if ch is None:
            return
        with self._lock:
            if ch not in self._pressed:
                return
            del self._pressed[ch]
        self._on_note_off(ch)

    # ---------- 内部 ----------

    def _set_octave(self, off: int) -> None:
        off = max(-OCTAVE_LIMIT, min(OCTAVE_LIMIT, off))
        if off == self.octave_off:
            return
        self.octave_off = off
        with self._lock:
            held = list(self._pressed.items())
        # 已按住的音符滑到新八度 (synth 对已有 voice 的 note_on 即 retune)
        for ch, midi in held:
            self._on_note_on(ch, max(0, min(127, midi + off)))
        self._on_octave(off)

    @staticmethod
    def _char_of(key) -> str | None:
        """从 pynput key 提取小写字符; 修饰键组合/不可打印字符返回 None。"""
        if not isinstance(key, keyboard.KeyCode):
            return None
        ch = key.char
        if not ch or len(ch) != 1 or not ch.isprintable():
            return None
        return ch.lower()
# E  E  F  G   G  F  E  D   C  C  D  E   E _  D _ 
#  mi mi fa sol sol fa mi re  do do re mi  mi    re