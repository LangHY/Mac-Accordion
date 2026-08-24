"""传感器客户端: 以普通用户身份获得高频传感器数据。

三种数据来源 (按优先级):
  1. daemon 已在跑      -> 直接 attach 共享内存 (零开销轮询)
  2. daemon 未运行      -> 创建 shm, 通过 osascript 管理员弹窗拉起 daemon
                           (lid ~30Hz / IMU ~2400Hz; 密码只交给 macOS, 不经手本程序)
  3. 提权失败或被拒绝   -> hidapi 读取 lid 角度 1Hz 心跳 (风箱体验降级, 但仍可演奏)

读取协议 (seqlock, 与 daemon.write_shm 配对):
  先读 count -> 读 payload -> 再读 count; 两次相等且非 0 => 数据一致。
  时间戳用于新鲜度判断: 超过 0.5s 无更新视为该传感器不可用。
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from multiprocessing import shared_memory

from .daemon import (
    MAGIC, OFF_ACCEL, OFF_ACCEL_TS, OFF_CLIENT_PID, OFF_DAEMON_PID, OFF_GYRO,
    OFF_GYRO_TS, OFF_HEARTBEAT, OFF_LID, OFF_LID_TS, OFF_MAGIC, OFF_VERSION,
    SHM_NAME, SHM_SIZE,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAEMON_LOG = "/tmp/handaccordion_daemon.log"
FRESH_SECS = 0.5  # 时间戳新鲜度阈值

# hidapi 识别参数 (MacBook lid angle sensor 的 HID 描述)
LID_VID, LID_PID = 0x05AC, 0x8104
LID_USAGE_PAGE, LID_USAGE = 0x20, 0x8A


@dataclass
class SensorFrame:
    """一次传感器快照。ts 均为 time.monotonic 基准; None 表示该传感器不可用。"""

    lid_angle: float | None = None    # 屏幕开合角 (度)
    lid_ts: float = 0.0
    gyro: tuple[float, float, float] | None = None  # 角速度 (deg/s)
    gyro_ts: float = 0.0
    accel: tuple[float, float, float] | None = None  # 加速度 (g)
    accel_ts: float = 0.0


class SensorClient:
    """传感器读取端。用法:

        c = SensorClient()
        mode = c.start()          # 'daemon' | 'hidapi' | 'none'
        frame = c.read()          # 每次返回最新快照 (音频回调里直接调)
        c.stop()
    """

    def __init__(self):
        self.mode = "none"
        self._shm: shared_memory.SharedMemory | None = None
        self._owner = False
        self._frame = SensorFrame()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._fallback_thread: threading.Thread | None = None

    # ---------- 对外接口 ----------

    def start(self, use_privilege: bool = True, timeout: float = 15.0) -> str:
        """连接传感器数据源, 返回实际使用的模式。"""
        # 路径 1: 已有活着的 daemon -> 直接复用
        shm = self._try_attach()
        if shm is not None:
            self._shm, self._owner = shm, False
            self._write_client_pid()
            if self._shm_fresh():
                self.mode = "daemon"
                return self.mode
            self._close_shm()  # daemon 已死, 回收残留

        # 路径 2: 创建 shm + 管理员弹窗拉起 daemon
        if use_privilege:
            try:
                self._shm = shared_memory.SharedMemory(
                    name=SHM_NAME, create=True, size=SHM_SIZE)
                self._owner = True
            except FileExistsError:
                self._try_unlink()
                try:
                    self._shm = shared_memory.SharedMemory(
                        name=SHM_NAME, create=True, size=SHM_SIZE)
                    self._owner = True
                except Exception:
                    self._shm = None
            if self._shm is not None:
                struct.pack_into("<II", self._shm.buf, OFF_MAGIC, MAGIC, 1)
                self._write_client_pid()
                if self._spawn_daemon() and self._wait_fresh(timeout):
                    self.mode = "daemon"
                    return self.mode
                self._close_shm()  # 提权失败/超时 -> 回收, 走降级

        # 路径 3: hidapi 降级 (1Hz lid 心跳)
        if self._start_fallback():
            self.mode = "hidapi"
        return self.mode

    def read(self) -> SensorFrame:
        """返回最新传感器快照。线程安全, 开销极小, 可在音频回调直接调用。"""
        if self.mode == "daemon" and self._shm is not None:
            # 顺带写心跳 (主循环 50ms 调一次); daemon 超时未收到即自杀
            struct.pack_into("<d", self._shm.buf, OFF_HEARTBEAT, time.monotonic())
            return self._read_shm_frame()
        if self.mode == "hidapi":
            with self._lock:
                return SensorFrame(
                    lid_angle=self._frame.lid_angle, lid_ts=self._frame.lid_ts)
        return SensorFrame()

    def stop(self) -> None:
        self._stop.set()
        if self._fallback_thread is not None:
            self._fallback_thread.join(timeout=1.0)
        self._close_shm()

    # ---------- daemon 路径 ----------

    def _try_attach(self) -> shared_memory.SharedMemory | None:
        """尝试 attach 已有 shm 并校验; 无效则清理返回 None。"""
        try:
            shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
        except FileNotFoundError:
            return None
        try:
            if (len(shm.buf) >= SHM_SIZE
                    and struct.unpack_from("<I", shm.buf, OFF_MAGIC)[0] == MAGIC
                    and self._pid_alive(struct.unpack_from("<I", shm.buf, OFF_DAEMON_PID)[0])):
                return shm
        except Exception:
            pass
        shm.close()
        self._try_unlink()
        return None

    def _spawn_daemon(self) -> bool:
        """osascript 管理员弹窗拉起 root daemon。密码只交给 macOS。"""
        cmd = (f"PYTHONPATH={PROJECT_ROOT} {sys.executable}"
               f" -m handaccordion.daemon >> {DAEMON_LOG} 2>&1 &")
        script = f'do shell script "{cmd}" with administrator privileges'
        try:
            r = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=120)
            return r.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    def _wait_fresh(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._shm_fresh():
                return True
            time.sleep(0.1)
        return False

    def _shm_fresh(self) -> bool:
        now = time.monotonic()
        f = self._read_shm_frame()
        lid_ok = f.lid_ts > 0 and now - f.lid_ts < FRESH_SECS
        gyro_ok = f.gyro_ts > 0 and now - f.gyro_ts < FRESH_SECS
        return lid_ok or gyro_ok

    def _read_shm_frame(self) -> SensorFrame:
        """seqlock 读取: count 前后一致且非 0 才采信 payload。"""
        buf = self._shm.buf

        def read_block(off_count, off_ts, fmt):
            c1 = struct.unpack_from("<I", buf, off_count)[0]
            payload = struct.unpack_from(fmt, buf, off_count + 4)
            ts = struct.unpack_from("<d", buf, off_ts)[0]
            c2 = struct.unpack_from("<I", buf, off_count)[0]
            return (payload, ts) if c1 == c2 and c1 != 0 else (None, 0.0)

        lid, lid_ts = read_block(OFF_LID, OFF_LID_TS, "<f")
        gyro, gyro_ts = read_block(OFF_GYRO, OFF_GYRO_TS, "<fff")
        accel, accel_ts = read_block(OFF_ACCEL, OFF_ACCEL_TS, "<fff")
        return SensorFrame(
            lid_angle=lid[0] if lid else None, lid_ts=lid_ts,
            gyro=gyro, gyro_ts=gyro_ts,
            accel=accel, accel_ts=accel_ts,
        )

    # ---------- hidapi 降级路径 ----------

    def _start_fallback(self) -> bool:
        try:
            import hid
        except ImportError:
            return False
        for info in hid.enumerate(LID_VID, LID_PID):
            if info.get("usage_page") != LID_USAGE_PAGE or info.get("usage") != LID_USAGE:
                continue
            try:
                dev = hid.Device(path=info["path"])
            except Exception:
                continue
            self._fallback_thread = threading.Thread(
                target=self._run_fallback, args=(dev,), daemon=True)
            self._fallback_thread.start()
            time.sleep(0.3)  # 给首帧一点时间; 无帧也继续, read() 返回 None
            return True
        return False

    def _run_fallback(self, dev) -> None:
        """后台线程: 轮询 lid 1Hz 心跳 report。"""
        try:
            while not self._stop.is_set():
                data = bytes(dev.read(8, timeout_ms=100))
                if len(data) >= 3 and data[0] == 1:
                    angle = struct.unpack("<H", data[1:3])[0] & 0x1FF
                    with self._lock:
                        self._frame = SensorFrame(
                            lid_angle=float(angle), lid_ts=time.monotonic())
        except Exception:
            pass
        finally:
            try:
                dev.close()
            except Exception:
                pass

    # ---------- 辅助 ----------

    def _write_client_pid(self) -> None:
        struct.pack_into("<I", self._shm.buf, OFF_CLIENT_PID, os.getpid())
        struct.pack_into("<d", self._shm.buf, OFF_HEARTBEAT, time.monotonic())

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid == 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True  # root daemon 对普通用户不可发信号, 但存在

    def _close_shm(self) -> None:
        if self._shm is not None:
            if self._owner:
                try:
                    self._shm.unlink()
                except Exception:
                    pass
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None

    @staticmethod
    def _try_unlink() -> None:
        """清理非本实例持有的残留 shm (上一个 daemon 崩溃未清理等)。"""
        try:
            shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
            shm.unlink()
            shm.close()
        except Exception:
            pass


if __name__ == "__main__":
    # 独立自测: python -m handaccordion.client
    c = SensorClient()
    print(f"mode: {c.start()}")
    for _ in range(10):
        f = c.read()
        print(f"lid={f.lid_angle} gyro={f.gyro}")
        time.sleep(0.5)
    c.stop()
