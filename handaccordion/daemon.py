"""传感器守护进程: 以 root 运行, 读 SPU 传感器并写入 shared memory。

由 client.py 通过 osascript (管理员弹窗) 拉起; 生命周期跟随 client:
  client 把自己的 pid 写入 shm, daemon 定期检查 client 是否存活,
  client 退出后 daemon 自动退出 (普通用户无法 kill root 进程, 反向而行)。

SHM 布局 (little-endian, 88 字节):
   0  u32 magic  = 0xACD0A001
   4  u32 version = 1
   8  u32 client_pid          (client 写入)
  12  u32 lid_count
  16  f32 lid_angle
  20  f64 lid_ts              (time.monotonic 基准)
  28  u32 gyro_count
  32  f32 gyro_x/y/z (deg/s)
  44  f64 gyro_ts
  52  u32 accel_count
  56  f32 accel_x/y/z (g)
  68  f64 accel_ts
  76  u32 daemon_pid
  80  f64 client_heartbeat    (client 每次 read() 更新; daemon 超时判定)
"""

from __future__ import annotations

import os
import signal
import struct
import sys
import time
from multiprocessing import shared_memory

from .spu import SpuSensorListener

SHM_NAME = "handaccordion_sensors"
SHM_SIZE = 88
MAGIC = 0xACD0A001
HEARTBEAT_TIMEOUT = 5.0  # client 心跳超时 (s): 覆盖 SIGKILL/断电等无法清理的场景

# 偏移表
OFF_MAGIC = 0
OFF_VERSION = 4
OFF_CLIENT_PID = 8
OFF_LID = 12          # count + angle
OFF_LID_TS = 20
OFF_GYRO = 28         # count + xyz
OFF_GYRO_TS = 44
OFF_ACCEL = 52         # count + xyz
OFF_ACCEL_TS = 68
OFF_DAEMON_PID = 76
OFF_HEARTBEAT = 80


def client_alive(buf) -> bool:
    """client 存活判定: 心跳超时 (兜底) + pid 探测 (快速)。

    心跳覆盖 pid 探测失效的场景: pid 被系统回收复用、client 成 zombie 等;
    pid 探测让正常退出能被立即发现 (不用等 5s 超时)。
    """
    hb = struct.unpack_from("<d", buf, OFF_HEARTBEAT)[0]
    if hb > 0 and time.monotonic() - hb > HEARTBEAT_TIMEOUT:
        return False
    pid = struct.unpack_from("<I", buf, OFF_CLIENT_PID)[0]
    if pid == 0:
        return True  # 尚未握手, 宽容
    try:
        os.kill(pid, 0)  # 信号 0 = 只探测存在性
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 存在但属于别人


def write_shm(buf, off_count, payload_fmt, values, off_ts, ts):
    """seqlock 风格写入: 先写 payload 与时间戳, 最后递增 count (发布屏障)。

    count 单调递增: client 读取时先读 count、再读 payload、再读 count,
    两次相等且不为 0 则数据一致; 半写状态会被识别为旧数据而被丢弃。
    """
    struct.pack_into(payload_fmt, buf, off_count + 4, *values)
    struct.pack_into("<d", buf, off_ts, ts)
    count = struct.unpack_from("<I", buf, off_count)[0]
    struct.pack_into("<I", buf, off_count, (count + 1) & 0xFFFFFFFF)


def main() -> int:
    # daemon 单实例: 若 shm 未被 client 创建, 说明流程不对, 直接退出
    try:
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
    except FileNotFoundError:
        print("daemon: shm not created by client, exit", flush=True)
        return 1

    buf = shm.buf
    if struct.unpack_from("<I", buf, OFF_MAGIC)[0] != MAGIC:
        print("daemon: shm magic mismatch, exit", flush=True)
        return 1

    # daemon pid 写入, client 以此显示/调试
    struct.pack_into("<I", buf, OFF_DAEMON_PID, os.getpid())

    stopping = {"flag": False}

    def on_sigterm(_sig, _frm):
        stopping["flag"] = True

    signal.signal(signal.SIGTERM, on_sigterm)

    def on_lid(angle: float, _mach_ts: float):
        write_shm(buf, OFF_LID, "<f", (angle,), OFF_LID_TS, time.monotonic())

    def on_gyro(x: float, y: float, z: float, _mach_ts: float):
        write_shm(buf, OFF_GYRO, "<fff", (x, y, z), OFF_GYRO_TS, time.monotonic())

    def on_accel(x: float, y: float, z: float, _mach_ts: float):
        write_shm(buf, OFF_ACCEL, "<fff", (x, y, z), OFF_ACCEL_TS, time.monotonic())

    listener = SpuSensorListener(on_lid=on_lid, on_gyro=on_gyro, on_accel=on_accel)
    opened = listener.start()
    print(f"daemon: sensors opened: {opened}", flush=True)

    last_client_check = 0.0
    while not stopping["flag"]:
        listener.run_loop()  # 每 0.5s 让出一次
        now = time.monotonic()
        if now - last_client_check > 2.0:
            last_client_check = now
            if not client_alive(buf):
                break
    listener.stop()
    shm.close()
    print("daemon: exit", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
