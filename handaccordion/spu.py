"""SPU (Sensor Processing Unit) 传感器访问层 —— 基于 ctypes 直接调用 IOKit。

硬件背景:
  Apple Silicon MacBook 的传感器 (Bosch BMI286 IMU + lid angle sensor)
  挂在 SPU 下, 以 HID 设备形式暴露:
    - accel: UsagePage 0xFF00 (Apple vendor), Usage 3
    - gyro:  UsagePage 0xFF00, Usage 9
    - las:   UsagePage 0x0020 (HID Sensor), Usage 0x8A  (lid angle)

  默认状态下驱动处于休眠: las 仅 1Hz 心跳, IMU 无数据流。
  唤醒协议 (需要 root):
    对每个 AppleSPUHIDDriver 节点写 IOKit registry 属性:
      SensorPropertyReportingState = 1
      SensorPropertyPowerState      = 1
      ReportInterval                = N   (经验单位 100µs; N=10 -> las ~30Hz)
  参考: github.com/olvvier/apple-silicon-accelerometer (MIT)

线程模型:
  本模块必须在持有 CFRunLoop 的线程中使用: run() 会进入 RunLoop 循环,
  HID 回调在该线程触发, 通过回调把数据写入外部提供的 sink。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import struct
import time
from dataclasses import dataclass
from typing import Callable

_iokit = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
_cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))

CF_UTF8 = 0x08000100
CF_SINT32 = 3
CF_SINT64 = 4

# --- 函数签名 (让 ctypes 做正确的 ABI 转换; 返回值全部显式声明) ---
_iokit.IOServiceMatching.restype = ctypes.c_void_p
_iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
_iokit.IOServiceGetMatchingServices.restype = ctypes.c_int
_iokit.IOServiceGetMatchingServices.argtypes = [
    ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
_iokit.IOIteratorNext.restype = ctypes.c_uint
_iokit.IOIteratorNext.argtypes = [ctypes.c_uint]
_iokit.IOObjectRelease.argtypes = [ctypes.c_uint]
_iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
_iokit.IORegistryEntryCreateCFProperty.argtypes = [
    ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
_iokit.IORegistryEntrySetCFProperty.restype = ctypes.c_int
_iokit.IORegistryEntrySetCFProperty.argtypes = [
    ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
_iokit.IOHIDDeviceCreate.restype = ctypes.c_void_p
_iokit.IOHIDDeviceCreate.argtypes = [ctypes.c_void_p, ctypes.c_uint]
_iokit.IOHIDDeviceOpen.restype = ctypes.c_int
_iokit.IOHIDDeviceOpen.argtypes = [ctypes.c_void_p, ctypes.c_int]
_iokit.IOHIDDeviceRegisterInputReportWithTimeStampCallback.restype = None
_iokit.IOHIDDeviceRegisterInputReportWithTimeStampCallback.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
_iokit.IOHIDDeviceScheduleWithRunLoop.restype = None
_iokit.IOHIDDeviceScheduleWithRunLoop.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

_cf.CFStringCreateWithCString.restype = ctypes.c_void_p
_cf.CFStringCreateWithCString.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
_cf.CFNumberCreate.restype = ctypes.c_void_p
_cf.CFNumberCreate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_cf.CFNumberGetValue.restype = ctypes.c_bool
_cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p
_cf.CFRunLoopRunInMode.restype = ctypes.c_int32
_cf.CFRunLoopRunInMode.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]

kCFAllocatorDefault = ctypes.c_void_p.in_dll(_cf, "kCFAllocatorDefault")
kCFRunLoopDefaultMode = ctypes.c_void_p.in_dll(_cf, "kCFRunLoopDefaultMode")

# 带时间戳的 HID input report 回调签名 (IOKit)
_TS_CB = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_long, ctypes.c_uint64)

# IMU report: 22 字节, offset 6 起为 3x int32 (Q16.16 定点)
IMU_REPORT_LEN = 22
IMU_DATA_OFF = 6
IMU_SCALE = 65536.0
REPORT_BUF_SZ = 4096


def cfstr(s: str) -> ctypes.c_void_p:
    return _cf.CFStringCreateWithCString(None, s.encode(), CF_UTF8)


def cfnum32(v: int) -> ctypes.c_void_p:
    val = ctypes.c_int32(v)
    return _cf.CFNumberCreate(None, CF_SINT32, ctypes.byref(val))


def _prop_int(service: int, key: str) -> int | None:
    ref = _iokit.IORegistryEntryCreateCFProperty(service, cfstr(key), None, 0)
    if not ref:
        return None
    v = ctypes.c_long()
    _cf.CFNumberGetValue(ref, CF_SINT64, ctypes.byref(v))
    return v.value


@dataclass
class SensorSample:
    """一次传感器读数。ts 为 mach 绝对时间换算的秒 (与 time.monotonic 同基准)。"""


def wake_drivers(lid_interval: int = 10, imu_interval: int = 1000) -> int:
    """唤醒 SPU 驱动: 对所有 AppleSPUHIDDriver 写激活属性。需要 root。

    lid_interval=10 -> las 约 30Hz; imu_interval=1000 -> IMU 原始流约 1kHz。
    返回触碰的驱动节点数。
    """
    matching = _iokit.IOServiceMatching(b"AppleSPUHIDDriver")
    it = ctypes.c_uint()
    kr = _iokit.IOServiceGetMatchingServices(0, matching, ctypes.byref(it))
    if kr != 0:
        return 0
    n = 0
    while True:
        svc = _iokit.IOIteratorNext(it.value)
        if not svc:
            break
        u = _prop_int(svc, "PrimaryUsage") or 0
        up = _prop_int(svc, "PrimaryUsagePage") or 0
        is_lid = (up, u) == (0x20, 0x8A)
        interval = lid_interval if is_lid else imu_interval
        for k, v in [
            ("SensorPropertyReportingState", 1),
            ("SensorPropertyPowerState", 1),
            ("ReportInterval", interval),
        ]:
            _iokit.IORegistryEntrySetCFProperty(svc, cfstr(k), cfnum32(v))
        n += 1
        _iokit.IOObjectRelease(svc)
    return n


class SpuSensorListener:
    """在当前线程的 RunLoop 上监听 SPU 传感器, 数据推给回调。

    用法 (在专用线程内):
        listener = SpuSensorListener(on_lid=..., on_gyro=...)
        listener.start()
        listener.run_loop()          # 阻塞; 停止时在别处调用 listener.stop()
    """

    def __init__(
        self,
        on_lid: Callable[[float, float], None] | None = None,
        on_gyro: Callable[[float, float, float, float], None] | None = None,
        on_accel: Callable[[float, float, float, float], None] | None = None,
    ):
        self._on_lid = on_lid
        self._on_gyro = on_gyro
        self._on_accel = on_accel
        self._gc_roots: list = []          # 防 ctypes 回调被 GC
        self._hid_devices: list[ctypes.c_void_p] = []
        self._running = False

    # ---- 回调 thunk: C ABI -> Python ----
    def _make_lid_cb(self):
        def on_report(ctx, result, sender, rtype, rid, rpt, length, ts):
            try:
                data = bytes(rpt[:length]) if length >= 3 else b""
                if data and data[0] == 1 and self._on_lid:
                    angle = struct.unpack("<H", data[1:3])[0] & 0x1FF
                    self._on_lid(angle, ts * 1e-9)
            except Exception:
                pass
        return _TS_CB(on_report)

    def _make_imu_cb(self, which: str):
        cb_fn = self._on_gyro if which == "gyro" else self._on_accel

        def on_report(ctx, result, sender, rtype, rid, rpt, length, ts):
            try:
                if length == IMU_REPORT_LEN and cb_fn:
                    x, y, z = struct.unpack_from("<iii", bytes(rpt[:22]), IMU_DATA_OFF)
                    cb_fn(x / IMU_SCALE, y / IMU_SCALE, z / IMU_SCALE, ts * 1e-9)
            except Exception:
                pass
        return _TS_CB(on_report)

    def start(self) -> dict[str, bool]:
        """唤醒驱动并挂接所有可用传感器。返回各传感器打开状态。"""
        wake_drivers()
        opened = {"lid": False, "gyro": False, "accel": False}

        callbacks = {
            (0x20, 0x8A): ("lid", self._make_lid_cb()),
            (0xFF00, 9): ("gyro", self._make_imu_cb("gyro")),
            (0xFF00, 3): ("accel", self._make_imu_cb("accel")),
        }

        matching = _iokit.IOServiceMatching(b"AppleSPUHIDDevice")
        it = ctypes.c_uint()
        _iokit.IOServiceGetMatchingServices(0, matching, ctypes.byref(it))
        rl = _cf.CFRunLoopGetCurrent()
        while True:
            svc = _iokit.IOIteratorNext(it.value)
            if not svc:
                break
            up = _prop_int(svc, "PrimaryUsagePage") or 0
            u = _prop_int(svc, "PrimaryUsage") or 0
            entry = callbacks.get((up, u))
            if entry:
                name, cb = entry
                hid = _iokit.IOHIDDeviceCreate(kCFAllocatorDefault, svc)
                if hid and _iokit.IOHIDDeviceOpen(hid, 0) == 0:
                    buf = (ctypes.c_uint8 * REPORT_BUF_SZ)()
                    self._gc_roots.extend([buf, cb])
                    _iokit.IOHIDDeviceRegisterInputReportWithTimeStampCallback(
                        hid, buf, REPORT_BUF_SZ, cb, None)
                    _iokit.IOHIDDeviceScheduleWithRunLoop(
                        hid, rl, kCFRunLoopDefaultMode)
                    self._hid_devices.append(hid)
                    opened[name] = True
            _iokit.IOObjectRelease(svc)
        self._running = True
        return opened

    def run_loop(self, max_seconds: float = 0.5) -> None:
        """跑 CFRunLoop 最多 max_seconds 后返回, 让调用方有机会做周期检查。

        (若内部 while 直接长跑, 调用方的外层循环永远拿回控制权 —— daemon 的
        client 存活检查就永远执行不到。分片是必须的。)
        """
        deadline = time.monotonic() + max_seconds
        while self._running and time.monotonic() < deadline:
            _cf.CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.1, False)

    def stop(self) -> None:
        self._running = False
