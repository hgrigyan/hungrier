from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def is_on_ac_power() -> bool:
    if sys.platform != "win32":
        return True
    try:
        status = _SystemPowerStatus()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
        if not ok:
            return True
        return status.ACLineStatus != 0
    except Exception:
        return True


def get_boot_id() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key_path = (
                r"SYSTEM\CurrentControlSet\Control\Session Manager"
                r"\Memory Management\PrefetchParameters"
            )
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                boot_id, _ = winreg.QueryValueEx(key, "BootId")
            return f"win-boot-{int(boot_id)}"
        except Exception:
            try:
                uptime_s = ctypes.windll.kernel32.GetTickCount64() / 1000.0
                return f"win-tick-{int((time.time() - uptime_s) // 60)}"
            except Exception:
                return "unknown"

    linux_boot_id = Path("/proc/sys/kernel/random/boot_id")
    if linux_boot_id.exists():
        try:
            value = linux_boot_id.read_text(encoding="utf-8").strip()
            if value:
                return value
        except OSError:
            pass

    try:
        result = subprocess.run(
            ["sysctl", "-n", "kern.boottime"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"
