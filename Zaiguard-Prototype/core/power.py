"""
core/power.py

Opt this process out of Windows power throttling (EcoQoS). Windows can apply
it to background or hidden apps and can run them on the slow efficiency cores.
Measured on an i5-13450HX, twice each: 65-67 ms per YOLO frame by default,
15-17 ms after this call. EcoQoS is the likely cause; it wasn't forced to prove it.
"""

from __future__ import annotations

import ctypes
import sys

from core.logger import log

_PROCESS_POWER_THROTTLING = 4        # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_EXECUTION_SPEED = 0x1


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                ("StateMask", ctypes.c_ulong)]


def disable_power_throttling() -> bool:
    """True if Windows accepted it. Affects only this process; no-op on other systems."""
    if sys.platform != "win32":
        return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        # ControlMask = we decide the speed policy; StateMask 0 = never throttle
        state = _PowerThrottlingState(1, _EXECUTION_SPEED, 0)
        ok = bool(k32.SetProcessInformation(k32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                            ctypes.byref(state), ctypes.sizeof(state)))
        err = ctypes.get_last_error()
    except (AttributeError, OSError) as exc:      # Windows older than 8
        ok, err = False, exc
    if ok:
        log.info("Windows power throttling turned off for this process")
    else:
        log.warning("Could not turn off Windows power throttling ({}) — the app may run slowly "
                    "when it is in the background", err)
    return ok
