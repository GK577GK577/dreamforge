"""Pause long training runs rather than flatten a laptop battery (Windows only; no-op elsewhere)."""
import ctypes, sys, time


def battery():
    """(on_mains, percent), or None if unknown."""
    if sys.platform != "win32":
        return None
    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                    ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    s = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)) or s.ac == 255 or s.pct == 255:
        return None
    return s.ac == 1, s.pct


def wait_for_power(minimum=15, poll=30):
    waited = 0
    while (b := battery()) and not b[0] and b[1] < minimum:
        if not waited:
            print(f"paused: battery at {b[1]}%, waiting for mains power", flush=True)
        time.sleep(poll)
        waited += poll
    return waited
