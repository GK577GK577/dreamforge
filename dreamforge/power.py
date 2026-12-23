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


def idle_seconds():
    class Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("tick", ctypes.c_uint)]
    i = Info(ctypes.sizeof(Info))
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(i))
    return ((ctypes.windll.kernel32.GetTickCount() - i.tick) & 0xFFFFFFFF) / 1000


def hold_awake(hours):
    """Keep the display on, and so the machine awake, while on mains power. Laptops with Modern
    Standby suspend programs soon after the screen turns off. The request belongs to this process
    and disappears with it; no system setting changes. A closed lid still sleeps."""
    CONTINUOUS, SYSTEM, DISPLAY = 0x80000000, 1, 2
    end = last = time.time()
    end += hours * 3600
    peak = 0
    while time.time() < end:
        b = battery()
        flags = CONTINUOUS | (SYSTEM | DISPLAY if b is None or b[0] else 0)
        if not ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)):
            print("Windows refused the keep-awake request", flush=True)
        time.sleep(20)
        now = time.time()
        if now - last > 90:
            print(f"{time.ctime(last)}: machine slept for {(now - last) / 60:.0f} min", flush=True)
        if idle_seconds() > peak + 300:
            peak = idle_seconds()
            print(f"{time.ctime()}: awake after {peak / 60:.0f} min without input", flush=True)
        last = now


if __name__ == "__main__":
    hold_awake(float(sys.argv[1]))
