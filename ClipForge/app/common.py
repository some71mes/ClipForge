"""Small shared helpers: fatal error box, Cancelled, process priority, time formatting."""
from __future__ import annotations

import sys, os, re
from app.config import ERROR_LOG


def fatal_message(text, title="ClipForge — ошибка"):
    """Show an error even when there is no console (pythonw)."""
    try:
        ERROR_LOG.write_text(text, encoding="utf-8")
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text[-1500:], title, 0x10)
            return
    except Exception:
        pass
    print(text, file=sys.stderr, flush=True)


class Cancelled(Exception):
    """Raised inside the worker when the user presses the stop button."""


def lower_priority():
    """Keep the computer responsive: run below normal priority (Windows only)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
    except Exception:
        pass


def fmt_hms(sec):
    sec = max(0, int(sec)); m, s = divmod(sec, 60); h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_time(t):
    t = max(0.0, float(t)); h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def clean_text(s):
    return re.sub(r"\s+", " ", (s or "")).strip()
