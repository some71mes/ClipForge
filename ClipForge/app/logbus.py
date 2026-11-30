"""Central event log: the Console section and the compact status strip read it."""
from __future__ import annotations

import threading
from datetime import datetime

from PySide6.QtCore import QObject, Signal

from app.config import CONSOLE_LOG_PATH

LEVELS = ("debug", "info", "success", "warning", "error")


class LogBus(QObject):
    """Process-wide log stream.

    ``message`` carries a dict: ``{"time", "level", "source", "text"}``.  Every
    record is also appended to ``logs/clipforge.log`` (trimmed when large).
    """

    message = Signal(dict)

    def __init__(self, parent=None, path=CONSOLE_LOG_PATH):
        super().__init__(parent)
        self.path = path
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file() and self.path.stat().st_size > 4 * 1024 * 1024:
                self.path.write_text("", encoding="utf-8")
        except OSError:
            pass

    def log(self, text, level="info", source="app"):
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "level": level if level in LEVELS else "info",
            "source": str(source or "app"),
            "text": str(text),
        }
        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(f"{record['time']} | {record['level']:<7} | {record['source']:<10} | {record['text']}\n")
            except OSError:
                pass
        self.message.emit(record)
        return record

    def debug(self, text, source="app"):
        return self.log(text, "debug", source)

    def info(self, text, source="app"):
        return self.log(text, "info", source)

    def success(self, text, source="app"):
        return self.log(text, "success", source)

    def warning(self, text, source="app"):
        return self.log(text, "warning", source)

    def error(self, text, source="app"):
        return self.log(text, "error", source)
