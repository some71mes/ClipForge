"""ClipForge entry point.

All logic lives in the ``app`` package:
  app/config.py        constants, paths, environment setup (import it first)
  app/common.py        shared helpers
  app/ffmpeg_tools.py  FFmpeg / FFprobe
  app/whisper_setup.py local Whisper models, CUDA
  app/analysis.py      transcript -> candidate clips
  app/faces.py         webcam face detection
  app/render.py        rendering and clip export
  app/worker.py        background pipeline thread
  app/ui/              Qt windows and widgets
"""
import app.config  # noqa: F401  (must stay first: offline env + CPU budget)
import sys, traceback

from app.common import fatal_message, lower_priority
from app.config import APP_NAME, ERROR_LOG, INSTALL_MODE
from app.whisper_setup import install_whisper_model

try:
    from PySide6.QtWidgets import QApplication, QMessageBox
except ImportError as _qt_error:
    fatal_message("Не установлен PySide6. Запустите install.bat.\n\n" + str(_qt_error))
    raise SystemExit(1)

try:
    from app.ui.theme import apply_theme
    from app.ui.workspace import WorkspaceWindow
except Exception as _module_error:
    fatal_message(
        "Не удалось загрузить модули ClipForge.\n"
        "Проверьте целостность папки программы и запустите install.bat.\n\n"
        + str(_module_error)
    )
    raise SystemExit(1)


def main():
    lower_priority()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    apply_theme(app)

    def excepthook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            ERROR_LOG.write_text(text, encoding="utf-8")
        except Exception:
            pass
        try:
            QMessageBox.critical(None, "ClipForge — непредвиденная ошибка", text[-1800:])
        except Exception:
            fatal_message(text)
    sys.excepthook = excepthook

    window = WorkspaceWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    if INSTALL_MODE:
        try:
            raise SystemExit(install_whisper_model())
        except Exception as install_error:
            print(f"ОШИБКА УСТАНОВКИ WHISPER: {install_error}", file=sys.stderr, flush=True)
            raise SystemExit(1)
    main()
