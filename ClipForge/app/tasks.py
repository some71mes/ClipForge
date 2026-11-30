"""Central background task queue.

Heavy work (analysis, rendering, model downloads, exports) runs in a
single-worker thread pool so two GPU / FFmpeg jobs never fight for the same
resources.  Each task reports progress, can be cancelled cooperatively and a
failed task can be re-queued with the same body.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from datetime import datetime

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from PySide6.QtCore import Slot

PENDING = "Ожидание"
RUNNING = "Выполняется"
PAUSED = "Приостановлено"
DONE = "Завершено"
ERROR = "Ошибка"
CANCELLED = "Отменено"

KIND_LABELS = {
    "analysis": "Анализ видео",
    "audio": "Аудиоанализ",
    "vision": "Видеоанализ",
    "render": "Генерация клипов",
    "export": "Экспорт",
    "model": "Установка модели",
    "check": "Проверка",
}


class TaskCancelled(Exception):
    """Raised by task bodies through ctx.check() when the user pressed cancel."""


class TaskContext:
    """Handed to task bodies: progress reporting, logging, cooperative cancel."""

    def __init__(self, task):
        self.task = task

    def progress(self, value, message=None):
        try:
            pct = max(0.0, min(100.0, float(value)))
        except (TypeError, ValueError):
            return
        self.task._emit_progress(pct, message)

    def message(self, text):
        self.task._emit_progress(None, str(text))

    def stage(self, name):
        """Publish the current installation/download stage to the UI."""
        self.task._emit_progress(None, f"Этап: {str(name)}")

    def log(self, text, level="info"):
        if self.task.queue is not None:
            self.task.queue.log.log(text, level, self.task.kind)

    def cancelled(self):
        return self.task.cancel_requested.is_set()

    def check(self):
        if self.cancelled():
            raise TaskCancelled()

    def sleep(self, seconds):
        end = time.time() + max(0.0, float(seconds))
        while time.time() < end:
            self.check()
            time.sleep(min(0.1, end - time.time()))


class Task(QObject):
    changed = Signal()
    finished_ok = Signal()
    finished_error = Signal(str)
    cancelled_signal = Signal()

    def __init__(self, title, kind, body, queue=None, on_done=None, meta=None):
        super().__init__()
        self.id = uuid.uuid4().hex[:10]
        self.title = str(title)
        self.kind = kind if kind in KIND_LABELS else "analysis"
        self.body = body
        self.queue = queue
        self.on_done = on_done
        self.meta = dict(meta or {})
        self.status = PENDING
        self.progress = 0.0
        self.message = ""
        self.error = ""
        self.started_at = None
        self.finished_at = None
        self.result = None
        self.cancel_requested = threading.Event()
        self._start_lock = threading.Lock()
        self._last_emit = 0.0

    @property
    def duration(self):
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)

    def request_cancel(self):
        with self._start_lock:
            self.cancel_requested.set()
            cancelled_while_pending = self.status == PENDING
            if cancelled_while_pending:
                self.status = CANCELLED
                self.finished_at = time.time()
        if cancelled_while_pending:
            self.changed.emit()
        return cancelled_while_pending

    def _emit_progress(self, value, message):
        if value is not None:
            self.progress = value
        if message is not None:
            self.message = str(message)
        now = time.time()
        # Throttle UI churn from frame-level progress callbacks.
        if now - self._last_emit >= 0.08 or (value is not None and value >= 100.0):
            self._last_emit = now
            self.changed.emit()


class _TaskSignals(QObject):
    done = Signal(object)
    failed = Signal(object, str, str)
    cancelled = Signal(object)


class _TaskRunnable(QRunnable):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.signals = _TaskSignals()

    @Slot()
    def run(self):
        task = self.task
        with task._start_lock:
            if task.status == CANCELLED:
                return  # The queue has already reported completion.
            task.started_at = time.time()
            task.status = RUNNING
        task.changed.emit()
        ctx = TaskContext(task)
        try:
            result = task.body(ctx)
        except TaskCancelled:
            task.status = CANCELLED
            task.finished_at = time.time()
            task._emit_progress(task.progress, "Отменено")
            self.signals.cancelled.emit(task)
            return
        except Exception as exc:
            task.status = ERROR
            task.error = str(exc)
            task.finished_at = time.time()
            detail = traceback.format_exc()[-4000:]
            self.signals.failed.emit(task, str(exc), detail)
            return
        task.status = DONE
        task.result = result
        task.progress = 100.0
        task.finished_at = time.time()
        self.signals.done.emit(task)


class TaskQueue(QObject):
    """Sequential queue of background jobs with a live status list."""

    changed = Signal()
    task_added = Signal(object)
    task_finished = Signal(object)

    def __init__(self, log, parent=None, workers=1):
        super().__init__(parent)
        self.log = log
        self.tasks: list[Task] = []
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max(1, int(workers)))
        self._running = 0

    def enqueue(self, title, kind, body, on_done=None, meta=None) -> Task:
        task = Task(title, kind, body, queue=self, on_done=on_done, meta=meta)
        task.changed.connect(self.changed)
        self.tasks.append(task)
        self.task_added.emit(task)
        self.log.info(f"Добавлена задача: {title}", "queue")
        self._start(task)
        self.changed.emit()
        return task

    def _start(self, task: Task):
        if task.cancel_requested.is_set():
            self.changed.emit()
            return
        runnable = _TaskRunnable(task)
        runnable.signals.done.connect(self._on_done)
        runnable.signals.failed.connect(self._on_failed)
        runnable.signals.cancelled.connect(self._on_cancelled)
        task._runnable = runnable
        self.pool.start(runnable)

    def cancel(self, task_id):
        for task in self.tasks:
            if task.id == task_id:
                if task.request_cancel():
                    self.task_finished.emit(task)
                self.log.warning(f"Отмена задачи: {task.title}", "queue")
                self.changed.emit()
                return

    def retry(self, task_id):
        for task in self.tasks:
            if task.id == task_id and task.status in (ERROR, CANCELLED):
                retry = Task(task.title, task.kind, task.body, queue=self,
                             on_done=task.on_done, meta=task.meta)
                retry.changed.connect(self.changed)
                self.tasks.append(retry)
                self.task_added.emit(retry)
                self._start(retry)
                self.changed.emit()
                return retry
        return None

    def clear_finished(self):
        self.tasks = [t for t in self.tasks if t.status in (PENDING, RUNNING, PAUSED)]
        self.changed.emit()

    def active(self):
        return [t for t in self.tasks if t.status in (PENDING, RUNNING, PAUSED)]

    def busy(self):
        return bool(self.active())

    def _on_done(self, task):
        self.log.success(f"Задача завершена: {task.title}", "queue")
        try:
            if task.on_done is not None:
                task.on_done(task.result, task)
        except Exception as exc:
            self.log.error(f"Обработчик результата задачи упал: {exc}", "queue")
        self.task_finished.emit(task)
        self.changed.emit()

    def _on_failed(self, task, message, detail):
        self.log.error(f"Ошибка задачи «{task.title}»: {message}", "queue")
        if detail:
            self.log.debug(detail.replace("\n", " ⏎ ")[-1200:], "queue")
        self.task_finished.emit(task)
        self.changed.emit()

    def _on_cancelled(self, task):
        self.log.warning(f"Задача отменена: {task.title}", "queue")
        self.task_finished.emit(task)
        self.changed.emit()


def now_iso():
    return datetime.now().isoformat(timespec="seconds")
