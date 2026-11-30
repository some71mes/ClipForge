"""Reusable interface pieces: responsive flow layout, cards, badges, helpers."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QFontMetrics, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QLayout, QMessageBox, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from app.config import ACCENT, MUTED, NO_WINDOW
from app.ui.icons import icon


class FlowLayout(QLayout):
    """Left-to-right wrapping layout used by the project and clip galleries."""

    def __init__(self, parent=None, margin=0, spacing=12):
        super().__init__(parent)
        self._items = []
        self._spacing = spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _do_layout(self, rect, test_only):
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y = effective.x(), effective.y()
        line_height = 0
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._spacing
            if next_x - self._spacing > effective.right() + 1 and line_height > 0:
                x = effective.x()
                y = y + line_height + self._spacing
                next_x = x + hint.width() + self._spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()


class Card(QFrame):
    """Soft rounded panel; emits ``clicked`` when pressed."""

    clicked = Signal()
    doubleClicked = Signal()

    def __init__(self, parent=None, clickable=True):
        super().__init__(parent)
        self.setObjectName("card")
        self._clickable = clickable
        if clickable:
            self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if self._clickable and event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._clickable and event.button() == Qt.LeftButton:
            self.doubleClicked.emit()
        super().mouseDoubleClickEvent(event)


def badge(text, kind="muted"):
    label = QLabel(str(text))
    label.setObjectName({"accent": "badgeAccent", "warn": "badgeWarn",
                         "error": "badgeError"}.get(kind, "badge"))
    label.setAlignment(Qt.AlignCenter)
    return label


def muted(text="", word_wrap=False):
    label = QLabel(str(text))
    label.setObjectName("muted")
    label.setWordWrap(word_wrap)
    label.setSizePolicy(QSizePolicy.Ignored if word_wrap else QSizePolicy.Preferred,
                        QSizePolicy.Preferred)
    return label


def divider():
    line = QFrame()
    line.setObjectName("divider")
    line.setFrameShape(QFrame.NoFrame)
    return line


def icon_button(text, icon_name, color=MUTED, icon_size=16):
    button = QPushButton(text)
    button.setIcon(icon(icon_name, color, icon_size))
    button.setIconSize(QSize(icon_size, icon_size))
    button.setCursor(Qt.PointingHandCursor)
    return button


def tiny_button(text, icon_name=None, tooltip=None):
    button = QPushButton(text)
    button.setObjectName("cardAction")
    if icon_name:
        button.setIcon(icon(icon_name, MUTED, 14))
        button.setIconSize(QSize(14, 14))
    if tooltip:
        button.setToolTip(tooltip)
    button.setCursor(Qt.PointingHandCursor)
    return button


class ThumbLabel(QLabel):
    """Fixed-ratio thumbnail area that letterboxes its pixmap without distortion."""

    def __init__(self, width=240, height=135, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self.setFixedSize(width, height)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #07090a; border-radius: 7px; color: #5d666e;")

    def set_image(self, path_or_pixmap):
        if isinstance(path_or_pixmap, QPixmap):
            pix = path_or_pixmap
        else:
            pix = QPixmap(str(path_or_pixmap))
        if pix.isNull():
            self._pixmap = QPixmap()
            self.setPixmap(QPixmap())
            self.setText("нет превью")
            return
        self._pixmap = pix
        self._apply()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply()

    def _apply(self):
        if self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setText("")
        self.setPixmap(scaled)


class ElidedLabel(QLabel):
    """Single-line label that elides long text instead of growing the layout."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._full = str(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text):
        self._full = str(text)
        super().setText(self._full)
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        metrics = QFontMetrics(self.font())
        super().setText(metrics.elidedText(self._full, Qt.ElideRight, max(20, self.width())))


def clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def confirm(parent, title, text, ok_text="Удалить", danger=True):
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setText(text)
    box.setIcon(QMessageBox.Warning)
    ok = box.addButton(ok_text, QMessageBox.AcceptRole)
    if danger:
        ok.setObjectName("danger")
    box.addButton("Отмена", QMessageBox.RejectRole)
    box.exec()
    return box.clickedButton() is ok


def reveal_in_explorer(path):
    path = str(path)
    if not os.path.exists(path):
        return False
    try:
        if os.name == "nt":
            if os.path.isdir(path):
                subprocess.Popen(["explorer", path])
            else:
                subprocess.Popen(["explorer", "/select,", path])
        else:
            subprocess.Popen(["xdg-open", path if os.path.isdir(path) else os.path.dirname(path)])
        return True
    except OSError:
        return False


def open_file(path):
    path = str(path)
    if not os.path.exists(path):
        return False
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path])
        return True
    except OSError:
        return False


def format_duration(seconds):
    try:
        seconds = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "—"
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_relative(timestamp):
    """'только что', '5 минут назад', 'вчера', or a date for older items."""
    import time
    from datetime import datetime
    try:
        moment = datetime.fromisoformat(str(timestamp))
    except (TypeError, ValueError):
        return "—"
    delta = time.time() - moment.timestamp()
    if delta < 60:
        return "только что"
    if delta < 3600:
        return f"{int(delta // 60)} мин назад"
    if delta < 86400:
        return f"{int(delta // 3600)} ч назад"
    if delta < 172800:
        return "вчера"
    if delta < 604800:
        return f"{int(delta // 86400)} дн назад"
    return moment.strftime("%d.%m.%Y")


def human_size(num_bytes):
    try:
        value = float(num_bytes)
    except (TypeError, ValueError):
        return "—"
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if value < 1024 or unit == "ТБ":
            return f"{value:.0f} {unit}" if unit == "Б" else f"{value:.1f} {unit}"
        value /= 1024.0
    return "—"
