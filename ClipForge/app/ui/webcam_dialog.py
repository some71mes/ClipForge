"""Manual webcam-region picker dialog."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget
from pathlib import Path
from app.common import fmt_hms
from app.config import MUTED, TEXT


# ---------------------------------------------------------------------------
# Manual webcam-region picker
# ---------------------------------------------------------------------------
class RegionCanvas(QWidget):
    """Draw one or more normalized camera rectangles over a video frame."""

    regionsChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.regions: list[list[float]] = []
        self.selected = -1
        self.drag_start = None
        self.drag_current = None
        self.edit_mode = None
        self.edit_origin = None
        self.edit_region = None
        self.setMinimumSize(560, 315)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.CrossCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_frame(self, image):
        self.image = image
        self.selected = -1
        self.drag_start = None
        self.drag_current = None
        self.update()

    def set_regions(self, regions):
        self.regions = [[float(v) for v in r] for r in regions or []][:4]
        self.selected = -1
        self.update()
        self.regionsChanged.emit()

    def clear_regions(self):
        self.regions = []
        self.selected = -1
        self.update()
        self.regionsChanged.emit()

    def remove_selected(self):
        if 0 <= self.selected < len(self.regions):
            self.regions.pop(self.selected)
            self.selected = -1
            self.update()
            self.regionsChanged.emit()

    def _target_rect(self):
        if self.image is None or self.image.isNull():
            return QRectF()
        iw, ih = self.image.width(), self.image.height()
        aw, ah = self.width(), self.height()
        scale = min(aw / float(iw), ah / float(ih))
        width, height = iw * scale, ih * scale
        return QRectF((aw - width) / 2.0, (ah - height) / 2.0, width, height)

    def _to_norm(self, x, y):
        target = self._target_rect()
        if target.isEmpty():
            return None
        nx = (x - target.x()) / target.width()
        ny = (y - target.y()) / target.height()
        if nx < 0 or ny < 0 or nx > 1 or ny > 1:
            return None
        return nx, ny

    def _to_norm_clamped(self, x, y):
        target = self._target_rect()
        if target.isEmpty():
            return None
        nx = max(0.0, min(1.0, (x - target.x()) / target.width()))
        ny = max(0.0, min(1.0, (y - target.y()) / target.height()))
        return nx, ny

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#070709"))
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        if self.image is None or self.image.isNull():
            painter.setPen(QColor(MUTED))
            painter.drawText(self.rect(), Qt.AlignCenter, "Кадр не загружен")
            return
        target = self._target_rect()
        painter.drawImage(target, self.image)
        painter.setPen(QPen(QColor("#2f2f36"), 1))
        painter.drawRect(target)
        for index, region in enumerate(self.regions):
            rect = QRectF(
                target.x() + region[0] * target.width(),
                target.y() + region[1] * target.height(),
                region[2] * target.width(),
                region[3] * target.height(),
            )
            selected = index == self.selected
            painter.setPen(QPen(QColor(TEXT), 2.5 if selected else 1.8, Qt.DashLine if selected else Qt.SolidLine))
            painter.setBrush(QBrush(QColor(255, 255, 255, 38 if selected else 22)))
            painter.drawRect(rect)
            badge = QRectF(rect.x() + 5, rect.y() + 5, 24, 20)
            painter.setBrush(QBrush(QColor(8, 8, 10, 220)))
            painter.setPen(QPen(QColor(TEXT), 1))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            painter.drawText(badge, Qt.AlignCenter, str(index + 1))
        if self.drag_start and self.drag_current:
            painter.setPen(QPen(QColor(TEXT), 1.5, Qt.DashLine))
            painter.setBrush(QBrush(QColor(255, 255, 255, 18)))
            painter.drawRect(QRectF(self.drag_start, self.drag_current).normalized())

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or self.image is None:
            return
        self.setFocus()
        px, py = event.position().x(), event.position().y()
        point = self._to_norm(px, py)
        if point is None:
            self.selected = -1
            self.update()
            return
        target = self._target_rect()
        for index, region in enumerate(self.regions):
            x, y, w, h = region
            inside = x <= point[0] <= x + w and y <= point[1] <= y + h
            if inside:
                self.selected = index
                # Drag the lower-right handle to resize; drag the body to move.
                near_corner = (abs(point[0] - (x + w)) < 0.035 and
                               abs(point[1] - (y + h)) < 0.045)
                self.edit_mode = "resize" if near_corner else "move"
                self.edit_origin = point
                self.edit_region = list(region)
                self.update()
                return
        self.selected = -1
        self.edit_mode = None
        self.drag_start = event.position()
        self.drag_current = event.position()
        self.update()

    def mouseMoveEvent(self, event):
        point = self._to_norm_clamped(event.position().x(), event.position().y())
        if self.edit_mode and point is not None and 0 <= self.selected < len(self.regions):
            ox, oy = self.edit_origin
            x, y, w, h = self.edit_region
            dx, dy = point[0] - ox, point[1] - oy
            if self.edit_mode == "move":
                x = max(0.0, min(1.0 - w, x + dx))
                y = max(0.0, min(1.0 - h, y + dy))
            else:
                w = max(0.02, min(1.0 - x, w + dx))
                h = max(0.02, min(1.0 - y, h + dy))
            self.regions[self.selected] = [round(x, 5), round(y, 5), round(w, 5), round(h, 5)]
            self.edit_origin = point
            self.edit_region = list(self.regions[self.selected])
            self.update()
        elif self.drag_start is not None:
            self.drag_current = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if self.edit_mode:
            self.edit_mode = None
            self.edit_origin = None
            self.edit_region = None
            self.regionsChanged.emit()
            self.update()
            return
        if self.drag_start is None:
            return
        start = self._to_norm(self.drag_start.x(), self.drag_start.y())
        end = self._to_norm_clamped(event.position().x(), event.position().y())
        self.drag_start = None
        self.drag_current = None
        if start is None or end is None:
            self.update()
            return
        x1, x2 = sorted((start[0], end[0]))
        y1, y2 = sorted((start[1], end[1]))
        if x2 - x1 >= 0.02 and y2 - y1 >= 0.02:
            if len(self.regions) >= 4:
                self.regions.pop(0)
            self.regions.append([round(x1, 5), round(y1, 5), round(x2 - x1, 5), round(y2 - y1, 5)])
            self.selected = len(self.regions) - 1
        self.update()
        self.regionsChanged.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_selected()
        else:
            super().keyPressEvent(event)


class WebcamRegionDialog(QDialog):
    """Pick a frame and draw up to four webcam rectangles on it."""

    def __init__(self, video_path, duration, width, height, regions=None, frame_time=0.0, parent=None):
        super().__init__(parent)
        import cv2
        self.video_path = Path(video_path)
        self.duration = max(0.1, float(duration))
        self.video_width = int(width)
        self.video_height = int(height)
        self._regions = []
        self._frame_time = 0.0
        self._sync = False
        self.cap = cv2.VideoCapture(str(self.video_path))
        self.setWindowTitle("Ручной выбор веб-камеры — ClipForge")
        self.setModal(True)
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(
                min(1000, max(700, int(available.width() * 0.90))),
                min(760, max(560, int(available.height() * 0.90))),
            )
        else:
            self.resize(1000, 760)
        self.setMinimumSize(700, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)
        heading = QLabel("Ручной выбор областей веб-камеры")
        heading.setObjectName("title")
        heading.setStyleSheet("font-size: 22px; letter-spacing: 1px;")
        layout.addWidget(heading)
        hint = QLabel("Переместите ползунок на нужный кадр и обведите веб-камеру. Перетаскивайте прямоугольник для перемещения, его правый нижний угол — для изменения размера. "
                      "Можно добавить до четырёх областей. Режим их отображения выбирается в разделе «Создать клипы». "
                      "Выбор сохранится для этого видео.")
        hint.setObjectName("note")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.canvas = RegionCanvas()
        layout.addWidget(self.canvas, 1)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        controls.addWidget(QLabel("Кадр:"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(1, int(round(self.duration * 10))))
        controls.addWidget(self.slider, 1)
        self.time_spin = QDoubleSpinBox()
        self.time_spin.setRange(0.0, self.duration)
        self.time_spin.setDecimals(2)
        self.time_spin.setSingleStep(0.5)
        self.time_spin.setSuffix(" с")
        self.time_spin.setFixedWidth(125)
        controls.addWidget(self.time_spin)
        self.time_label = QLabel("")
        self.time_label.setObjectName("timing")
        self.time_label.setMinimumWidth(110)
        controls.addWidget(self.time_label)
        layout.addLayout(controls)

        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.remove_button = QPushButton("Удалить выбранную")
        self.clear_button = QPushButton("Очистить все")
        tools.addWidget(self.remove_button)
        tools.addWidget(self.clear_button)
        self.count_label = QLabel("Областей: 0")
        self.count_label.setObjectName("regionNote")
        tools.addWidget(self.count_label)
        tools.addStretch(1)
        layout.addLayout(tools)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("Сохранить области")
        buttons.button(QDialogButtonBox.Cancel).setText("Отмена")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(110)
        self.debounce.timeout.connect(self._load_frame)
        self.slider.valueChanged.connect(self._slider_changed)
        self.time_spin.valueChanged.connect(self._spin_changed)
        self.remove_button.clicked.connect(self.canvas.remove_selected)
        self.clear_button.clicked.connect(self.canvas.clear_regions)
        self.canvas.regionsChanged.connect(self._update_count)
        self.canvas.set_regions(regions or [])
        self._update_count()

        initial = min(self.duration, max(0.0, float(frame_time or 0.0)))
        self._sync = True
        self.time_spin.setValue(initial)
        self.slider.setValue(int(round(initial * 10)))
        self._sync = False
        self._load_frame()

    def _slider_changed(self, value):
        if self._sync:
            return
        self._sync = True
        self.time_spin.setValue(value / 10.0)
        self._sync = False
        self._update_time_label()
        self.debounce.start()

    def _spin_changed(self, value):
        if self._sync:
            return
        self._sync = True
        self.slider.setValue(int(round(float(value) * 10)))
        self._sync = False
        self._update_time_label()
        self.debounce.start()

    def _update_time_label(self):
        self.time_label.setText(f"/ {fmt_hms(self.duration)}")

    def _load_frame(self):
        import cv2
        seconds = float(self.time_spin.value())
        self.cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, frame = self.cap.read()
        if not ok and seconds > 0.05:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds - 0.5) * 1000.0)
            ok, frame = self.cap.read()
        if not ok:
            self.canvas.set_frame(None)
            self.count_label.setText("Не удалось прочитать кадр в этой точке")
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888).copy()
        self.canvas.set_frame(image)
        self._update_time_label()
        self._update_count()

    def _update_count(self):
        self.count_label.setText(f"Областей: {len(self.canvas.regions)}")

    def _accept(self):
        if not self.canvas.regions:
            answer = QMessageBox.question(
                self, "Области не заданы",
                "Вы не обвели ни одной веб-камеры. Сохранить без ручных областей "
                "(при обработке будет использовано автоопределение)?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self._regions = [list(region) for region in self.canvas.regions]
        self._frame_time = float(self.time_spin.value())
        self.accept()

    def regions(self):
        return list(self._regions)

    def frame_time(self):
        return self._frame_time

    def done(self, result):
        try:
            self.cap.release()
        except Exception:
            pass
        super().done(result)

    def closeEvent(self, event):
        try:
            self.cap.release()
        except Exception:
            pass
        super().closeEvent(event)
