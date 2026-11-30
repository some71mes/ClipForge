"""Main application window."""
from __future__ import annotations

import time
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTextEdit, QVBoxLayout, QWidget
from clipforge_core import AGGRESSION_CHOICES, CAPTION_STYLES, DEFAULT_CAPTION_STYLE, get_webcam_frame_time, get_webcam_regions, load_profile, load_webcam_db, read_json, sanitize_profile, save_profile, set_webcam_regions, webcam_video_key, write_json_atomic
from pathlib import Path
from app.common import fmt_hms
from app.config import APP_DIR, APP_NAME, CPU_THREADS, CPU_TOTAL, MODEL_SIZES, SETTINGS_PATH, WEBCAM_DB_PATH
from app.ffmpeg_tools import probe_video
from app.ui.theme import add_button_animations
from app.ui.webcam_dialog import WebcamRegionDialog
from app.whisper_setup import cuda_status, model_directory, model_files_present
from app.worker import Worker


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(1010, max(760, int(available.width() * 0.92)))
            height = min(920, max(600, int(available.height() * 0.92)))
            self.resize(width, height)
        else:
            self.resize(1010, 920)
        self.setMinimumSize(760, 600)
        self.worker = None
        self.t0 = 0.0
        self.cur = 0.0
        self.webcam_regions = []
        self._gpu_preference = None
        self._settings_loaded = False
        self._region_video_key = None

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(26, 20, 26, 18)
        outer.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("CLIPFORGE")
        title.setObjectName("title")
        subtitle = QLabel("ЛОКАЛЬНАЯ НАРЕЗКА ВИДЕО  ·  TIKTOK 9:16  ·  OFFLINE")
        subtitle.setObjectName("subtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles, 1)
        profile_buttons = QHBoxLayout()
        profile_buttons.setSpacing(4)
        self.load_profile_button = QPushButton("Загрузить профиль…")
        self.load_profile_button.setObjectName("quiet")
        self.save_profile_button = QPushButton("Сохранить профиль…")
        self.save_profile_button.setObjectName("quiet")
        self.save_profile_button.setToolTip("Настройки также автоматически сохраняются в settings.json при выходе.")
        self.load_profile_button.setToolTip("Загрузить JSON-профиль, сохранённый ранее.")
        self.load_profile_button.clicked.connect(self.load_named_profile)
        self.save_profile_button.clicked.connect(self.save_named_profile)
        profile_buttons.addWidget(self.load_profile_button)
        profile_buttons.addWidget(self.save_profile_button)
        header.addLayout(profile_buttons)
        outer.addLayout(header)
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFrameShape(QFrame.NoFrame)
        outer.addWidget(divider)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(2, 0, 8, 4)
        self.content_layout.setSpacing(8)
        self._build_source_group()
        self._build_webcam_group()
        self._build_montage_group()
        self._build_manual_group()
        note = QLabel(
            "Whisper работает полностью локально из папки aifortt. После установки интернет не нужен. "
            f"Нагрузка на процессор ограничена примерно половиной ({CPU_THREADS} из {CPU_TOTAL} потоков). "
            "Смех и аплодисменты определяются локальными аудио-эвристиками."
        )
        note.setObjectName("note")
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.content_layout.addWidget(note)
        self.content_layout.addStretch(1)
        self.scroll.setWidget(self.content)
        outer.addWidget(self.scroll, 1)

        bottom = QWidget()
        bottom.setObjectName("bottom")
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 12, 0, 0)
        bottom_layout.setSpacing(8)
        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        self.start = QPushButton("АНАЛИЗИРОВАТЬ И СОЗДАТЬ КЛИПЫ")
        self.start.setObjectName("primary")
        self.start.setCursor(Qt.PointingHandCursor)
        self.start.setMinimumHeight(48)
        self.start.clicked.connect(self.start_job)
        self.stop = QPushButton("СТОП")
        self.stop.setCursor(Qt.PointingHandCursor)
        self.stop.setMinimumHeight(48)
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.stop_job)
        buttons.addWidget(self.start, 1)
        buttons.addWidget(self.stop)
        bottom_layout.addLayout(buttons)
        status_row = QHBoxLayout()
        self.status = QLabel("Готов к работе")
        self.status.setObjectName("status")
        self.timing = QLabel("")
        self.timing.setObjectName("timing")
        self.timing.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.timing)
        bottom_layout.addLayout(status_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        bottom_layout.addWidget(self.progress)
        self.logbox = QTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setPlaceholderText("Здесь появится ход обработки…")
        self.logbox.setMinimumHeight(96)
        self.logbox.setMaximumHeight(150)
        bottom_layout.addWidget(self.logbox)
        outer.addWidget(bottom)

        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.tick)
        self.region_timer = QTimer(self)
        self.region_timer.setSingleShot(True)
        self.region_timer.setInterval(350)
        self.region_timer.timeout.connect(self.refresh_saved_regions)
        self.video.textChanged.connect(lambda _: self.region_timer.start())
        self.video.editingFinished.connect(self.refresh_saved_regions)

        self.toggle_cam(self.webcam.isChecked())
        self.toggle_manual(self.manual.isChecked() and self.webcam.isChecked())
        self.load_settings()
        add_button_animations(self)
        self.gpu.setText("Использовать GPU (проверка CUDA…)")
        self.gpu.setEnabled(False)
        QTimer.singleShot(250, self.detect_gpu)

    # ----- UI construction -------------------------------------------------
    @staticmethod
    def _form_group(title):
        box = QGroupBox(title)
        form = QFormLayout(box)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return box, form

    def _build_source_group(self):
        self.source_box, form = self._form_group("ИСХОДНЫЙ ФАЙЛ")
        self.video = QLineEdit()
        self.video.setPlaceholderText("Выберите исходное видео…")
        browse = QPushButton("Обзор…")
        browse.setCursor(Qt.PointingHandCursor)
        browse.clicked.connect(self.pick_video)
        row = QHBoxLayout()
        row.addWidget(self.video, 1)
        row.addWidget(browse)
        form.addRow("Видео:", row)
        self.output = QLineEdit(str(Path.home() / "Videos" / "ClipForge_Output"))
        browse_out = QPushButton("Папка…")
        browse_out.setCursor(Qt.PointingHandCursor)
        browse_out.clicked.connect(self.pick_output)
        row2 = QHBoxLayout()
        row2.addWidget(self.output, 1)
        row2.addWidget(browse_out)
        form.addRow("Результат:", row2)
        self.lang = QComboBox()
        self.lang.addItems(["Автоопределение", "Русский", "Английский"])
        form.addRow("Язык речи:", self.lang)
        self.model = QComboBox()
        installed_models = [size for size in MODEL_SIZES if model_files_present(model_directory(size))]
        self.model.addItems(installed_models or ["small"])
        self.model.setCurrentText("small")
        form.addRow("Модель:", self.model)
        self.gpu = QCheckBox("Использовать GPU (если доступно)")
        self.gpu.setToolTip("NVIDIA CUDA + CTranslate2. Если GPU недоступен или не запускается, программа автоматически перейдёт на CPU int8.")
        form.addRow("Ускорение:", self.gpu)
        self.content_layout.addWidget(self.source_box)

    def _build_montage_group(self):
        self.montage_box, form = self._form_group("МОНТАЖ")
        self.count = QSpinBox()
        self.count.setRange(1, 50)
        self.count.setValue(10)
        form.addRow("Максимум клипов:", self.count)
        self.aggression = QComboBox()
        self.aggression.addItems(list(AGGRESSION_CHOICES))
        self.aggression.setCurrentText("Баланс")
        self.aggression.setToolTip("«Больше клипов» — короткие частые фрагменты; «Меньше, но длиннее» — более глубокие моменты.")
        form.addRow("Агрессивность:", self.aggression)
        self.subtitle_style = QComboBox()
        self.subtitle_style.addItems(list(CAPTION_STYLES))
        self.subtitle_style.setCurrentText(DEFAULT_CAPTION_STYLE)
        self.subtitle_style.setToolTip("TikTok — крупные динамические субтитры с пословным появлением и жёлтыми ключевыми словами; "
                                       "Классика — строгие белые субтитры; Караоке — подсветка текущего слова; Неон — цветная обводка.")
        form.addRow("Стиль субтитров:", self.subtitle_style)
        self.audio = QCheckBox("Анализировать громкость, паузы, смех и аплодисменты")
        self.audio.setChecked(True)
        form.addRow("Аудиоанализ:", self.audio)
        self.banner_path = QLineEdit()
        self.banner_path.setPlaceholderText("Выберите видео с зелёным фоном…")
        self.banner_path.setToolTip(
            "Короткий ролик с зелёным фоном. Основное видео встаёт на паузу, "
            "баннер проигрывается целиком со своим звуком на скорости 1.1x, затем видео продолжается."
        )
        self.banner_browse = QPushButton("Обзор…")
        self.banner_browse.setCursor(Qt.PointingHandCursor)
        self.banner_browse.clicked.connect(self.pick_banner_video)
        banner_row = QHBoxLayout()
        banner_row.addWidget(self.banner_path, 1)
        banner_row.addWidget(self.banner_browse)
        form.addRow("Баннер (видео):", banner_row)
        self.banner_status = QLabel()
        self.banner_status.setObjectName("regionNote")
        self.banner_status.setWordWrap(True)
        self.banner_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.banner_status.setToolTip(
            "Видео баннера воспроизводится с первого кадра в каждой точке появления. "
            "Зелёный фон удаляется, изображение центрируется."
        )
        form.addRow("", self.banner_status)
        self.banner_path.textChanged.connect(self.refresh_banner_status)
        self.refresh_banner_status()
        self.content_layout.addWidget(self.montage_box)

    def pick_banner_video(self):
        current = self.banner_path.text().strip()
        start_dir = str(Path(current).expanduser().parent) if current else str(Path.home() / "Videos")
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать видео баннера", start_dir,
            "Видео (*.mp4 *.mov *.mkv *.avi *.webm);;Все файлы (*)",
        )
        if path:
            self.banner_path.setText(path)
            self.refresh_banner_status()

    def refresh_banner_status(self):
        value = self.banner_path.text().strip()
        if not value:
            self.banner_status.setText("Видео баннера не выбрано")
            self.banner_status.setToolTip("Нажмите «Обзор…» и выберите видео с зелёным фоном.")
            return
        path = Path(value).expanduser()
        if path.is_file():
            self.banner_status.setText("Файл баннера найден. Будет использован при обработке.")
            self.banner_status.setToolTip(str(path))
        else:
            self.banner_status.setText("Файл баннера не найден. Проверьте путь.")
            self.banner_status.setToolTip(str(path))

    def _build_webcam_group(self):
        self.webcam_box, form = self._form_group("ВЕБ-КАМЕРА")
        self.webcam = QCheckBox("В видео есть веб-камера (камера снизу 1/3)")
        self.webcam.setCursor(Qt.PointingHandCursor)
        self.webcam.setToolTip("Основное видео занимает верхние 2/3, веб-камера — нижнюю 1/3. "
                               "Программа найдёт камеру автоматически или использует области, выбранные вручную.")
        form.addRow("Режим:", self.webcam)
        self.cam_mode = QComboBox()
        self.cam_mode.addItems(["Заполнить кадр", "Вписать целиком (с размытием)"])
        form.addRow("Основное видео:", self.cam_mode)
        self.regions_button = QPushButton("Выбрать области…")
        self.regions_button.setCursor(Qt.PointingHandCursor)
        self.regions_button.clicked.connect(self.pick_webcam_regions)
        self.regions_summary = QLabel("Видео не выбрано")
        self.regions_summary.setObjectName("regionNote")
        self.regions_summary.setWordWrap(True)
        self.regions_summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row = QHBoxLayout()
        row.addWidget(self.regions_button)
        row.addWidget(self.regions_summary, 1)
        form.addRow("Области камер:", row)
        help_label = QLabel("Одна камера или несколько: обведите каждую область на выбранном кадре. "
                            "Сохранённые координаты автоматически используются при повторной обработке этого видео.")
        help_label.setObjectName("regionNote")
        help_label.setWordWrap(True)
        help_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        form.addRow("", help_label)
        self.webcam.toggled.connect(self.toggle_cam)
        self.content_layout.addWidget(self.webcam_box)

    def _slider_row(self, form, label, minimum, maximum, value, suffix, percent=False):
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        output = QLabel()
        output.setMinimumWidth(50)
        output.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        output.setObjectName("timing")

        def update(number):
            if percent:
                output.setText(f"{number}%")
            else:
                output.setText(f"{number:+d}")
        slider.valueChanged.connect(update)
        update(value)
        row.addWidget(slider, 1)
        row.addWidget(output)
        form.addRow(label, container)
        return slider

    def _build_manual_group(self):
        self.manual_box, form = self._form_group("РУЧНАЯ РАСКЛАДКА")
        self.manual = QCheckBox("Ручное масштабирование видео")
        self.manual.setChecked(True)
        self.manual.setToolTip("Включено по умолчанию. Масштабируйте основное видео и камеру, затем сдвигайте кадр ползунками.")
        self.manual.toggled.connect(self.toggle_manual)
        form.addRow("Режим:", self.manual)
        self.main_zoom = self._slider_row(form, "Основное видео · масштаб:", 100, 250, 100, "%", percent=True)
        self.main_dx = self._slider_row(form, "Основное видео · сдвиг X:", -100, 100, 0, "", percent=False)
        self.main_dy = self._slider_row(form, "Основное видео · сдвиг Y:", -100, 100, 0, "", percent=False)
        self.cam_zoom = self._slider_row(form, "Веб-камера · масштаб:", 100, 250, 100, "%", percent=True)
        self.cam_dx = self._slider_row(form, "Веб-камера · сдвиг X:", -100, 100, 0, "", percent=False)
        self.cam_dy = self._slider_row(form, "Веб-камера · сдвиг Y:", -100, 100, 0, "", percent=False)
        note = QLabel("Сначала увеличьте масштаб, затем сдвигайте кадр: сдвиг ограничен исходной областью и не может вернуть камеру в основной кадр.")
        note.setObjectName("regionNote")
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        form.addRow("", note)
        self.content_layout.addWidget(self.manual_box)
        self.manual_sliders = (self.main_zoom, self.main_dx, self.main_dy, self.cam_zoom, self.cam_dx, self.cam_dy)

    # ----- Settings and profiles ------------------------------------------
    def collect_options(self):
        return {
            "model": self.model.currentText(),
            "language": self.lang.currentText(),
            "max_clips": self.count.value(),
            "aggressiveness": self.aggression.currentText(),
            "subtitle_style": self.subtitle_style.currentText(),
            "webcam": self.webcam.isChecked(),
            "webcam_regions": list(self.webcam_regions),
            "bottom_mode": "fit" if self.cam_mode.currentIndex() == 1 else "fill",
            "manual_layout": self.manual.isChecked(),
            "main_zoom": self.main_zoom.value() / 100.0,
            "main_dx": self.main_dx.value() / 100.0,
            "main_dy": self.main_dy.value() / 100.0,
            "cam_zoom": self.cam_zoom.value() / 100.0,
            "cam_dx": self.cam_dx.value() / 100.0,
            "cam_dy": self.cam_dy.value() / 100.0,
            "use_gpu": self.gpu.isChecked(),
            "analyze_audio": self.audio.isChecked(),
            "banner_path": self.banner_path.text().strip(),
        }

    def collect_settings(self):
        data = self.collect_options()
        data.pop("webcam_regions", None)
        data["output_dir"] = self.output.text().strip()
        return data

    def apply_settings(self, data):
        clean = sanitize_profile(data)
        for combo, key in ((self.lang, "language"), (self.model, "model"),
                           (self.aggression, "aggressiveness"), (self.subtitle_style, "subtitle_style")):
            index = combo.findText(clean[key])
            if index >= 0:
                combo.setCurrentIndex(index)
        self.count.setValue(int(clean["max_clips"]))
        self.webcam.setChecked(bool(clean["webcam"]))
        self.cam_mode.setCurrentIndex(1 if clean["bottom_mode"] == "fit" else 0)
        self.manual.setChecked(bool(clean["manual_layout"]))
        self.main_zoom.setValue(int(round(clean["main_zoom"] * 100)))
        self.main_dx.setValue(int(round(clean["main_dx"] * 100)))
        self.main_dy.setValue(int(round(clean["main_dy"] * 100)))
        self.cam_zoom.setValue(int(round(clean["cam_zoom"] * 100)))
        self.cam_dx.setValue(int(round(clean["cam_dx"] * 100)))
        self.cam_dy.setValue(int(round(clean["cam_dy"] * 100)))
        self.audio.setChecked(bool(clean["analyze_audio"]))
        self._gpu_preference = bool(clean["use_gpu"])
        if self.gpu.isEnabled():
            self.gpu.setChecked(self._gpu_preference)
        self.banner_path.setText(str(clean.get("banner_path", "") or ""))
        self.refresh_banner_status()
        if clean.get("output_dir"):
            self.output.setText(str(clean["output_dir"]))
        self.toggle_cam(self.webcam.isChecked())
        self.toggle_manual(self.manual.isChecked() and self.webcam.isChecked())

    def load_settings(self):
        if SETTINGS_PATH.is_file():
            data = load_profile(SETTINGS_PATH)
            self.apply_settings(data)
            self._settings_loaded = True

    def save_settings(self):
        try:
            save_profile(SETTINGS_PATH, self.collect_settings())
        except Exception as exc:
            self.logbox.append(f"Не удалось сохранить настройки: {exc}")

    def save_named_profile(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить профиль", str(APP_DIR / "clipforge_profile.json"),
            "JSON (*.json);;Все файлы (*)",
        )
        if not path:
            return
        try:
            save_profile(path, self.collect_settings())
            self.status.setText("Профиль сохранён")
            self.logbox.append(f"Профиль сохранён: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Профиль не сохранён", str(exc))

    def load_named_profile(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить профиль", str(APP_DIR), "JSON (*.json);;Все файлы (*)",
        )
        if not path:
            return
        raw = read_json(path, None)
        if not isinstance(raw, dict):
            QMessageBox.critical(self, "Профиль не прочитан", "Файл не является корректным JSON-профилем.")
            return
        data = sanitize_profile(raw)
        self.apply_settings(data)
        self._settings_loaded = True
        self.status.setText("Профиль загружен")
        self.logbox.append(f"Профиль загружен: {path}")

    def detect_gpu(self):
        available, detail = cuda_status()
        if available:
            self.gpu.setEnabled(True)
            self.gpu.setText("Использовать GPU (NVIDIA CUDA)")
            self.gpu.setToolTip(detail + ". При ошибке загрузки программа сама перейдёт на CPU int8.")
            self.gpu.setChecked(bool(self._gpu_preference) if self._settings_loaded else True)
            self.logbox.append(f"GPU: {detail}.")
        else:
            self.gpu.setEnabled(False)
            self.gpu.setChecked(False)
            self.gpu.setText("Использовать GPU (CUDA не обнаружена)")
            self.gpu.setToolTip(detail + ". Будет использован CPU int8.")
            self.logbox.append(f"GPU недоступен: {detail}. Будет использован CPU int8.")

    # ----- Region selection / toggles -------------------------------------
    def toggle_cam(self, checked):
        for widget in (self.cam_mode, self.regions_button):
            widget.setEnabled(bool(checked))
        self.regions_summary.setEnabled(bool(checked))
        self.manual_box.setEnabled(bool(checked))
        self.toggle_manual(bool(checked) and self.manual.isChecked())

    def toggle_manual(self, checked):
        for widget in getattr(self, "manual_sliders", ()):  # populated after construction
            widget.setEnabled(bool(checked) and self.webcam.isChecked())

    def _update_region_note(self):
        if not self.video.text().strip() or not Path(self.video.text()).is_file():
            self.regions_summary.setText("Видео не выбрано")
            self.webcam_regions = []
            return
        if self.webcam_regions:
            self.regions_summary.setText(
                f"Сохранено областей: {len(self.webcam_regions)}. Они будут использованы вместо автоопределения."
            )
        else:
            self.regions_summary.setText("Ручные области не заданы — будет использовано автоопределение.")

    def refresh_saved_regions(self):
        video = self.video.text().strip()
        if not video or not Path(video).is_file():
            self.webcam_regions = []
            self._region_video_key = None
            self._update_region_note()
            return
        key = webcam_video_key(video)
        if key == self._region_video_key:
            return
        self._region_video_key = key
        self.webcam_regions = get_webcam_regions(load_webcam_db(WEBCAM_DB_PATH), video)
        self._update_region_note()

    def pick_webcam_regions(self):
        video = self.video.text().strip()
        if not video or not Path(video).is_file():
            QMessageBox.warning(self, "Нет видео", "Сначала выберите существующий видеофайл.")
            return
        try:
            duration, width, height = probe_video(video)
        except Exception as exc:
            QMessageBox.critical(
                self, "Не удалось открыть видео",
                "Для выбора кадра нужны FFmpeg/FFprobe.\n\n" + str(exc),
            )
            return
        self.refresh_saved_regions()
        db = load_webcam_db(WEBCAM_DB_PATH)
        frame_time = get_webcam_frame_time(db, video)
        dialog = WebcamRegionDialog(video, duration, width, height, self.webcam_regions, frame_time, self)
        add_button_animations(dialog)
        if dialog.exec() != QDialog.Accepted:
            return
        regions = dialog.regions()
        try:
            set_webcam_regions(db, video, regions, dialog.frame_time(), duration, width, height)
            write_json_atomic(WEBCAM_DB_PATH, db)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось сохранить области", str(exc))
            return
        self.webcam_regions = regions
        self.webcam.setChecked(True)
        self._update_region_note()
        self.logbox.append(f"Сохранено областей веб-камеры: {len(regions)}.")
        self.status.setText("Области веб-камеры сохранены")

    # ----- File pickers / job control -------------------------------------
    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать видео", "", "Видео (*.mp4 *.mkv *.mov *.avi *.webm);;Все файлы (*)",
        )
        if path:
            self.video.setText(path)
            self.refresh_saved_regions()

    def pick_output(self):
        path = QFileDialog.getExistingDirectory(self, "Папка результата", self.output.text())
        if path:
            self.output.setText(path)

    def set_running(self, running):
        self.start.setEnabled(not running)
        self.stop.setEnabled(running)
        for group in (self.source_box, self.montage_box, self.webcam_box, self.manual_box):
            group.setEnabled(not running)
        self.load_profile_button.setEnabled(not running)
        self.save_profile_button.setEnabled(not running)
        if running:
            self.t0 = time.time()
            self.cur = 0.0
            self.timing.setText("Прошло 00:00")
            self.clock.start()
        else:
            self.clock.stop()
            self.stop.setText("СТОП")
            self.toggle_cam(self.webcam.isChecked())

    def start_job(self):
        video = self.video.text().strip()
        if not video or not Path(video).is_file():
            QMessageBox.warning(self, "Нет видео", "Выберите существующий видеофайл.")
            return
        if not self.output.text().strip():
            QMessageBox.warning(self, "Нет папки", "Укажите папку результата.")
            return
        self.refresh_banner_status()
        banner_value = self.banner_path.text().strip()
        if not banner_value:
            QMessageBox.critical(
                self, "Не выбрано видео баннера",
                "Выберите видео баннера в блоке «Монтаж».\n\n"
                "Это должен быть короткий видеофайл с зелёным фоном.",
            )
            self.status.setText("Не выбрано видео баннера")
            return
        banner_file = Path(banner_value).expanduser()
        if not banner_file.is_file():
            QMessageBox.critical(
                self, "Не найден баннер",
                "Видео баннера не найдено:\n\n"
                f"{banner_file}\n\n"
                "Выберите существующий файл в блоке «Монтаж» и повторите запуск.",
            )
            self.status.setText("Не найден баннер")
            return
        self.refresh_saved_regions()
        self.logbox.clear()
        self.on_progress(0)
        self.status.setText("Запуск…")
        self.set_running(True)
        options = self.collect_options()
        self.worker = Worker(video, self.output.text().strip(), options)
        self.worker.message.connect(self.logbox.append)
        self.worker.progress.connect(self.on_progress)
        self.worker.stage.connect(self.status.setText)
        self.worker.done.connect(self.finished)
        self.worker.failed.connect(self.error)
        self.worker.stopped.connect(self.was_stopped)
        self.worker.start()

    def stop_job(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.stop.setEnabled(False)
            self.stop.setText("Остановка…")
            self.status.setText("Останавливаю обработку…")

    def on_progress(self, permille):
        self.cur = permille / 10.0
        self.progress.setValue(permille)
        self.progress.setFormat(f"{self.cur:.1f}%")

    def tick(self):
        elapsed = time.time() - self.t0
        text = f"Прошло {fmt_hms(elapsed)}"
        if self.cur >= 3.0:
            text += f"  ·  осталось ≈ {fmt_hms(elapsed * (100.0 - self.cur) / self.cur)}"
        self.timing.setText(text)

    def finished(self, path):
        self.tick()
        self.set_running(False)
        self.status.setText("Готово")
        self.logbox.append(f"\nГОТОВО. Файлы сохранены: {path}")
        QMessageBox.information(self, "Готово", f"Клипы и отчёты сохранены в:\n{path}")

    def error(self, msg):
        self.set_running(False)
        self.status.setText("Ошибка")
        self.logbox.append("\nОШИБКА:\n" + msg)
        QMessageBox.critical(self, "Не удалось обработать видео", msg[:1800])

    def was_stopped(self):
        self.set_running(False)
        self.status.setText("Остановлено")
        self.logbox.append("\nОбработка остановлена пользователем.")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            if QMessageBox.question(
                self, "Выход", "Идёт обработка видео. Остановить её и закрыть программу?"
            ) != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.requestInterruption()
            if not self.worker.wait(15000):
                QMessageBox.warning(self, "Обработка не завершилась", "Дождитесь остановки FFmpeg и закройте программу ещё раз.")
                event.ignore()
                return
        self.save_settings()
        event.accept()
