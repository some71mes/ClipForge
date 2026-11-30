"""ClipForge workspace shell: navigation, projects, gallery and full-video flow.

The legacy processing pipeline remains in ``app.worker.Worker`` and is called
from FullVideoPage; this module adds the product-level workspace around it.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal, QUrl, QSize
from PySide6.QtGui import QPixmap, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSlider, QSpinBox, QTabWidget, QTextEdit, QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PySide6.QtMultimediaWidgets import QVideoWidget
    QT_MULTIMEDIA_AVAILABLE = True
except Exception:
    QMediaPlayer = QAudioOutput = QVideoWidget = None
    QT_MULTIMEDIA_AVAILABLE = False

from clipforge_core import (
    AGGRESSION_CHOICES, CAPTION_STYLES, DEFAULT_CAPTION_STYLE, get_webcam_regions,
    load_profile, load_webcam_db, read_json, sanitize_profile, save_profile,
    get_webcam_frame_time, get_webcam_enabled, set_webcam_regions, write_json_atomic,
)
from app.config import (
    ACCENT, ACCENT_INK, APP_DIR, APP_NAME, APP_SETTINGS_PATH, BANNER_LIBRARY_DIR, BG,
    CPU_THREADS, CPU_TOTAL, ERROR_LOG, MODEL_ROOT, PROJECTS_ROOT, SETTINGS_PATH,
    SURFACE, SURFACE_2, TEXT, MUTED, WEBCAM_DB_PATH, OUTPUT_ROOT, TEMP_ROOT,
)
from app.common import fmt_hms
from app.ffmpeg_tools import probe_video
from app.ui.webcam_dialog import WebcamRegionDialog
from app.logbus import LogBus
from app.media import make_thumbnail, probe
from app.model_catalog import CATALOG, detect_hardware, model_diagnostics, model_state
from app.projects import Project, ProjectError, ProjectStore
from app.settings_store import SettingsStore
from app.cleanup import cleanup_temporary_files
from app.faces import download_yunet_model, yunet_model_installed
from app.camera_layout import validate_webcam_layout, webcam_layout_enabled
from app.vision import analyze_frames
from app.vision_models import VISION_MODELS, install_vision_model, vision_model_installed, vision_runtime_available
from app.tasks import CANCELLED, DONE, ERROR, PENDING, RUNNING, TaskQueue
from app.ui.icons import icon
from app.ui.theme import add_button_animations
from app.ui.widgets import (
    Card, ElidedLabel, FlowLayout, ThumbLabel, badge, clear_layout, confirm,
    divider, format_duration, format_relative, human_size, muted, open_file,
    reveal_in_explorer, tiny_button,
)
from app.whisper_setup import model_directory, model_files_present
from app.worker import Worker
from app.whisper_setup import run_whisper_installer


# Avoid a hard dependency on a helper that is not part of the legacy module.
def _fmt_size(value):
    return human_size(value)


class EmptyState(QWidget):
    action = Signal()

    def __init__(self, title, text, button_text="Создать проект", icon_name="spark", parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(9)
        art = QLabel()
        art.setPixmap(icon(icon_name, ACCENT, 34).pixmap(34, 34))
        art.setAlignment(Qt.AlignCenter)
        layout.addWidget(art)
        heading = QLabel(title)
        heading.setObjectName("pageTitle")
        heading.setAlignment(Qt.AlignCenter)
        layout.addWidget(heading)
        detail = muted(text, True)
        detail.setAlignment(Qt.AlignCenter)
        detail.setMaximumWidth(460)
        layout.addWidget(detail)
        if button_text:
            action = QPushButton(button_text)
            action.setObjectName("primary")
            action.setCursor(Qt.PointingHandCursor)
            action.clicked.connect(self.action)
            layout.addWidget(action, 0, Qt.AlignCenter)


class SectionHeader(QWidget):
    def __init__(self, title, subtitle="", parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        labels = QVBoxLayout()
        labels.setSpacing(2)
        heading = QLabel(title)
        heading.setObjectName("pageTitle")
        labels.addWidget(heading)
        if subtitle:
            labels.addWidget(muted(subtitle))
        row.addLayout(labels, 1)


def _panel(title=None):
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    if title:
        label = QLabel(title.upper())
        label.setObjectName("section")
        layout.addWidget(label)
    return frame, layout


class ProjectCard(Card):
    def __init__(self, project: Project, on_open, on_menu=None, parent=None):
        super().__init__(parent)
        self.project = project
        self.setFixedSize(286, 238)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 9)
        layout.setSpacing(7)
        thumb = ThumbLabel(264, 135)
        image = project.display_thumbnail()
        if image:
            thumb.set_image(image)
        else:
            thumb.setText("ПРОЕКТ")
        layout.addWidget(thumb)
        title = ElidedLabel(project.name)
        title.setStyleSheet("font-weight: 700; font-size: 14px;")
        layout.addWidget(title)
        info = QHBoxLayout()
        info.setSpacing(6)
        info.addWidget(badge({"draft": "Черновик", "source": "Исходник", "analyzed": "Проанализирован", "generated": "Готов"}.get(project.status, project.status), "accent" if project.status == "generated" else "muted"))
        info.addWidget(muted(f"{len(project.clips)} клипов"))
        info.addStretch(1)
        layout.addLayout(info)
        layout.addWidget(muted(format_relative(project.modified)))
        self.clicked.connect(on_open)
        if on_menu:
            self.setContextMenuPolicy(Qt.CustomContextMenu)
            self.customContextMenuRequested.connect(lambda pos: on_menu(self, pos))


class ClipCard(Card):
    def __init__(self, project: Project, clip: dict, on_open, on_delete, on_toggle_favorite, parent=None):
        super().__init__(parent)
        self.project, self.clip = project, clip
        self.setFixedSize(286, 252)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 9)
        layout.setSpacing(7)
        thumb = ThumbLabel(264, 140)
        image = project.thumb_file(clip)
        if image.is_file():
            thumb.set_image(image)
        else:
            thumb.setText("НЕТ ПРЕВЬЮ")
        layout.addWidget(thumb)
        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        title = ElidedLabel(clip.get("name", "Клип"))
        title.setStyleSheet("font-weight: 600; font-size: 14px;")
        title_row.addWidget(title, 1)
        self.favorite_button = QPushButton("★" if clip.get("favorite") else "☆")
        self.favorite_button.setObjectName("favorite")
        self.favorite_button.setCheckable(True)
        self.favorite_button.setChecked(bool(clip.get("favorite")))
        self.favorite_button.setFixedSize(30, 28)
        self.favorite_button.setToolTip("Убрать из избранного" if clip.get("favorite") else "Добавить в избранное")
        self.favorite_button.clicked.connect(
            lambda checked=False: on_toggle_favorite(clip, bool(checked))
        )
        title_row.addWidget(self.favorite_button)
        layout.addLayout(title_row)
        meta = QHBoxLayout()
        meta.addWidget(muted(format_duration(clip.get("duration", 0))))
        meta.addWidget(muted(f"{clip.get('width', 1080)}×{clip.get('height', 1920)}"))
        meta.addStretch(1)
        play = tiny_button("Просмотр", "eye")
        play.clicked.connect(lambda: on_open(clip))
        delete = tiny_button("Удалить", "trash")
        delete.clicked.connect(lambda: on_delete(clip))
        meta.addWidget(play)
        meta.addWidget(delete)
        layout.addLayout(meta)
        layout.addWidget(muted(format_relative(clip.get("created", ""))))
        self.clicked.connect(lambda: on_open(clip))


class HomePage(QWidget):
    open_project = Signal(object)
    create_project = Signal()
    open_clips = Signal()

    def __init__(self, store: ProjectStore, parent=None):
        super().__init__(parent)
        self.store = store
        self.projects_layout = None
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 26)
        root.setSpacing(20)

        hero = QFrame()
        hero.setObjectName("card")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)
        copy = QVBoxLayout()
        copy.setSpacing(7)
        title = QLabel("Добро пожаловать в ClipForge")
        title.setObjectName("pageTitle")
        copy.addWidget(title)
        desc = muted("Локальный анализ длинных видео, поиск сильных моментов и быстрый монтаж клипов — без отправки исходников в облако.", True)
        desc.setMaximumWidth(690)
        copy.addWidget(desc)
        actions = QHBoxLayout()
        create = QPushButton("Создать проект")
        create.setObjectName("primary")
        create.clicked.connect(self.create_project)
        actions.addWidget(create)
        actions.addStretch(1)
        copy.addLayout(actions)
        hero_layout.addLayout(copy, 1)
        stats = QVBoxLayout()
        stats.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        stat_value = QLabel("—")
        stat_value.setObjectName("pageTitle")
        stat_value.setAlignment(Qt.AlignRight)
        self.project_count = stat_value
        stats.addWidget(stat_value)
        stat_text = muted("проектов в библиотеке")
        stat_text.setAlignment(Qt.AlignRight)
        stats.addWidget(stat_text)
        hero_layout.addLayout(stats)
        root.addWidget(hero)

        toolbar = QHBoxLayout()
        label = QLabel("Недавние проекты")
        label.setObjectName("pageTitle")
        toolbar.addWidget(label)
        toolbar.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск проектов…")
        self.search.setFixedWidth(240)
        self.search.textChanged.connect(self.refresh)
        toolbar.addWidget(self.search)
        root.addLayout(toolbar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        self.projects_layout = FlowLayout(container, spacing=12)
        scroll.setWidget(container)
        root.addWidget(scroll, 1)
        self.refresh()

    def _open_existing(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть исходное видео", "", "Видео (*.mp4 *.mkv *.mov *.avi *.webm);;Все файлы (*)")
        if not path:
            return
        try:
            meta = probe(path)
        except Exception as exc:
            QMessageBox.critical(self, "Видео не прочитано", str(exc))
            return
        project = self.store.create(Path(path).stem, path, meta)
        self.open_project.emit(project)

    def refresh(self):
        if self.projects_layout is None:
            return
        clear_layout(self.projects_layout)
        projects = self.store.list()
        query = self.search.text().strip().casefold() if hasattr(self, "search") else ""
        if query:
            projects = [p for p in projects if query in p.name.casefold()]
        self.project_count.setText(str(len(self.store.list())))
        if not projects:
            empty = EmptyState("Пока нет проектов", "Создайте проект, чтобы сохранить исходное видео, анализ и независимые клипы.", "Создать первый проект")
            empty.action.connect(self.create_project)
            self.projects_layout.addWidget(empty)
            return
        for project in projects:
            self.projects_layout.addWidget(ProjectCard(project, lambda p=project: self.open_project.emit(p)))


class ClipsPage(QWidget):
    create_project = Signal()

    def __init__(self, store: ProjectStore, parent=None):
        super().__init__(parent)
        self.store = store
        self.layout_flow = None
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 26)
        root.setSpacing(16)
        header = QHBoxLayout()
        labels = QVBoxLayout()
        heading = QLabel("Готовые клипы")
        heading.setObjectName("pageTitle")
        labels.addWidget(heading)
        labels.addWidget(muted("Просмотр, удаление и избранное для готовых видео"))
        header.addLayout(labels, 1)
        self.favorites_filter = QPushButton("★ Избранное")
        self.favorites_filter.setObjectName("chip")
        self.favorites_filter.setCheckable(True)
        self.favorites_filter.toggled.connect(self.refresh)
        header.addWidget(self.favorites_filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск клипов…")
        self.search.setFixedWidth(240)
        self.search.textChanged.connect(self.refresh)
        header.addWidget(self.search)
        root.addLayout(header)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        self.layout_flow = FlowLayout(container, spacing=12)
        scroll.setWidget(container)
        root.addWidget(scroll, 1)
        self.refresh()

    def refresh(self, *_):
        if self.layout_flow is None:
            return
        clear_layout(self.layout_flow)
        query = self.search.text().strip().casefold()
        favorites_only = self.favorites_filter.isChecked()
        found = []
        for project in self.store.list():
            for clip in project.clips:
                if favorites_only and not bool(clip.get("favorite", False)):
                    continue
                if query and query not in str(clip.get("name", "")).casefold():
                    continue
                found.append((project, clip))
        if not found:
            title = "В избранном пока пусто" if favorites_only else "Галерея пока пуста"
            detail = ("Отмечайте клипы звездой, чтобы собрать отдельную подборку."
                      if favorites_only else "Сначала загрузите полное видео и запустите генерацию клипов.")
            empty = EmptyState(title, detail, "Создать проект" if not favorites_only else "", "clips")
            empty.action.connect(self.create_project)
            self.layout_flow.addWidget(empty)
            return
        for project, clip in found:
            self.layout_flow.addWidget(ClipCard(
                project, clip,
                lambda c, p=project: self._view(p, c),
                lambda c, p=project: self._delete(p, c),
                lambda c, value, p=project: self._toggle_favorite(p, c, value),
            ))

    def _view(self, project, clip):
        output_file = Path(str(clip.get("output_file", ""))) if clip.get("output_file") else None
        managed_file = project.clip_file(clip)
        target = output_file if output_file and output_file.is_file() else managed_file
        if not target.is_file():
            QMessageBox.warning(self, "Видео не найдено", "Файл готового клипа отсутствует на диске.")
            return
        if not open_file(target):
            QMessageBox.warning(self, "Не удалось открыть видео", "Проверьте приложение, назначенное для воспроизведения видео.")

    def _toggle_favorite(self, project, clip, favorite):
        try:
            project.set_favorite(clip.get("id"), favorite)
        except ProjectError as exc:
            QMessageBox.warning(self, "Не удалось обновить избранное", str(exc))
        self.refresh()

    def _delete(self, project, clip):
        if confirm(self, "Удалить клип?", f"«{clip.get('name', 'Клип')}» будет удалён из библиотеки и папки готовых клипов."):
            output_file = Path(str(clip.get("output_file", ""))) if clip.get("output_file") else None
            project.remove_clip(clip.get("id"))
            if output_file and output_file.is_file():
                try:
                    output_file.unlink()
                except OSError as exc:
                    QMessageBox.warning(self, "Не удалось удалить файл", str(exc))
            self.refresh()


class FullVideoPage(QWidget):
    project_changed = Signal(object)
    show_clips = Signal()

    def __init__(self, store: ProjectStore, log: LogBus, queue=None, settings=None, parent=None):
        super().__init__(parent)
        self.store, self.log, self.queue, self.settings = store, log, queue, settings
        self.project = None
        self.worker = None
        self.started_at = 0
        self.current_meta = None
        self.webcam_regions = []
        self._gpu_preference = None
        self._gpu_available = False
        self._job_project = None
        self._vision_task = None
        self._vision_model_id = None
        self._preview_duration = 0
        self._face_model_task = None
        self.selected_banner_path = ""
        if self.settings is not None:
            self.selected_banner_path = str(self.settings.get("video", "banner_path", "") or "")
        if not self.selected_banner_path:
            legacy_banner = str(load_profile(SETTINGS_PATH).get("banner_path") or "")
            self.selected_banner_path = legacy_banner if Path(legacy_banner).is_file() else ""
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)
        header = QHBoxLayout()
        self.header_title = QLabel("Создать клипы")
        self.header_title.setObjectName("pageTitle")
        header.addWidget(self.header_title, 1)
        self.project_label = muted("Проект не выбран")
        header.addWidget(self.project_label)
        root.addLayout(header)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._video_tab(), "Видео")
        self.tabs.addTab(self._banner_tab(), "Баннер")
        self.tabs.addTab(self._models_tab(), "ИИ-модели")
        self.tabs.addTab(self._generation_tab(), "Генерация клипов")
        self.tabs.addTab(self._results_tab(), "Результаты")
        root.addWidget(self.tabs, 1)
        self._set_source_state(False)
        self.video_edit.editingFinished.connect(self.apply_source)
        if self.queue is not None:
            self.queue.task_finished.connect(self._model_task_finished)

    def _video_tab(self):
        page = QWidget(); root = QVBoxLayout(page); root.setContentsMargins(16, 16, 16, 16); root.setSpacing(12)
        panel, layout = _panel("Исходный файл")
        row = QHBoxLayout()
        self.video_edit = QLineEdit(); self.video_edit.setPlaceholderText("Выберите длинное исходное видео…")
        browse = QPushButton("Выбрать файл…"); browse.clicked.connect(self.pick_video)
        row.addWidget(self.video_edit, 1); row.addWidget(browse); layout.addLayout(row)
        self.video_info = muted("Оригинал останется неизменным.", True); layout.addWidget(self.video_info)
        self.webcam_present = QCheckBox("В видео присутствует веб-камера")
        self.webcam_present.toggled.connect(self._toggle_webcam_picker)
        self.webcam_present.toggled.connect(self._persist_webcam_enabled)
        layout.addWidget(self.webcam_present)
        self.webcam_pick_button = QPushButton("Выбрать область веб-камеры")
        self.webcam_pick_button.setEnabled(False)
        self.webcam_pick_button.clicked.connect(self.pick_webcam_region)
        layout.addWidget(self.webcam_pick_button, 0, Qt.AlignLeft)
        self.webcam_region_label = muted("Область веб-камеры не выбрана")
        layout.addWidget(self.webcam_region_label)
        root.addWidget(panel)
        if QT_MULTIMEDIA_AVAILABLE:
            self.video_preview = QVideoWidget()
            self.video_preview.setObjectName("previewArea")
            self.video_preview.setMinimumHeight(300)
            self.preview_player = QMediaPlayer(self)
            self.preview_audio = QAudioOutput(self)
            self.preview_player.setAudioOutput(self.preview_audio)
            self.preview_player.setVideoOutput(self.video_preview)
            self.preview_player.errorOccurred.connect(self._preview_error)
            root.addWidget(self.video_preview, 1)
            preview_controls = QHBoxLayout()
            self.preview_play = QPushButton("Воспроизвести")
            self.preview_play.clicked.connect(self._toggle_preview)
            self.preview_position = QSlider(Qt.Horizontal)
            self.preview_position.setRange(0, 0)
            self.preview_position.sliderMoved.connect(self.preview_player.setPosition)
            self.preview_player.positionChanged.connect(self.preview_position.setValue)
            self.preview_player.durationChanged.connect(lambda value: self.preview_position.setRange(0, max(0, value)))
            preview_controls.addWidget(self.preview_play)
            preview_controls.addWidget(self.preview_position, 1)
            root.addLayout(preview_controls)
        else:
            self.video_preview = QLabel("Для воспроизведения установите компонент PySide6 QtMultimedia")
            self.video_preview.setObjectName("previewArea")
            self.video_preview.setAlignment(Qt.AlignCenter)
            self.video_preview.setMinimumHeight(300)
            root.addWidget(self.video_preview, 1)
        bottom = QHBoxLayout()
        self.replace_btn = QPushButton("Заменить исходник"); self.replace_btn.clicked.connect(self.pick_video)
        bottom.addWidget(self.replace_btn); bottom.addStretch(1)
        root.addLayout(bottom)
        return page

    def _banner_tab(self):
        """Explicit banner chooser used by every clip in the next generation run."""
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        panel, layout = _panel("Баннер для всех создаваемых клипов")
        layout.addWidget(muted("Выберите один ролик из библиотеки. Он будет использоваться во всех клипах текущего запуска.", True))
        self.banner_choice_list = QListWidget()
        self.banner_choice_list.setIconSize(QSize(176, 100))
        self.banner_choice_list.setSpacing(6)
        self.banner_choice_list.setMinimumHeight(220)
        self.banner_choice_list.currentItemChanged.connect(self._banner_choice_changed)
        self.banner_choice_list.itemDoubleClicked.connect(lambda _item: self._select_generation_banner())
        layout.addWidget(self.banner_choice_list, 1)

        actions = QHBoxLayout()
        self.banner_import_button = QPushButton("Импортировать баннер…")
        self.banner_import_button.clicked.connect(self._import_generation_banner)
        actions.addWidget(self.banner_import_button)
        self.banner_apply_button = QPushButton("Использовать выбранный баннер")
        self.banner_apply_button.setObjectName("primary")
        self.banner_apply_button.setEnabled(False)
        self.banner_apply_button.clicked.connect(self._select_generation_banner)
        actions.addWidget(self.banner_apply_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.banner_selection_status = muted("Баннер не выбран", True)
        self.banner_selection_status.setWordWrap(True)
        layout.addWidget(self.banner_selection_status)
        root.addWidget(panel, 1)
        self._refresh_banner_choices()
        return page

    def _banner_sources(self):
        paths = []
        for folder in (BANNER_LIBRARY_DIR, APP_DIR / "banner"):
            try:
                if folder.is_dir():
                    paths.extend(path for path in folder.iterdir()
                                 if path.is_file() and not path.name.startswith("."))
            except OSError:
                continue
        unique = {}
        if self.selected_banner_path and Path(self.selected_banner_path).is_file():
            paths.append(Path(self.selected_banner_path))
        for path in paths:
            try:
                unique[str(path.resolve()).casefold()] = path
            except OSError:
                continue
        return sorted(unique.values(), key=lambda item: item.name.casefold())

    def _refresh_banner_choices(self):
        if not hasattr(self, "banner_choice_list"):
            return
        self.banner_choice_list.clear()
        selected_row = -1
        from app.media import make_thumbnail, probe
        thumb_dir = BANNER_LIBRARY_DIR / ".thumbnails"
        for path in self._banner_sources():
            try:
                meta = probe(path)
                import hashlib
                cache_key = hashlib.sha1(
                    f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}".encode("utf-8")
                ).hexdigest()
                thumb_path = thumb_dir / (cache_key + ".jpg")
                if not thumb_path.is_file():
                    make_thumbnail(path, thumb_path, at=0.0, width=360)
                item = QListWidgetItem(
                    f"{path.name}  ·  {format_duration(meta.get('duration', 0))}"
                )
                item.setData(Qt.UserRole, str(path.resolve()))
                item.setToolTip(str(path))
                item.setSizeHint(QSize(0, 112))
                if thumb_path.is_file():
                    item.setIcon(QIcon(QPixmap(str(thumb_path))))
                self.banner_choice_list.addItem(item)
                if self.selected_banner_path and str(path.resolve()).casefold() == str(Path(self.selected_banner_path).resolve()).casefold():
                    selected_row = self.banner_choice_list.count() - 1
            except Exception as exc:
                item = QListWidgetItem(f"{path.name}  ·  не удалось прочитать видео")
                item.setData(Qt.UserRole, str(path.resolve()))
                item.setToolTip(str(exc))
                self.banner_choice_list.addItem(item)
        if selected_row >= 0:
            self.banner_choice_list.setCurrentRow(selected_row)
            self.banner_selection_status.setText(f"Выбран: {Path(self.selected_banner_path).name}")
        elif self.selected_banner_path and not Path(self.selected_banner_path).is_file():
            self.selected_banner_path = ""
            self.banner_selection_status.setText("Ранее выбранный баннер не найден. Выберите другой.")
        elif not self.selected_banner_path:
            self.banner_selection_status.setText("Баннер не выбран. Выберите его перед генерацией.")
        self._banner_choice_changed(self.banner_choice_list.currentItem(), None)

    def _banner_choice_changed(self, current, _previous):
        if not hasattr(self, "banner_apply_button"):
            return
        valid = bool(current and current.data(Qt.UserRole) and Path(str(current.data(Qt.UserRole))).is_file())
        self.banner_apply_button.setEnabled(valid)

    def _select_generation_banner(self):
        item = self.banner_choice_list.currentItem() if hasattr(self, "banner_choice_list") else None
        if item is None:
            return
        candidate = Path(str(item.data(Qt.UserRole) or ""))
        if not candidate.is_file():
            QMessageBox.warning(self, "Баннер не найден", "Выберите доступный видеофайл из библиотеки.")
            return
        self.selected_banner_path = str(candidate.resolve())
        if self.settings is not None:
            self.settings.set("video", "banner_path", self.selected_banner_path)
        self.banner_selection_status.setText(f"Выбран для всех клипов: {candidate.name}")
        self.log.success(f"Выбран баннер для генерации: {candidate.name}", "banner")

    def _import_generation_banner(self):
        source, _ = QFileDialog.getOpenFileName(
            self, "Импортировать видео баннера", "",
            "Видео (*.mp4 *.mov *.mkv *.avi *.webm);;Все файлы (*)",
        )
        if not source:
            return
        BANNER_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
        src = Path(source)
        destination = BANNER_LIBRARY_DIR / src.name
        if destination.exists() and destination.resolve() != src.resolve():
            destination = BANNER_LIBRARY_DIR / f"{src.stem}_{int(time.time())}{src.suffix}"
        if destination.resolve() != src.resolve():
            shutil.copy2(src, destination)
        self._refresh_banner_choices()
        for index in range(self.banner_choice_list.count()):
            item = self.banner_choice_list.item(index)
            if str(item.data(Qt.UserRole) or "").casefold() == str(destination.resolve()).casefold():
                self.banner_choice_list.setCurrentRow(index)
                self._select_generation_banner()
                break
        self.log.success(f"Баннер добавлен в библиотеку: {destination.name}", "banner")

    def _models_tab(self):
        """Compact, scrollable model settings with short labels and safe rows."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(16, 16, 16, 18)
        root.setSpacing(12)

        saved_settings = read_json(APP_SETTINGS_PATH, {}) or {}
        saved_models = (self.settings.get("models", default={}) if self.settings is not None
                        else (saved_settings.get("models", {}) if isinstance(saved_settings, dict) else {}))
        self._preferred_model_id = str(saved_models.get("asr", "small")) if isinstance(saved_models, dict) else "small"
        self._gpu_preference = bool(self.settings.get("performance", "use_gpu", True)) if self.settings else True

        # Speech model card. The former PC tier selector and raw hardware
        # inventory are intentionally removed; the user selects the model.
        speech_panel, speech_layout = _panel("Модель речи")
        speech_layout.addWidget(muted("Whisper", True))
        self.asr_combo = QComboBox()
        self.asr_combo.setMinimumHeight(36)
        self.asr_combo.currentIndexChanged.connect(self._selected_model_changed)
        speech_layout.addWidget(self.asr_combo)

        self.gpu = QCheckBox("Использовать CUDA")
        self.gpu.setEnabled(False)
        self.gpu.toggled.connect(self._gpu_preference_changed)
        speech_layout.addWidget(self.gpu)

        self.model_name_label = muted("Модель не выбрана", True)
        self.model_name_label.setWordWrap(True)
        speech_layout.addWidget(self.model_name_label)
        self.model_progress = QProgressBar()
        self.model_progress.setRange(0, 100)
        self.model_progress.setValue(0)
        self.model_progress.setTextVisible(False)
        self.model_progress.setFixedHeight(18)
        speech_layout.addWidget(self.model_progress)
        self.model_status = muted("Выберите Whisper", True)
        self.model_status.setWordWrap(True)
        self.model_status.setMaximumHeight(42)
        speech_layout.addWidget(self.model_status)

        model_actions = QHBoxLayout()
        model_actions.setSpacing(8)
        self.model_retry = QPushButton("Скачать")
        self.model_retry.setMinimumHeight(34)
        self.model_retry.setEnabled(False)
        self.model_retry.clicked.connect(self._download_selected_model)
        self.model_cancel = QPushButton("Отмена")
        self.model_cancel.setMinimumHeight(34)
        self.model_cancel.setEnabled(False)
        self.model_cancel.clicked.connect(self._cancel_model_download)
        model_actions.addWidget(self.model_retry)
        model_actions.addWidget(self.model_cancel)
        model_actions.addStretch(1)
        speech_layout.addLayout(model_actions)
        root.addWidget(speech_panel)

        # Optional visual model card.
        vision_panel, vision_layout = _panel("Анализ видео")
        self.vision_combo = QComboBox()
        self.vision_combo.setMinimumHeight(36)
        self.vision_combo.addItem("Встроенный анализ", "heuristics")
        self.vision_combo.addItem("Qwen2.5-VL 3B", "qwen2.5-vl")
        self.vision_combo.addItem("SmolVLM 256M", "smolvlm")
        vision_saved = (self.settings.get("models", "vision", "heuristics")
                        if self.settings is not None else "heuristics")
        self.vision_combo.setCurrentIndex(max(0, self.vision_combo.findData(vision_saved)))
        self.vision_combo.currentIndexChanged.connect(self._vision_selection_changed)
        vision_layout.addWidget(muted("Vision-модель (необязательно)", True))
        vision_layout.addWidget(self.vision_combo)

        self.vision_name_label = muted("Встроенный анализ", True)
        self.vision_name_label.setWordWrap(True)
        vision_layout.addWidget(self.vision_name_label)
        self.vision_progress = QProgressBar()
        self.vision_progress.setRange(0, 100)
        self.vision_progress.setValue(0)
        self.vision_progress.setTextVisible(False)
        self.vision_progress.setFixedHeight(18)
        vision_layout.addWidget(self.vision_progress)
        self.vision_status = muted("Дополнительная модель не требуется", True)
        self.vision_status.setWordWrap(True)
        self.vision_status.setMaximumHeight(42)
        vision_layout.addWidget(self.vision_status)

        vision_actions = QHBoxLayout()
        vision_actions.setSpacing(8)
        self.vision_download = QPushButton("Скачать")
        self.vision_download.setMinimumHeight(34)
        self.vision_download.clicked.connect(self._download_vision_model)
        self.vision_cancel = QPushButton("Отмена")
        self.vision_cancel.setMinimumHeight(34)
        self.vision_cancel.setEnabled(False)
        self.vision_cancel.clicked.connect(self._cancel_vision_download)
        vision_actions.addWidget(self.vision_download)
        vision_actions.addWidget(self.vision_cancel)
        vision_actions.addStretch(1)
        vision_layout.addLayout(vision_actions)
        root.addWidget(vision_panel)

        # A compact summary remains visible; detailed errors and remedies are
        # available as a tooltip instead of filling the page with diagnostics.
        status_row = QHBoxLayout()
        self.model_diagnostics_label = muted("Проверка…", True)
        self.model_diagnostics_label.setWordWrap(True)
        self.model_diagnostics_label.setMaximumHeight(42)
        status_row.addWidget(self.model_diagnostics_label, 1)
        check = QPushButton("Проверить")
        check.setMinimumHeight(34)
        check.clicked.connect(self.detect_hardware)
        status_row.addWidget(check)
        root.addLayout(status_row)
        root.addStretch(1)

        scroll.setWidget(page)
        self._model_task = None
        self._model_task_size = None
        self._models_ready = False
        self._refresh_model_choices()
        self._models_ready = True
        self._refresh_vision_selection_status()
        QTimer.singleShot(100, self.detect_hardware)
        return scroll

    def _refresh_model_choices(self, *_):
        if not hasattr(self, "asr_combo"):
            return
        choices = (
            ("tiny", "Whisper Tiny"),
            ("base", "Whisper Base"),
            ("small", "Whisper Small"),
            ("medium", "Whisper Medium"),
            ("large-v3", "Whisper Large-v3"),
        )
        current = self.asr_combo.currentData() or getattr(self, "_preferred_model_id", None)
        self.asr_combo.blockSignals(True)
        self.asr_combo.clear()
        for model_id, label in choices:
            state = " · готова" if model_files_present(model_directory(model_id)) else " · не установлена"
            self.asr_combo.addItem(label + state, model_id)
        idx = self.asr_combo.findData(current) if current is not None else -1
        self.asr_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.asr_combo.blockSignals(False)
        if getattr(self, "_models_ready", False):
            tier_for_model = {"tiny": "weak", "base": "weak", "small": "medium",
                              "medium": "medium", "large-v3": "strong"}
            tier = tier_for_model.get(self.asr_combo.currentData(), "medium")
            if self.settings is not None:
                self.settings.set("models", "pc_tier", tier)
            else:
                data = read_json(APP_SETTINGS_PATH, {}) or {}
                data.setdefault("models", {})["pc_tier"] = tier
                write_json_atomic(APP_SETTINGS_PATH, data)
        self._selected_model_changed()

    def _selected_model_changed(self, *_):
        if not hasattr(self, "asr_combo"):
            return
        if self.asr_combo.currentData() is None:
            self.model_name_label.setText("Whisper")
            self.model_progress.setValue(0)
            self.model_status.setText("Выберите модель")
            self.model_retry.setText("Скачать")
            self.model_retry.setEnabled(False)
            return
        model_id = self.asr_combo.currentData()
        self._set_selected_model(model_id)
        self.model_name_label.setText("Whisper " + model_id)
        if model_files_present(model_directory(model_id)):
            self.model_progress.setValue(100)
            self.model_status.setText("Установлена")
            self.model_retry.setText("Готово")
            self.model_retry.setEnabled(False)
            self._set_selected_model(model_id)
        else:
            self.model_progress.setValue(0)
            if getattr(self, "_models_ready", False):
                self.model_status.setText("Не установлена")
            self.model_retry.setText("Скачать")
            self.model_retry.setEnabled(self.queue is not None)
        self._refresh_model_diagnostics()

    def _set_selected_model(self, model_id):
        self.selected_asr_model = model_id
        if self.settings is not None:
            self.settings.set("models", "asr", model_id, save=False)
            tier_for_model = {"tiny": "weak", "base": "weak", "small": "medium",
                              "medium": "medium", "large-v3": "strong"}
            self.settings.set("models", "pc_tier", tier_for_model.get(model_id, "medium"), save=False)
            self.settings.save()
        else:
            data = read_json(APP_SETTINGS_PATH, {}) or {}
            if not isinstance(data, dict):
                data = {}
            models = data.setdefault("models", {})
            if isinstance(models, dict):
                models["asr"] = model_id
                tier_for_model = {"tiny": "weak", "base": "weak", "small": "medium",
                                  "medium": "medium", "large-v3": "strong"}
                models["pc_tier"] = tier_for_model.get(model_id, "medium")
            write_json_atomic(APP_SETTINGS_PATH, data)

    def _download_selected_model(self):
        from app.whisper_setup import install_whisper_model_with_progress
        model_id = self.asr_combo.currentData()
        if not model_id or self.queue is None:
            return
        if model_files_present(model_directory(model_id)):
            self._selected_model_changed(); return
        if self._model_task is not None and self._model_task.status in (PENDING, RUNNING):
            return
        self._model_task_size = model_id
        self.asr_combo.setEnabled(False)
        self.model_retry.setEnabled(False); self.model_retry.setText("Загрузка…"); self.model_cancel.setEnabled(True)
        self.model_progress.setValue(0); self.model_status.setText("Подготовка загрузки…")
        self.model_name_label.setText("Whisper " + model_id)
        def install(ctx):
            return install_whisper_model_with_progress(model_id, ctx)
        self._model_task = self.queue.enqueue(f"Загрузка Whisper {model_id}", "model", install)
        self._model_task.changed.connect(self._update_model_progress)

    def _update_model_progress(self):
        task = self._model_task
        if task is None:
            return
        self.model_progress.setValue(int(task.progress))
        message = task.message or "Скачивание…"
        if task.status == RUNNING and task.progress < 99:
            prefix = "Скачивание" if "Скачивание" in message else "Подготовка"
        elif task.progress >= 99 and task.status == RUNNING:
            prefix = "Установка"
        else:
            prefix = message.split(":", 1)[0]
        self.model_status.setText((message or prefix).splitlines()[0][:90])
        self.model_status.setToolTip(message)

    def _cancel_model_download(self):
        if self._model_task is not None:
            self.queue.cancel(self._model_task.id)
            self.model_status.setText("Отмена загрузки…")
            self.model_cancel.setEnabled(False)

    def _model_task_finished(self, task):
        if task is self._face_model_task:
            self.install_face_model_button.setEnabled(True)
            if task.status == DONE:
                self.face_model_status.setText("Нейросеть YuNet установлена")
                self.face_model_status.setToolTip("Автоматическое распознавание лиц доступно.")
                self.log.success("Нейросеть YuNet установлена и проверена.", "model")
            elif task.status == CANCELLED:
                self.face_model_status.setText("Установка отменена")
            else:
                self.face_model_status.setText("Не удалось установить YuNet")
                self.face_model_status.setToolTip(task.error or "Проверьте подключение к интернету.")
            self._face_model_task = None
            self._refresh_face_model_controls()
            return
        if self._finish_vision_download(task):
            return
        if task is not self._model_task:
            return
        self.model_cancel.setEnabled(False)
        self.asr_combo.setEnabled(True)
        self.model_retry.setEnabled(task.status != DONE and self.queue is not None)
        if task.status == DONE:
            self.model_retry.setText("Готово")
            self.model_progress.setValue(100)
            self.model_name_label.setText("Whisper " + str(self._model_task_size))
            self.model_status.setText("Установлена")
            self._set_selected_model(self._model_task_size)
        elif task.status == CANCELLED:
            self.model_name_label.setText("Whisper " + str(self._model_task_size))
            self.model_status.setText("Загрузка отменена")
            self.model_retry.setText("Повторить")
        else:
            self.model_name_label.setText("Whisper " + str(self._model_task_size))
            self.model_status.setText("Ошибка загрузки")
            self.model_status.setToolTip(task.error or "Не удалось установить модель")
            self.model_retry.setText("Повторить")
        self._model_task = None
        self._refresh_model_choices_after_install()
        current_index = self.asr_combo.currentIndex()
        if current_index >= 0:
            base_label = self.asr_combo.currentText().split(" · ", 1)[0]
            suffix = "установлена" if task.status == DONE else ("ошибка установки" if task.status == ERROR else "не установлена")
            self.asr_combo.setItemText(current_index, f"{base_label} · {suffix}")

    def _vision_selection_changed(self, *_):
        """Selecting an extra Vision model immediately starts its installation."""
        if not hasattr(self, "vision_combo"):
            return
        model_id = self.vision_combo.currentData() or "heuristics"
        if self.settings is not None:
            self.settings.set("models", "vision", model_id)
        self._refresh_vision_selection_status()
        self._refresh_model_diagnostics()
        if model_id not in (None, "heuristics") and not vision_model_installed(model_id):
            self._download_vision_model()

    def _refresh_vision_selection_status(self):
        """Refresh model state without implicitly starting/restarting a download."""
        if not hasattr(self, "vision_combo"):
            return
        model_id = self.vision_combo.currentData() or "heuristics"
        if model_id == "heuristics":
            self.vision_name_label.setText("Встроенный анализ")
            self.vision_status.setText("Дополнительная модель не нужна")
            self.vision_progress.setValue(100)
            self.vision_download.setEnabled(False)
            self.vision_cancel.setEnabled(False)
            return
        installed = vision_model_installed(model_id)
        tag = VISION_MODELS.get(model_id, {}).get("name", model_id)
        self.vision_name_label.setText(tag)
        self.vision_progress.setValue(100 if installed else 0)
        if self._vision_task is not None:
            self.vision_status.setText(self._vision_task.message or "Загрузка модели…")
            self.vision_download.setEnabled(False)
            self.vision_cancel.setEnabled(self._vision_task.status in (PENDING, RUNNING))
        elif installed:
            if vision_runtime_available():
                self.vision_status.setText("Установлена")
            else:
                self.vision_status.setText("Нужны компоненты запуска")
                self.vision_status.setToolTip("Выполните install_vision_dependencies.bat и перезапустите ClipForge.")
            self.vision_download.setEnabled(False)
            self.vision_cancel.setEnabled(False)
        else:
            self.vision_status.setText("Не установлена")
            self.vision_download.setEnabled(self.queue is not None)
            self.vision_cancel.setEnabled(False)

    def _download_vision_model(self):
        model_id = self.vision_combo.currentData()
        if model_id in (None, "heuristics") or self.queue is None or self._vision_task is not None:
            return
        self._vision_model_id = model_id
        self.vision_download.setEnabled(False); self.vision_cancel.setEnabled(True)
        self.vision_progress.setValue(0); self.vision_status.setText("Подготовка загрузки…")
        self.vision_download.setText("Загрузка…")
        self._vision_task = self.queue.enqueue(
            f"Загрузка Vision {VISION_MODELS.get(model_id, {}).get('name', model_id)}", "model",
            lambda ctx: install_vision_model(model_id, ctx),
        )
        self._vision_task.changed.connect(self._update_vision_progress)

    def _update_vision_progress(self):
        task = self._vision_task
        if task is None:
            return
        self.vision_progress.setValue(int(task.progress))
        if task.message:
            self.vision_status.setText(task.message.splitlines()[0][:90])
            self.vision_status.setToolTip(task.message)

    def _cancel_vision_download(self):
        if self._vision_task is not None:
            self.queue.cancel(self._vision_task.id)
            self.vision_cancel.setEnabled(False)
            self.vision_status.setText("Отмена загрузки Vision…")

    def _finish_vision_download(self, task):
        if task is not self._vision_task:
            return False
        self.vision_cancel.setEnabled(False)
        if task.status == DONE:
            self.vision_progress.setValue(100)
            self.vision_status.setText("Установлена")
        elif task.status == CANCELLED:
            self.vision_status.setText("Загрузка отменена")
        else:
            self.vision_status.setText("Ошибка загрузки")
            self.vision_status.setToolTip(task.error or "Проверьте подключение к интернету")
        self._vision_task = None
        self.vision_download.setText("Скачать")
        self._refresh_vision_selection_status()
        self._refresh_model_diagnostics()
        return True

    def _refresh_model_choices_after_install(self):
        if hasattr(self, "asr_combo"):
            self._refresh_model_choices()

    def _generation_tab(self):
        page = QWidget(); root = QVBoxLayout(page); root.setContentsMargins(16, 16, 16, 16); root.setSpacing(12)
        panel, layout = _panel("Параметры генерации")
        form = QFormLayout(); form.setVerticalSpacing(10)
        self.count = QSpinBox(); self.count.setRange(1, 50); self.count.setValue(10)
        self.aggression = QComboBox(); self.aggression.addItems(list(AGGRESSION_CHOICES)); self.aggression.setCurrentText("Баланс")
        self.subtitle_style = QComboBox(); self.subtitle_style.addItems(list(CAPTION_STYLES)); self.subtitle_style.setCurrentText(DEFAULT_CAPTION_STYLE)
        self.language = QComboBox(); self.language.addItems(["Автоопределение", "Русский", "Английский"])
        self.webcam_position = QComboBox()
        self.webcam_position.addItem("Веб-камеры — снизу", "bottom")
        self.webcam_position.addItem("Веб-камеры — сверху", "top")
        self.webcam_position.addItem("Несколько веб-камер", "multi")
        self.webcam_position.addItem("Камеры сверху и снизу", "top_bottom")
        self.webcam_position.addItem("Меняющиеся камеры (ИИ)", "switching")
        self.webcam_position.addItem("Две веб-камеры снизу", "two_bottom")
        saved_webcam_layout = (self.settings.get("video", "webcam_layout", None)
                               if self.settings else None)
        if not saved_webcam_layout and self.settings:
            saved_webcam_layout = self.settings.get("video", "webcam_position", "bottom")
        saved_webcam_layout = saved_webcam_layout or "bottom"
        self.webcam_position.setCurrentIndex(max(0, self.webcam_position.findData(saved_webcam_layout)))
        self.webcam_position.currentIndexChanged.connect(self._webcam_layout_changed)
        form.addRow("Количество клипов:", self.count)
        form.addRow("Профиль интересности:", self.aggression)
        form.addRow("Язык речи:", self.language)
        form.addRow("Субтитры:", self.subtitle_style)
        form.addRow("Режим веб-камер:", self.webcam_position)
        self.webcam_count_label = muted("Камеры не выбраны", True)
        self.webcam_count_label.setWordWrap(True)
        form.addRow("Выбрано камер:", self.webcam_count_label)
        self.face_model_status = muted("", True)
        self.face_model_status.setWordWrap(True)
        self.install_face_model_button = QPushButton("Установить нейросеть для смены камер")
        self.install_face_model_button.setMinimumHeight(34)
        self.install_face_model_button.clicked.connect(self._download_face_detector)
        self.install_face_model_button.setVisible(False)
        form.addRow("Автопереключение:", self.face_model_status)
        self.face_model_label = form.labelForField(self.face_model_status)
        form.addRow("", self.install_face_model_button)
        layout.addLayout(form)
        self.joint_analysis = QCheckBox("Совместный анализ аудио и видео")
        self.joint_analysis.setChecked(True)
        self.joint_analysis.setToolTip("Аудио и видеокадры анализируются вместе: сигналы речи, паузы, реакции, движение и визуальные события участвуют в оценке кандидатов.")
        layout.addWidget(self.joint_analysis)
        root.addWidget(panel)
        self.generate_btn = QPushButton("НАЙТИ И СОЗДАТЬ КЛИПЫ"); self.generate_btn.setObjectName("primary"); self.generate_btn.setMinimumHeight(46); self.generate_btn.clicked.connect(self.start_job); root.addWidget(self.generate_btn)
        self.progress = QProgressBar(); self.progress.setRange(0, 1000); self.progress.setFormat("%p%"); root.addWidget(self.progress)
        self.timing = muted(""); root.addWidget(self.timing)
        self.stage = QLabel("Готов к запуску"); self.stage.setObjectName("status"); root.addWidget(self.stage)
        actions = QHBoxLayout()
        self.cancel_generation = QPushButton("Отменить генерацию")
        self.cancel_generation.setObjectName("danger")
        self.cancel_generation.setEnabled(False)
        self.cancel_generation.clicked.connect(self.cancel_job)
        actions.addWidget(self.cancel_generation); actions.addStretch(1)
        root.addLayout(actions)
        self.log_view = QTextEdit(); self.log_view.setReadOnly(True); self.log_view.setMinimumHeight(82); self.log_view.setMaximumHeight(150); root.addWidget(self.log_view, 1)
        return page

    def _results_tab(self):
        page = QWidget(); self.results_layout = QVBoxLayout(page); self.results_layout.setContentsMargins(16, 16, 16, 16); self.results_layout.addWidget(muted("Результаты появятся после анализа.")); self.results_layout.addStretch(1); return page

    def _set_source_state(self, enabled):
        if hasattr(self, "generate_btn"):
            self.generate_btn.setEnabled(enabled)

    def _persist_webcam_enabled(self, enabled):
        source = self.video_edit.text().strip()
        if not source or not Path(source).is_file():
            return
        db = load_webcam_db(WEBCAM_DB_PATH)
        db = set_webcam_regions(db, source, self.webcam_regions, duration=(self.current_meta or {}).get("duration", 0),
                                width=(self.current_meta or {}).get("width", 0),
                                height=(self.current_meta or {}).get("height", 0), enabled=bool(enabled))
        write_json_atomic(WEBCAM_DB_PATH, db)

    def _camera_count(self):
        if not hasattr(self, "webcam_present") or not self.webcam_present.isChecked():
            return 0
        return max(1, len(self.webcam_regions))

    def _webcam_layout_changed(self, *_):
        if self.settings is not None and self.webcam_position.currentData():
            layout = str(self.webcam_position.currentData())
            self.settings.set("video", "webcam_layout", layout, save=False)
            if layout in ("top", "bottom"):
                self.settings.set("video", "webcam_position", layout, save=False)
            self.settings.save()
        self._refresh_face_model_controls()

    def _update_webcam_mode_choices(self):
        if not hasattr(self, "webcam_position"):
            return
        count = self._camera_count()
        model = self.webcam_position.model()
        for index in range(self.webcam_position.count()):
            data = self.webcam_position.itemData(index)
            enabled = webcam_layout_enabled(data, count)
            item = model.item(index) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(enabled)
        self.webcam_position.setEnabled(count > 0)
        current = self.webcam_position.currentData()
        if count > 0 and not webcam_layout_enabled(current, count):
            fallback = self.webcam_position.findData("bottom")
            self.webcam_position.blockSignals(True)
            self.webcam_position.setCurrentIndex(max(0, fallback))
            self.webcam_position.blockSignals(False)
            self._webcam_layout_changed()
        if hasattr(self, "webcam_count_label"):
            if count == 0:
                message = "Камеры отключены"
            elif count == 1:
                message = "1 камера. Режимы нескольких камер недоступны."
            else:
                message = f"{count} камеры. Доступны режимы совместной раскладки и автопереключения."
                if count != 2:
                    message += " Режим двух камер снизу доступен только при выборе ровно двух областей."
            self.webcam_count_label.setText(message)
        self._refresh_face_model_controls()

    def _refresh_face_model_controls(self):
        if not hasattr(self, "install_face_model_button"):
            return
        switching = self.webcam_position.currentData() == "switching" and self._camera_count() >= 2
        installed = yunet_model_installed()
        self.face_model_status.setVisible(switching)
        if hasattr(self, "face_model_label") and self.face_model_label is not None:
            self.face_model_label.setVisible(switching)
        self.install_face_model_button.setVisible(switching and not installed)
        if not switching:
            return
        if installed:
            self.face_model_status.setText("YuNet установлена — лица будут определять активную камеру")
        elif self._face_model_task is not None:
            self.face_model_status.setText(self._face_model_task.message or "Загрузка нейросети…")
            self.install_face_model_button.setEnabled(False)
        else:
            self.face_model_status.setText("Для этого режима требуется нейросеть YuNet (около 230 КБ).")
            self.install_face_model_button.setEnabled(self.queue is not None)
            self.install_face_model_button.setToolTip(
                "Загрузка с Hugging Face / OpenCV Zoo. Требуется подключение к интернету."
            )

    def _download_face_detector(self):
        if self.queue is None or self._face_model_task is not None or yunet_model_installed():
            self._refresh_face_model_controls()
            return
        self.install_face_model_button.setEnabled(False)
        self.face_model_status.setText("Подготовка загрузки YuNet…")
        self._face_model_task = self.queue.enqueue(
            "Установка нейросети YuNet", "model", download_yunet_model,
        )
        self._face_model_task.changed.connect(self._face_detector_download_progress)

    def _face_detector_download_progress(self):
        task = self._face_model_task
        if task is None:
            return
        self.face_model_status.setText(task.message or "Загрузка YuNet…")
        self.face_model_status.setToolTip(task.message or "")

    def _toggle_webcam_picker(self, checked):
        self.webcam_pick_button.setEnabled(bool(checked) and bool(self.video_edit.text().strip()))
        if not checked:
            self.webcam_region_label.setText("Область веб-камеры не используется")
        elif self.webcam_regions:
            self.webcam_region_label.setText(f"Сохранено областей: {len(self.webcam_regions)}")
        else:
            self.webcam_region_label.setText("Область не выбрана — будет использовано автоопределение")
        self._update_webcam_mode_choices()

    def pick_webcam_region(self):
        source = self.video_edit.text().strip()
        if not source or not Path(source).is_file():
            QMessageBox.warning(self, "Нет видео", "Сначала выберите исходное видео."); return
        try:
            duration, width, height = probe_video(source)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка видео", str(exc)); return
        db = load_webcam_db(WEBCAM_DB_PATH)
        frame_time = get_webcam_frame_time(db, source)
        dialog = WebcamRegionDialog(source, duration, width, height, self.webcam_regions, frame_time, self)
        if dialog.exec() == QDialog.Accepted:
            self.webcam_regions = dialog.regions()
            db = set_webcam_regions(db, source, self.webcam_regions, dialog.frame_time(), duration, width, height, enabled=True)
            write_json_atomic(WEBCAM_DB_PATH, db)
            self.webcam_region_label.setText(f"Сохранено областей: {len(self.webcam_regions)}" if self.webcam_regions else "Автоопределение веб-камеры")
            self._update_webcam_mode_choices()

    def set_project(self, project: Project):
        self.project = project
        project.touch_opened()
        self.project_label.setText(project.name)
        self.header_title.setText(f"Создать клипы  /  {project.name}")
        source = project.source_path
        self.video_edit.setText(str(source) if source else "")
        self._refresh_source()
        self.refresh_results()

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать исходное видео", "", "Видео (*.mp4 *.mkv *.mov *.avi *.webm);;Все файлы (*)")
        if path:
            self.video_edit.setText(path)
            self.apply_source()

    def apply_source(self):
        path = self.video_edit.text().strip()
        if not path or not Path(path).is_file():
            self._refresh_source()
            return
        try:
            meta = probe(path)
        except Exception as exc:
            QMessageBox.critical(self, "Видео не прочитано", str(exc)); return
        if self.project is None:
            self.project = self.store.create(Path(path).stem, path, meta)
            self.project_changed.emit(self.project)
        else:
            self.project.data["source"] = meta; self.project.save()
        self.video_edit.setText(path)
        self.project_label.setText(self.project.name)
        self.header_title.setText(f"Создать клипы  /  {self.project.name}")
        self._refresh_source()

    def _refresh_source(self):
        path = self.video_edit.text().strip()
        webcam_db = load_webcam_db(WEBCAM_DB_PATH)
        self.webcam_regions = get_webcam_regions(webcam_db, path) if path and Path(path).is_file() else []
        if hasattr(self, "webcam_present"):
            self.webcam_present.blockSignals(True)
            self.webcam_present.setChecked(get_webcam_enabled(webcam_db, path) if path and Path(path).is_file() else False)
            self.webcam_present.blockSignals(False)
        if hasattr(self, "webcam_region_label"):
            self.webcam_region_label.setText(f"Сохранено областей: {len(self.webcam_regions)}" if self.webcam_regions else "Область веб-камеры не выбрана")
            self.webcam_pick_button.setEnabled(self.webcam_present.isChecked() and bool(path))
        self._update_webcam_mode_choices()
        if not path or not Path(path).is_file():
            self.current_meta = None
            self.video_info.setText("Исходник не выбран. Оригинал останется неизменным.")
            if QT_MULTIMEDIA_AVAILABLE:
                self.preview_player.stop()
                self.preview_player.setSource(QUrl())
                self.preview_play.setText("Воспроизвести")
            else:
                self.video_preview.setText("Предпросмотр исходного видео")
            self._set_source_state(False); return
        try:
            meta = probe(path)
            self.current_meta = meta
            self.video_info.setText(f"{meta['name']}  ·  {meta['width']}×{meta['height']}  ·  {meta['fps']:.2f} FPS  ·  {format_duration(meta['duration'])}  ·  {_fmt_size(meta['size'])}")
            thumb = self.project.path / "source_preview.jpg" if self.project else Path(path).with_suffix(".jpg")
            if QT_MULTIMEDIA_AVAILABLE:
                self.preview_player.stop()
                self.preview_player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
                self.preview_play.setText("Воспроизвести")
            elif make_thumbnail(path, thumb, min(3.0, meta["duration"] / 2.0)):
                pix = QPixmap(str(thumb)).scaled(700, 390, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.video_preview.setPixmap(pix); self.video_preview.setText("")
        except Exception as exc:
            self.current_meta = None
            self.video_info.setText(f"Не удалось прочитать видео: {exc}")
            self._set_source_state(False)
            return
        self._set_source_state(not (self.worker and self.worker.isRunning()))

    def _toggle_preview(self):
        if not QT_MULTIMEDIA_AVAILABLE:
            return
        if self.preview_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.preview_player.pause(); self.preview_play.setText("Продолжить")
        else:
            self.preview_player.play(); self.preview_play.setText("Пауза")

    def _preview_error(self, *_):
        if QT_MULTIMEDIA_AVAILABLE and self.preview_player.error() != QMediaPlayer.Error.NoError:
            self.video_info.setText("Не удалось воспроизвести это видео. Проверьте доступность кодека и попробуйте другой формат.")

    def _gpu_preference_changed(self, checked):
        self._gpu_preference = bool(checked)
        if self.settings is not None:
            self.settings.set("performance", "use_gpu", self._gpu_preference)

    def detect_hardware(self):
        facts = detect_hardware()
        self._gpu_available = bool(facts.get("cuda"))
        self.gpu.setEnabled(self._gpu_available)
        self.gpu.blockSignals(True)
        self.gpu.setChecked(bool(self._gpu_preference) if self._gpu_available else False)
        self.gpu.blockSignals(False)
        self.gpu.setToolTip(str(facts.get("cuda_detail", "CUDA недоступна")))
        self._refresh_model_diagnostics()

    def _refresh_model_diagnostics(self):
        if not hasattr(self, "model_diagnostics_label"):
            return
        asr_id = self.asr_combo.currentData() if hasattr(self, "asr_combo") else None
        vision_id = self.vision_combo.currentData() if hasattr(self, "vision_combo") else "heuristics"
        try:
            items = model_diagnostics(asr_id, vision_id or "heuristics")
            issues = [item for item in items if item.get("status") in ("warning", "error")]
            details = []
            for item in items:
                status = {"ok": "Готово", "warning": "Внимание", "error": "Ошибка"}.get(
                    item.get("status"), "Статус")
                detail = f"{status}: {item.get('title', 'Проверка')}"
                if item.get("recommendation"):
                    detail += "\nРешение: " + item["recommendation"]
                details.append(detail)
            if not issues:
                summary = "Все компоненты готовы"
            else:
                names = [str(item.get("title", "Проверка")) for item in issues[:3]]
                extra = f" и ещё {len(issues) - 3}" if len(issues) > 3 else ""
                summary = "Нужно внимание: " + ", ".join(names) + extra
            self.model_diagnostics_label.setText(summary)
            self.model_diagnostics_label.setToolTip("\n\n".join(details))
        except Exception as exc:
            self.model_diagnostics_label.setText("Не удалось проверить модели")
            self.model_diagnostics_label.setToolTip(str(exc))

    def start_job(self):
        source = self.video_edit.text().strip()
        if not source or not Path(source).is_file():
            QMessageBox.warning(self, "Нет исходника", "Сначала выберите существующее видео во вкладке «Видео»."); return
        if self.project is None:
            self.project = self.store.create(Path(source).stem, source, self.current_meta or {})
            self.project_changed.emit(self.project)
        output = OUTPUT_ROOT / self.project.id
        options = {
            "model": self.asr_combo.currentData() or "small",
            "language": self.language.currentText(), "max_clips": self.count.value(),
            "aggressiveness": self.aggression.currentText(), "subtitle_style": self.subtitle_style.currentText(),
            "webcam": self.webcam_present.isChecked(), "webcam_regions": list(self.webcam_regions),
            "webcam_layout": self.webcam_position.currentData() or "bottom",
            "webcam_position": "top" if self.webcam_position.currentData() == "top" else "bottom",
            "manual_layout": False, "use_gpu": self.gpu.isChecked(), "analyze_audio": True,
            "analyze_video": self.joint_analysis.isChecked(),
            "vision_model": (self.vision_combo.currentData() or "heuristics") if self.joint_analysis.isChecked() else "heuristics",
            "banner_path": self._banner_path(),
        }
        # Preflight: validate tools, selected models and available disk before starting.
        try:
            from app.ffmpeg_tools import check_tools
            check_tools()
        except Exception as exc:
            QMessageBox.warning(self, "FFmpeg недоступен", "ClipForge не может найти FFmpeg/FFprobe. Установите FFmpeg и добавьте папку bin в PATH.\n\n" + str(exc)); return
        if not model_files_present(model_directory(options["model"])):
            QMessageBox.warning(self, "Whisper не установлена", f"Модель Whisper {options['model']} не найдена или повреждена. Откройте вкладку «ИИ-модели» и установите её."); return
        if options["webcam"]:
            try:
                validate_count = len(options["webcam_regions"]) or 1
                validate_webcam_layout(options["webcam_layout"], validate_count)
            except ValueError as exc:
                QMessageBox.warning(self, "Неверная раскладка веб-камер", str(exc) + " Добавьте области во вкладке «Видео»."); return
        if options["webcam"] and options["webcam_layout"] == "switching" and not yunet_model_installed():
            QMessageBox.warning(self, "Нейросеть не установлена", "Для автоматического переключения камер установите YuNet кнопкой «Установить нейросеть для смены камер»."); return
        if self.joint_analysis.isChecked() and options["vision_model"] != "heuristics":
            if not vision_model_installed(options["vision_model"]):
                QMessageBox.warning(self, "Vision-модель не установлена",
                                    "Выбранная Vision-модель не найдена или повреждена. Сначала установите её во вкладке «ИИ-модели».")
                return
            if not vision_runtime_available():
                QMessageBox.warning(
                    self, "Не установлены компоненты Vision",
                    "Для локального запуска моделей нужны PyTorch и Transformers. "
                    "Сначала выполните install_vision_dependencies.bat в папке ClipForge, затем перезапустите программу."
                )
                return
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(output.parent).free
            required_bytes = max(2 * 1024**3, int(Path(source).stat().st_size * 2.5))
            if free_bytes < required_bytes:
                QMessageBox.warning(self, "Недостаточно места", f"Свободно: {_fmt_size(free_bytes)}. Рекомендуется не менее {_fmt_size(required_bytes)} для временных файлов и готовых клипов."); return
        except OSError as exc:
            QMessageBox.warning(self, "Проверка диска не выполнена", str(exc)); return
        if not options["banner_path"] or not Path(options["banner_path"]).is_file():
            self.tabs.setCurrentIndex(1)
            QMessageBox.warning(self, "Баннер не выбран", "Откройте вкладку «Баннер», выберите ролик и нажмите «Использовать выбранный баннер».")
            return
        self.generate_btn.setEnabled(False); self.cancel_generation.setEnabled(True)
        self.progress.setValue(0); self.log_view.clear(); self.started_at = time.time()
        self.worker = Worker(source, str(output), options)
        self.worker.message.connect(lambda text: (self.log_view.append(text), self.log.info(text, "worker")))
        self.worker.stage.connect(self.stage.setText)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.clip_ready.connect(self._job_clip_ready)
        self.worker.done.connect(self._job_done)
        self.worker.failed.connect(self._job_failed)
        self.worker.stopped.connect(self._job_stopped)
        self.worker.start()
        self.log.info(f"Запущена обработка проекта: {self.project.name}", "worker")

    def cancel_job(self):
        if self.worker is not None and self.worker.isRunning():
            if QMessageBox.question(self, "Отменить генерацию?", "Текущий рендер будет безопасно остановлен. Уже готовые клипы сохранятся.") == QMessageBox.Yes:
                self.cancel_generation.setEnabled(False)
                self.stage.setText("Останавливаю генерацию…")
                self.worker.requestInterruption()

    def _job_clip_ready(self, item):
        if not self.project:
            return
        source_file = Path(item.get("path", ""))
        if not source_file.is_file():
            return
        thumb = source_file.with_suffix(".jpg")
        make_thumbnail(source_file, thumb)
        # Project library keeps its own managed copy; the original render remains in ClipForge Output.
        # A rerun of the same project replaces its previous generated entry rather than duplicating it.
        for existing in list(self.project.clips):
            if str(existing.get("output_file", "")) == str(source_file):
                self.project.remove_clip(existing.get("id"))
        self.project.add_clip(
            source_file.stem.replace("_", " ").title(), source_file,
            thumb_path=thumb if thumb.is_file() else None,
            duration=item.get("output_duration_seconds", item.get("duration_seconds", 0)),
            score=item.get("score", 0), reason=item.get("reason", ""),
            source_start=item.get("source_start", ""), source_end=item.get("source_end", ""),
            output_file=str(source_file),
        )
        self.refresh_results()
        self.log.success(f"Клип готов и добавлен в результаты: {source_file.name}", "worker")

    def _banner_path(self):
        candidate = str(self.selected_banner_path or "").strip()
        return candidate if candidate and Path(candidate).is_file() else ""

    def _job_done(self, output_path):
        self.log.success(f"Готово: {output_path}", "worker")
        report = read_json(Path(output_path) / "report.json", []) or []
        if self.project:
            self.project.data["status"] = "generated"; self.project.save()
        self.stage.setText("Готово"); self.generate_btn.setEnabled(True); self.cancel_generation.setEnabled(False)
        summary_lines = ["Генерация клипов завершена."]
        audio_file = Path(output_path) / "audio_summary.json"
        visual_file = Path(output_path) / "visual_summary.json"
        if audio_file.is_file():
            audio_data = read_json(audio_file, {}) or {}
            summary_lines.append(f"Аудио: смех — {audio_data.get('laugh_events', 0)}, аплодисменты — {audio_data.get('applause_events', 0)}.")
        if visual_file.is_file():
            visual_data = read_json(visual_file, {}) or {}
            summary_lines.append(f"Видео: обработано кадров — {visual_data.get('frames_analyzed', 0)}, визуальных событий — {len(visual_data.get('events', []))}, областей веб-камеры — {visual_data.get('webcam_regions_analyzed', 0)}.")
        summary_lines.append(f"Найдено клипов: {len(report)}.")
        self.analysis_summary.setPlainText("\n".join(summary_lines))
        cleanup_temporary_files(TEMP_ROOT, OUTPUT_ROOT)
        self.refresh_results()

    def _job_failed(self, message):
        self.log.error(message, "worker"); self.stage.setText("Ошибка"); self.log_view.append("\nОШИБКА:\n" + message)
        self.generate_btn.setEnabled(True); self.cancel_generation.setEnabled(False)
        lower = message.lower()
        if "ffmpeg" in lower or "ffprobe" in lower:
            friendly = "Не удалось запустить FFmpeg/FFprobe. Проверьте установку FFmpeg и переменную PATH."
        elif "whisper" in lower or "модель" in lower:
            friendly = "Не удалось загрузить или использовать выбранную ИИ-модель. Проверьте её установку и свободную память."
        elif "баннер" in lower:
            friendly = "Не удалось обработать видео баннера. Проверьте, что выбран существующий и поддерживаемый видеофайл."
        elif "мест" in lower or "disk" in lower:
            friendly = "Недостаточно места на диске для обработки. Освободите место и повторите попытку."
        else:
            friendly = "Генерация завершилась ошибкой. Подробности сохранены в журнале ClipForge. Проверьте исходное видео и настройки."
        cleanup_temporary_files(TEMP_ROOT, OUTPUT_ROOT)
        QMessageBox.critical(self, "Не удалось завершить генерацию", friendly)

    def _job_stopped(self):
        cleanup_temporary_files(TEMP_ROOT, OUTPUT_ROOT)
        self.stage.setText("Остановлено. Уже готовые клипы сохранены."); self.generate_btn.setEnabled(True); self.cancel_generation.setEnabled(False); self.refresh_results()

    def refresh_results(self):
        if not hasattr(self, "results_layout"):
            return
        clear_layout(self.results_layout)
        if not self.project or not self.project.clips:
            self.results_layout.addWidget(muted("Результаты появятся после генерации клипов.", True))
            self.results_layout.addStretch(1)
            return
        for clip in self.project.clips:
            row = QFrame()
            row.setObjectName("card")
            r = QHBoxLayout(row)
            r.setContentsMargins(12, 8, 12, 8)
            thumb_path = self.project.thumb_file(clip)
            if thumb_path.is_file():
                thumb = QLabel()
                thumb.setFixedSize(112, 64)
                thumb.setPixmap(QPixmap(str(thumb_path)).scaled(112, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                r.addWidget(thumb)
            details = QVBoxLayout()
            details.addWidget(QLabel(str(clip.get("name", "Клип"))))
            details.addWidget(muted(f"{format_duration(clip.get('duration', 0))}  ·  score {clip.get('score', '—')}"))
            r.addLayout(details, 1)
            favorite_btn = QPushButton("★" if clip.get("favorite") else "☆")
            favorite_btn.setObjectName("favorite")
            favorite_btn.setCheckable(True)
            favorite_btn.setChecked(bool(clip.get("favorite")))
            favorite_btn.setFixedSize(34, 32)
            favorite_btn.setToolTip("Убрать из избранного" if clip.get("favorite") else "Добавить в избранное")
            favorite_btn.clicked.connect(lambda checked=False, c=clip: self._toggle_result_favorite(c, checked))
            r.addWidget(favorite_btn)
            view_btn = QPushButton("Просмотр")
            view_btn.clicked.connect(lambda _=False, c=clip: self._preview_result(c))
            r.addWidget(view_btn)
            delete_btn = QPushButton("Удалить")
            delete_btn.setObjectName("danger")
            delete_btn.clicked.connect(lambda _=False, c=clip: self._delete_result(c))
            r.addWidget(delete_btn)
            self.results_layout.addWidget(row)
        self.results_layout.addStretch(1)

    def _preview_result(self, clip):
        output_file = Path(str(clip.get("output_file", ""))) if clip.get("output_file") else None
        target = output_file if output_file and output_file.is_file() else self.project.clip_file(clip)
        if not target.is_file():
            QMessageBox.warning(self, "Видео не найдено", "Файл готового клипа отсутствует на диске.")
            return
        if not open_file(target):
            QMessageBox.warning(self, "Не удалось открыть видео", "Проверьте приложение, назначенное для воспроизведения видео.")

    def _toggle_result_favorite(self, clip, favorite):
        try:
            self.project.set_favorite(clip.get("id"), bool(favorite))
        except ProjectError as exc:
            QMessageBox.warning(self, "Не удалось обновить избранное", str(exc))
        self.refresh_results()

    def _delete_result(self, clip):
        if not confirm(self, "Удалить клип?", f"Удалить «{clip.get('name', 'Клип')}» из результатов и папки ClipForge Output?"):
            return
        output_file = Path(str(clip.get("output_file", ""))) if clip.get("output_file") else None
        self.project.remove_clip(clip.get("id"))
        if output_file and output_file.is_file():
            try:
                output_file.unlink()
            except OSError as exc:
                QMessageBox.warning(self, "Не удалось удалить файл", str(exc))
        self.refresh_results()


class QStackedWidgetCompat(QWidget):
    """Lightweight stacked container for workspace pages."""
    def __init__(self, parent=None):
        super().__init__(parent); self._layout = QVBoxLayout(self); self._layout.setContentsMargins(0, 0, 0, 0); self.widgets = []; self.index = 0
    def addWidget(self, widget): self.widgets.append(widget); self._layout.addWidget(widget); widget.setVisible(len(self.widgets) == 1)
    def setCurrentIndex(self, index):
        self.index = index
        for i, widget in enumerate(self.widgets): widget.setVisible(i == index)


class SimpleSection(QWidget):
    def __init__(self, title, subtitle, body, parent=None):
        super().__init__(parent); root = QVBoxLayout(self); root.setContentsMargins(26, 22, 26, 26); root.setSpacing(16); root.addWidget(SectionHeader(title, subtitle)); panel, layout = _panel(); layout.addWidget(body); root.addWidget(panel, 1)


class ConsolePage(QWidget):
    def __init__(self, log: LogBus, parent=None):
        super().__init__(parent); self.log = log; root = QVBoxLayout(self); root.setContentsMargins(26, 22, 26, 26); root.setSpacing(12); header = QHBoxLayout(); header.addWidget(SectionHeader("Консоль", "События FFmpeg, анализа, моделей и задач"), 1); clear = QPushButton("Очистить"); header.addWidget(clear); root.addLayout(header); self.text = QTextEdit(); self.text.setReadOnly(True); root.addWidget(self.text, 1); clear.clicked.connect(self.text.clear); log.message.connect(self.add);
    def add(self, record): self.text.append(f"[{record['time']}]  {record['level'].upper():7}  {record['source']:10}  {record['text']}")


class TasksPage(QWidget):
    def __init__(self, queue: TaskQueue, parent=None):
        super().__init__(parent); self.queue = queue; root = QVBoxLayout(self); root.setContentsMargins(26, 22, 26, 26); root.setSpacing(12); header = QHBoxLayout(); header.addWidget(SectionHeader("Очередь задач", "Фоновые операции ClipForge"), 1); clear = QPushButton("Очистить завершённые"); clear.clicked.connect(queue.clear_finished); header.addWidget(clear); root.addLayout(header); self.list = QListWidget(); root.addWidget(self.list, 1); queue.changed.connect(self.refresh); self.refresh()
    def refresh(self):
        self.list.clear()
        for task in self.queue.tasks:
            item = QListWidgetItem(f"{task.title}  ·  {task.status}  ·  {task.progress:.0f}%\n{task.message}"); item.setData(Qt.UserRole, task.id); self.list.addItem(item)


class SettingsPage(QWidget):
    def __init__(self, settings: SettingsStore, parent=None):
        super().__init__(parent); self.settings = settings; root = QVBoxLayout(self); root.setContentsMargins(26, 22, 26, 26); root.setSpacing(14); root.addWidget(SectionHeader("Настройки", "Хранилище, производительность и поведение ClipForge")); tabs = QTabWidget(); root.addWidget(tabs, 1)
        general = QWidget(); g = QFormLayout(general); self.autosave = QCheckBox("Автоматически сохранять проекты"); self.autosave.setChecked(settings.get("general", "autosave", True)); self.notifications = QCheckBox("Уведомления о завершении задач"); self.notifications.setChecked(settings.get("general", "notifications", True)); g.addRow("Автосохранение:", self.autosave); g.addRow("Уведомления:", self.notifications); tabs.addTab(general, "Основные")
        folders = QWidget(); f = QFormLayout(folders); self.project_path = QLineEdit(settings.path_value("projects")); self.model_path = QLineEdit(settings.path_value("models")); f.addRow("Проекты:", self.project_path); f.addRow("Модели:", self.model_path); tabs.addTab(folders, "Хранилище")
        perf = QWidget(); p = QFormLayout(perf); self.gpu = QCheckBox("Использовать GPU, если доступна"); self.gpu.setChecked(settings.get("performance", "use_gpu", True)); self.parallel = QSpinBox(); self.parallel.setRange(1, 4); self.parallel.setValue(settings.get("performance", "parallel_jobs", 1)); p.addRow("GPU:", self.gpu); p.addRow("Параллельных задач:", self.parallel); tabs.addTab(perf, "Производительность")
        save = QPushButton("Сохранить настройки"); save.setObjectName("primary"); save.clicked.connect(self.save); root.addWidget(save, 0, Qt.AlignLeft)
    def save(self): self.settings.set("general", "autosave", self.autosave.isChecked(), False); self.settings.set("general", "notifications", self.notifications.isChecked(), False); self.settings.set("performance", "use_gpu", self.gpu.isChecked(), False); self.settings.set("performance", "parallel_jobs", self.parallel.value(), False); self.settings.set("folders", "projects", self.project_path.text().strip(), False); self.settings.set("folders", "models", self.model_path.text().strip(), False); self.settings.save()


class WorkspaceWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle(APP_NAME); self.resize(1480, 940); self.setMinimumSize(1040, 680)
        self.settings = SettingsStore()
        cleanup_temporary_files(TEMP_ROOT, OUTPUT_ROOT)
        self.store = ProjectStore(); self.log = LogBus(self); self.queue = TaskQueue(self.log, self); self.current_project = None; self.current_section = "home"
        root = QWidget(); root.setObjectName("root"); self.setCentralWidget(root); outer = QHBoxLayout(root); outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(0)
        outer.addWidget(self._sidebar())
        content = QWidget(); content_layout = QVBoxLayout(content); content_layout.setContentsMargins(0, 0, 0, 0); content_layout.setSpacing(0); content_layout.addWidget(self._topbar()); self.stack = QStackedWidgetCompat(); content_layout.addWidget(self.stack, 1); outer.addWidget(content, 1)
        self.pages = {}
        self._add_page("home", HomePage(self.store))
        self._add_page("video", FullVideoPage(self.store, self.log, self.queue, self.settings))
        self._add_page("clips", ClipsPage(self.store))
        self._add_page("banners", self._banners_page())
        self._add_page("console", ConsolePage(self.log))
        self._add_page("settings", SettingsPage(self.settings))
        self._wire()
        last_section = self.settings.get("last_section", default="home")
        if last_section not in self.pages:
            last_section = "home"
        self.show_section(last_section)
        add_button_animations(self)

    def _sidebar(self):
        side = QWidget(); side.setObjectName("sidebar"); side.setFixedWidth(224); layout = QVBoxLayout(side); layout.setContentsMargins(14, 22, 14, 16); layout.setSpacing(6); brand = QLabel("CLIPFORGE"); brand.setObjectName("title"); brand.setStyleSheet("font-size: 20px; letter-spacing: 2px;"); layout.addWidget(brand); tagline = muted("VIDEO WORKSPACE  /  LOCAL AI"); tagline.setStyleSheet("font-size: 9px; letter-spacing: 1px;"); layout.addWidget(tagline); layout.addSpacing(24); self.nav = {}; items = [("home", "Главная", "home"), ("video", "Создать клипы", "video"), ("clips", "Готовые клипы", "clips"), ("banners", "Библиотека баннеров", "banner"), ("console", "Консоль", "console"), ("settings", "Настройки", "settings")];
        for key, text, ico in items:
            button = QPushButton(text); button.setObjectName("nav"); button.setCheckable(True); button.setIcon(icon(ico, MUTED, 17)); button.setIconSize(button.iconSize()); button.clicked.connect(lambda checked=False, k=key: self.show_section(k)); layout.addWidget(button); self.nav[key] = button
        layout.addStretch(1); footer = QLabel("LOCAL PROCESSING\nFFmpeg  ·  Whisper  ·  OpenCV"); footer.setObjectName("muted"); footer.setStyleSheet("font-size: 9px; letter-spacing: .5px; line-height: 1.6; padding: 10px 8px; border-top: 1px solid #242728;"); layout.addWidget(footer); return side

    def _topbar(self):
        bar = QWidget(); bar.setObjectName("topbar"); layout = QHBoxLayout(bar); layout.setContentsMargins(28, 16, 28, 14); layout.addWidget(muted("ПРОЕКТ")); self.top_project = QLabel("Без проекта"); self.top_project.setObjectName("accent"); layout.addWidget(self.top_project); layout.addStretch(1); self.status = QLabel("●  Готово"); self.status.setObjectName("muted"); self.status.setStyleSheet("font-size: 11px;"); layout.addWidget(self.status); return bar

    def _add_page(self, key, page): self.pages[key] = page; self.stack.addWidget(page)
    def _wire(self):
        self.pages["home"].open_project.connect(self.open_project); self.pages["home"].create_project.connect(self.new_project); self.pages["clips"].create_project.connect(self.new_project); self.pages["video"].project_changed.connect(self._project_changed); self.pages["video"].show_clips.connect(lambda: self.show_section("clips"))
    def show_section(self, key):
        self.current_section = key; page = self.pages.get(key);
        if page is not None: self.stack.setCurrentIndex(self.stack.widgets.index(page))
        for name, button in self.nav.items(): button.setChecked(name == key)
        if key == "home": self.pages["home"].refresh()
        elif key == "clips": self.pages["clips"].refresh()
        elif key == "video" and self.current_project: self.pages["video"].set_project(self.current_project)
        self.settings.set_top("last_section", key, False); self.top_project.setText(self.current_project.name if self.current_project else "Без проекта")
    def new_project(self):
        name, ok = QInputDialogCompat.getText(self, "Новый проект", "Название проекта:", "Новый проект")
        if not ok: return
        project = self.store.create(name or "Новый проект"); self.open_project(project)
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать исходное видео", "", "Видео (*.mp4 *.mkv *.mov *.avi *.webm);;Все файлы (*)")
        if path: self.pages["video"].video_edit.setText(path); self.pages["video"]._refresh_source(); self.pages["video"].pick_video()
    def open_project(self, project): self.current_project = project; self._project_changed(project); self.show_section("video")
    def _project_changed(self, project): self.current_project = project; self.top_project.setText(project.name if project else "Без проекта"); self.settings.set_top("last_project", project.id if project else "", False)
    def _banners_page(self):
        body = QWidget(); root = QVBoxLayout(body); root.setSpacing(12); root.addWidget(muted("Шаблоны баннеров хранятся отдельно. Изменение баннера в одном клипе не меняет библиотечный оригинал.", True)); row = QHBoxLayout(); add = QPushButton("Импортировать видео баннера…"); add.clicked.connect(self.import_banner); row.addWidget(add); row.addStretch(1); root.addLayout(row); self.banner_list = QListWidget(); self.banner_list.setIconSize(QSize(176, 100)); self.banner_list.setSpacing(8); root.addWidget(self.banner_list, 1); self.refresh_banners = lambda: self._refresh_banners(); self._refresh_banners(); return SimpleSection("Библиотека баннеров", "Шаблоны зелёного экрана и оформления", body)
    def _refresh_banners(self):
        if not hasattr(self, "banner_list"): return
        self.banner_list.clear(); BANNER_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
        from app.media import make_thumbnail, probe
        thumb_dir = BANNER_LIBRARY_DIR / ".thumbnails"
        for path in sorted(BANNER_LIBRARY_DIR.iterdir()):
            if not path.is_file() or path.name.startswith("."): continue
            try:
                meta = probe(path)
                import hashlib
                cache_key = hashlib.sha1(
                    f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}".encode("utf-8")
                ).hexdigest()
                thumb_path = thumb_dir / (cache_key + ".jpg")
                if not thumb_path.is_file():
                    make_thumbnail(path, thumb_path, at=0.0, width=360)
                item = QListWidgetItem()
                item.setText(f"{path.name}\nДлительность: {format_duration(meta.get('duration', 0))}")
                if thumb_path.is_file(): item.setIcon(QIcon(QPixmap(str(thumb_path))))
                item.setToolTip(str(path))
                item.setSizeHint(QSize(0, 116))
                self.banner_list.addItem(item)
            except Exception as exc:
                item = QListWidgetItem(f"{path.name}\nНе удалось прочитать видео: {exc}")
                self.banner_list.addItem(item)
    def import_banner(self):
        path, _ = QFileDialog.getOpenFileName(self, "Импортировать баннер", "", "Видео (*.mp4 *.mov *.mkv *.avi *.webm);;Все файлы (*)")
        if path:
            BANNER_LIBRARY_DIR.mkdir(parents=True, exist_ok=True); shutil.copy2(path, BANNER_LIBRARY_DIR / Path(path).name); self._refresh_banners(); self.log.success(f"Баннер добавлен: {path}", "banner")
    def _models_page(self):
        body = QWidget(); root = QVBoxLayout(body); root.setSpacing(12)
        hardware = QLabel("Оборудование не проверено"); hardware.setObjectName("note"); hardware.setWordWrap(True); root.addWidget(hardware)
        catalog = QListWidget(); root.addWidget(catalog, 1)
        actions = QHBoxLayout(); check = QPushButton("Проверить оборудование"); install = QPushButton("Установить Whisper Small…"); install.setObjectName("primary"); actions.addWidget(check); actions.addWidget(install); actions.addStretch(1); root.addLayout(actions)

        def refresh():
            facts = detect_hardware()
            hardware.setText(f"CPU: {facts['cpu_threads']} потоков  ·  RAM: {facts['ram_gb'] or '—'} ГБ  ·  GPU: {facts['gpu']}  ·  свободно на диске: {facts['free_disk_gb']} ГБ  ·  CUDA: {'да' if facts['cuda'] else 'нет'}")
            catalog.clear()
            for entry in CATALOG:
                verified = "проверено" if entry.get("verified") else "требует проверки совместимости"
                catalog.addItem(f"{entry['name']}  ·  {entry['kind']}  ·  {entry['tier']}  ·  {entry['size']}  ·  {model_state(entry)}  ·  {verified}")

        status = QLabel(); status.setWordWrap(True); root.addWidget(status)
        cancel = QPushButton("Отменить установку"); cancel.setEnabled(False); actions.insertWidget(2, cancel)
        self.whisper_install = None

        def install_small():
            if self.whisper_install is not None:
                return
            install.setEnabled(False)
            cancel.setEnabled(True)
            status.setText("Whisper Small: ожидает запуска…")
            self.whisper_install = self.queue.enqueue("Установка Whisper Small", "model", run_whisper_installer)

        def cancel_install():
            if self.whisper_install is not None:
                cancel.setEnabled(False)
                status.setText("Отмена установки…")
                self.queue.cancel(self.whisper_install.id)

        def finished(task):
            if task is not self.whisper_install:
                return
            self.whisper_install = None
            install.setEnabled(True)
            cancel.setEnabled(False)
            if task.status == DONE:
                status.setText("Whisper Small установлена и прошла локальную проверку.")
                self.log.success("Whisper Small прошла локальную проверку", "models")
            elif task.status == CANCELLED:
                status.setText("Установка отменена. Её можно запустить снова.")
            else:
                status.setText("Установка не удалась: " + task.error)
            refresh()

        status.setTextFormat(Qt.PlainText)
        self.queue.task_finished.connect(finished)
        cancel.clicked.connect(cancel_install)
        check.clicked.connect(refresh); install.clicked.connect(install_small); refresh()
        return SimpleSection("ИИ-модели", "Каталог, оборудование и локальная установка", body)
    def closeEvent(self, event):
        video_page = self.pages["video"]
        active_model_tasks = [task for task in (video_page._model_task, video_page._vision_task)
                              if task is not None and task.status in (PENDING, RUNNING)]
        if active_model_tasks:
            QMessageBox.information(self, "Идёт установка модели", "Дождитесь завершения загрузки модели или отмените её во вкладке «ИИ-модели».")
            event.ignore()
            return
        if video_page.worker and video_page.worker.isRunning():
            if QMessageBox.question(self, "Выход", "Идёт генерация. Остановить её и закрыть программу? Уже готовые клипы сохранятся.") != QMessageBox.Yes:
                event.ignore()
                return
            video_page.worker.requestInterruption()
            if not video_page.worker.wait(15000):
                QMessageBox.warning(self, "Обработка ещё выполняется", "ClipForge ещё останавливает FFmpeg. Попробуйте закрыть программу через несколько секунд.")
                event.ignore()
                return
        self.settings.save(); event.accept()


class QInputDialogCompat:
    @staticmethod
    def getText(parent, title, label, value=""):
        dialog = QDialog(parent); dialog.setWindowTitle(title); layout = QVBoxLayout(dialog); layout.addWidget(QLabel(label)); field = QLineEdit(value); layout.addWidget(field); buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel); buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons); result = dialog.exec() == QDialog.Accepted; return field.text(), result