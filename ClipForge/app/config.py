"""Constants, paths and process-wide environment setup (imported first)."""
import os, sys
from pathlib import Path

# ---------------------------------------------------------------------------
# The app is started with pythonw.exe (no console window). In that mode
# sys.stdout / sys.stderr are None, which breaks libraries that print to them.
# ---------------------------------------------------------------------------
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")

if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

INSTALL_MODE = "--install-whisper" in sys.argv[1:]
HEADLESS_TEST = "--self-test" in sys.argv[1:]

# Normal launches never touch the network. Only "main.py --install-whisper"
# switches offline mode off, in a separate process started by install.bat or the UI.
if not INSTALL_MODE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# ---- CPU budget: roughly half of the logical processors ------------------
CPU_TOTAL = os.cpu_count() or 4

CPU_THREADS = max(2, CPU_TOTAL // 2)

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(CPU_THREADS)

# Hides the console window of ffmpeg/ffprobe child processes on Windows.
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

WHISPER_BEAM = 2   # 5 = most accurate but slow, 1 = fastest

APP_NAME = "ClipForge TikTok"

APP_DIR = Path(__file__).resolve().parent.parent

MODEL_ROOT = APP_DIR / "aifortt"

WHISPER_REPOSITORY = "Systran/faster-whisper-small"

MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3")

ERROR_LOG = APP_DIR / "clipforge_error.log"

SETTINGS_PATH = APP_DIR / "settings.json"

WEBCAM_DB_PATH = APP_DIR / "webcam_regions.json"

# ---- New storage locations (project-centric layout) ----------------------
PROJECTS_ROOT = APP_DIR / "projects"

APP_SETTINGS_PATH = APP_DIR / "app_settings.json"

CONSOLE_LOG_PATH = APP_DIR / "logs" / "clipforge.log"

BANNER_LIBRARY_DIR = APP_DIR / "banner_library"

TEMP_ROOT = APP_DIR / "temp"

EXPORTS_ROOT = Path.home() / "Videos" / "ClipForge_Exports"
OUTPUT_ROOT = Path.home() / "Videos" / "ClipForge Output"

# ---- ClipForge visual system: Raycast dark chrome + supplied Carmine palette ----
# The attached five-swatch palette is used for selected/active states while the
# interface surface ladder follows the supplied Raycast design specification.
BG = "#07080a"                 # canvas
SURFACE = "#0d0d0d"            # sidebar and primary panels
SURFACE_2 = "#101111"          # elevated controls / hover surfaces
SURFACE_3 = "#121212"          # cards and selected rows
FIELD = "#101111"              # input fields
BORDER = "#242728"             # universal hairline
BORDER_HOVER = "#434345"
TEXT = "#f4f4f6"
MUTED = "#9c9c9d"
# Palette swatches sampled from the provided reference image, top to bottom.
CARMINE = "#8d1f22"
ROSEWOOD = "#611114"
CHOCOLATE_COSMOS = "#4d1018"
BLACK_BEAN = "#300a17"
DARK_PURPLE = "#1b0615"
ACCENT = CARMINE
ACCENT_DIM = ROSEWOOD
ACCENT_SOFT = "#241015"
ACCENT_INK = "#ffffff"
DANGER = "#ff6161"
INFO = "#57c1ff"
SUCCESS = "#59d499"
WARNING = "#ffc533"
ASSETS_DIR = (APP_DIR / "assets").as_posix()

# ---------------------------------------------------------------------------
# Theme and small animation helper
# ---------------------------------------------------------------------------
STYLESHEET = f"""
* {{ font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 14px; outline: 0; }}
QMainWindow, QWidget#root, QDialog, QMessageBox {{ background-color: {BG}; }}
QWidget#bottom {{ background-color: {BG}; border-top: 1px solid {BORDER}; }}
QWidget#sidebar {{ background-color: {SURFACE}; border-right: 1px solid {BORDER}; }}
QWidget#topbar {{ background-color: {BG}; border-bottom: 1px solid {BORDER}; }}
QWidget#card {{ background-color: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; }}
QWidget#card:hover {{ border: 1px solid {BORDER_HOVER}; }}
QWidget#panel {{ background-color: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; }}
QWidget#previewArea {{ background-color: #07080a; border: 1px solid {BORDER}; border-radius: 10px; }}
QLabel {{ color: {TEXT}; background: transparent; }}
QLabel:disabled {{ color: #62676b; }}
QLabel#title {{ color: {TEXT}; font-size: 21px; font-weight: 650; letter-spacing: 2px; }}
QLabel#pageTitle {{ color: {TEXT}; font-size: 22px; font-weight: 600; letter-spacing: 0px; }}
QLabel#subtitle {{ color: {MUTED}; font-size: 11px; letter-spacing: 1px; }}
QLabel#section {{ color: {MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 1.8px; }}
QLabel#status {{ color: {TEXT}; font-weight: 600; }}
QLabel#timing, QLabel#muted {{ color: {MUTED}; }}
QLabel#accent {{ color: {TEXT}; font-weight: 600; }}
QLabel#note {{ color: {MUTED}; background-color: {SURFACE}; border: 1px solid {BORDER}; padding: 11px 13px; border-radius: 8px; }}
QLabel#regionNote {{ color: {MUTED}; font-size: 11px; }}
QLabel#badge {{ background-color: {SURFACE_3}; color: {MUTED}; border: 1px solid {BORDER}; border-radius: 5px; padding: 3px 8px; font-size: 10px; font-weight: 600; }}
QLabel#badgeAccent {{ background-color: {ACCENT_SOFT}; color: {TEXT}; border: 1px solid {BLACK_BEAN}; border-radius: 5px; padding: 3px 8px; font-size: 10px; font-weight: 700; }}
QLabel#badgeWarn {{ background-color: #302713; color: {WARNING}; border-radius: 5px; padding: 3px 8px; font-size: 10px; font-weight: 700; }}
QLabel#badgeError {{ background-color: #301919; color: {DANGER}; border-radius: 5px; padding: 3px 8px; font-size: 10px; font-weight: 700; }}
QFrame#divider {{ background-color: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}
QGroupBox {{ background-color: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; margin-top: 18px; padding: 20px 16px 14px 16px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 15px; padding: 0 8px; color: {TEXT}; font-size: 12px; font-weight: 600; }}
QGroupBox:disabled {{ border-color: #1c1c21; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background-color: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 7px; padding: 7px 10px; min-height: 25px; selection-background-color: {ROSEWOOD}; selection-color: #ffffff; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border: 1px solid {BORDER_HOVER}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid #55595b; background-color: {SURFACE_2}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: #62676b; background-color: #101111; border: 1px solid #1e2021; }}
QComboBox::drop-down {{ border: none; width: 25px; }}
QComboBox::down-arrow {{ image: url("{ASSETS_DIR}/chevron-down.svg"); width: 12px; height: 8px; margin-right: 8px; }}
QComboBox QAbstractItemView {{ background-color: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER_HOVER}; selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; outline: none; padding: 4px; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ background-color: #1c1e1f; border: none; width: 18px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{ASSETS_DIR}/chevron-up.svg"); width: 10px; height: 6px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{ASSETS_DIR}/chevron-down.svg"); width: 10px; height: 6px; }}
QCheckBox {{ color: {TEXT}; spacing: 10px; background: transparent; }}
QCheckBox:disabled {{ color: #62676b; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #555b5d; border-radius: 4px; background-color: {SURFACE_2}; }}
QCheckBox::indicator:hover {{ border: 1px solid {TEXT}; }}
QCheckBox::indicator:checked {{ background-color: {ROSEWOOD}; border: 1px solid {CARMINE}; image: url("{ASSETS_DIR}/check.svg"); }}
QPushButton {{ background-color: transparent; color: {TEXT}; border: 1px solid #303537; border-radius: 7px; padding: 7px 14px; font-weight: 550; min-height: 20px; }}
QPushButton:hover {{ background-color: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER_HOVER}; }}
QPushButton:pressed {{ background-color: #202324; }}
QPushButton:disabled {{ color: #62676b; border: 1px solid #202324; background-color: transparent; }}
QPushButton#primary {{ background-color: #ffffff; color: #000000; border: 1px solid #ffffff; border-radius: 8px; font-size: 14px; font-weight: 600; padding: 8px 16px; }}
QPushButton#primary:hover {{ background-color: #e8e8e8; border-color: #e8e8e8; color: #000000; }}
QPushButton#primary:pressed {{ background-color: #d7d7d7; }}
QPushButton#primary:disabled {{ background-color: {SURFACE_2}; color: #6a6b6c; border: 1px solid {BORDER}; }}
QPushButton#quiet {{ border: none; color: {MUTED}; padding: 5px 8px; font-weight: 500; background: transparent; }}
QPushButton#quiet:hover, QPushButton#quiet:checked {{ color: {TEXT}; background: transparent; }}
QPushButton#danger {{ border: 1px solid #512b2b; color: {DANGER}; }}
QPushButton#danger:hover {{ background-color: #301919; border-color: {DANGER}; color: {DANGER}; }}
QPushButton#nav {{ background: transparent; border: 1px solid transparent; border-left: 2px solid transparent; border-radius: 7px; color: {MUTED}; text-align: left; padding: 10px 12px; font-weight: 550; font-size: 13px; }}
QPushButton#nav:hover {{ color: {TEXT}; background-color: {SURFACE_2}; }}
QPushButton#nav:checked {{ color: {TEXT}; background-color: {ACCENT_SOFT}; border: 1px solid {BLACK_BEAN}; border-left: 2px solid {ACCENT}; font-weight: 650; }}
QPushButton#chip {{ border-radius: 6px; padding: 4px 11px; font-size: 11px; font-weight: 600; color: {MUTED}; border: 1px solid {BORDER}; }}
QPushButton#chip:hover {{ color: {TEXT}; border-color: {BORDER_HOVER}; }}
QPushButton#chip:checked {{ background-color: {ACCENT_SOFT}; color: {TEXT}; border-color: {BLACK_BEAN}; }}
QPushButton#cardAction {{ border: none; background: transparent; color: {MUTED}; padding: 4px 6px; font-size: 11px; font-weight: 600; }}
QPushButton#cardAction:hover {{ color: {TEXT}; }}
QPushButton#favorite {{ border: 1px solid {BORDER}; background-color: {SURFACE_2}; color: {MUTED}; padding: 1px; font-size: 17px; font-weight: 600; border-radius: 6px; }}
QPushButton#favorite:hover {{ border-color: {CARMINE}; color: #ffffff; background-color: {ACCENT_SOFT}; }}
QPushButton#favorite:checked {{ color: #ffffff; border-color: {CARMINE}; background-color: {ROSEWOOD}; }}
QProgressBar {{ background-color: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 5px; color: {TEXT}; text-align: center; min-height: 18px; font-weight: 600; font-size: 11px; }}
QProgressBar::chunk {{ background-color: {ACCENT}; border-radius: 4px; }}
QTextEdit, QPlainTextEdit {{ background-color: #090a0b; color: #cdcdcd; border: 1px solid {BORDER}; border-radius: 8px; padding: 9px; font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 13px; selection-background-color: {ROSEWOOD}; selection-color: #ffffff; }}
QListWidget, QListView {{ background-color: {FIELD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 5px; outline: none; }}
QListWidget::item {{ padding: 8px 9px; border-radius: 6px; color: {TEXT}; }}
QListWidget::item:hover {{ background-color: {SURFACE_2}; }}
QListWidget::item:selected {{ background-color: {ACCENT_SOFT}; color: {TEXT}; }}
QTableWidget, QTableView {{ background-color: {FIELD}; alternate-background-color: #101111; border: 1px solid {BORDER}; border-radius: 8px; gridline-color: #202324; selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QTableWidget::item, QTableView::item {{ padding: 7px; }}
QHeaderView::section {{ background-color: {SURFACE_2}; color: {MUTED}; border: none; border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER}; padding: 8px 9px; font-size: 11px; font-weight: 650; }}
QTableCornerButton::section {{ background-color: {SURFACE_2}; border: none; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: {BG}; width: 9px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #2b3031; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #454b4c; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QScrollBar:horizontal {{ background: {BG}; height: 9px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #2b3031; border-radius: 4px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background: #454b4c; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}
QSlider::groove:horizontal {{ height: 3px; background: #292e2f; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 13px; height: 13px; margin: -5px 0; border-radius: 6px; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT_DIM}; }}
QSlider:disabled {{ color: #3c4142; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: #3c4142; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 9px; background-color: {SURFACE}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; border: none; padding: 10px 15px; margin-right: 3px; font-weight: 550; font-size: 12px; }}
QTabBar::tab:hover {{ color: {TEXT}; background-color: {SURFACE_2}; }}
QTabBar::tab:selected {{ color: {TEXT}; background-color: {SURFACE}; border-bottom: 2px solid {ACCENT}; }}
QMenu {{ background-color: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER_HOVER}; border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 7px 22px 7px 14px; border-radius: 5px; }}
QMenu::item:selected {{ background-color: {ACCENT_SOFT}; color: {TEXT}; }}
QMenu::separator {{ height: 1px; background-color: {BORDER}; margin: 4px 8px; }}
QToolTip {{ background-color: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER_HOVER}; padding: 6px 8px; }}
QDialogButtonBox QPushButton {{ min-width: 90px; }}
QMessageBox QLabel {{ color: {TEXT}; }}
QSplitter::handle {{ background-color: {BORDER}; width: 1px; height: 1px; }}
"""
