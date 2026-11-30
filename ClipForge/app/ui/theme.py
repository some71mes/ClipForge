"""Application theme and button hover animation."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPropertyAnimation, Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QGraphicsOpacityEffect, QPushButton
from app.config import ACCENT, ACCENT_INK, BG, BORDER, FIELD, MUTED, STYLESHEET, SURFACE, SURFACE_2, SURFACE_3, TEXT


def configure_application_font(app):
    """Apply Inter and the Raycast OpenType shaping features where supported."""
    font = QFont("Inter")
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setKerning(True)
    # Qt 6.7+ exposes OpenType feature tags on QFont. The app requires Qt 6.7,
    # but keep this guarded so a vendor-specific Qt build still has a fallback.
    try:
        for feature in ("calt", "kern", "liga", "ss03"):
            font.setFeature(QFont.Tag.fromString(feature), 1)
    except (AttributeError, TypeError, RuntimeError):
        pass
    app.setFont(font)
    app.setProperty("clipforge_font_features", "calt,kern,liga,ss03")


def apply_theme(app):
    app.setStyle("Fusion")
    configure_application_font(app)
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.WindowText, QColor(TEXT))
    pal.setColor(QPalette.Base, QColor(FIELD))
    pal.setColor(QPalette.AlternateBase, QColor(SURFACE))
    pal.setColor(QPalette.Text, QColor(TEXT))
    pal.setColor(QPalette.Button, QColor(SURFACE))
    pal.setColor(QPalette.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipBase, QColor(SURFACE_2))
    pal.setColor(QPalette.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.PlaceholderText, QColor(MUTED))
    pal.setColor(QPalette.Link, QColor(ACCENT))
    pal.setColor(QPalette.Mid, QColor(BORDER))
    pal.setColor(QPalette.Dark, QColor(SURFACE_3))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#5d666e"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#5d666e"))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)


class ButtonAnimator(QObject):
    """Subtle opacity animation on hover/press for all push buttons."""

    def __init__(self, button):
        super().__init__(button)
        self.button = button
        self.effect = QGraphicsOpacityEffect(button)
        self.effect.setOpacity(1.0)
        button.setGraphicsEffect(self.effect)
        self.animation = QPropertyAnimation(self.effect, b"opacity", button)
        self.animation.setDuration(130)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        button.installEventFilter(self)

    def _animate(self, value):
        if not self.button.isEnabled():
            return
        self.animation.stop()
        self.animation.setStartValue(float(self.effect.opacity()))
        self.animation.setEndValue(float(value))
        self.animation.start()

    def eventFilter(self, obj, event):
        if obj is self.button:
            if event.type() == QEvent.Enter:
                self._animate(0.84)
            elif event.type() == QEvent.Leave:
                self._animate(1.0)
            elif event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                self._animate(0.66)
            elif event.type() == QEvent.MouseButtonRelease:
                self._animate(0.84 if self.button.underMouse() else 1.0)
            elif event.type() == QEvent.EnabledChange:
                self.effect.setOpacity(1.0)
        return False


def add_button_animations(widget):
    for button in widget.findChildren(QPushButton):
        ButtonAnimator(button)
