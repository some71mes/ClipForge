"""Vector icons drawn from inline SVG path data and tinted for the theme.

No image assets are needed: each icon is rendered at runtime so it stays crisp
at any size and can be recoloured for hover / active / disabled states.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# 24×24 outline icons.  ``fill`` icons use filled paths instead of strokes.
_PATHS = {
    "home": ("M3 11.5 L12 4 L21 11.5 M5.5 10.2 V20 H18.5 V10.2", False),
    "video": ("M3.5 6.5 h17 v11 h-17 z M10.4 9.6 L15.2 12 L10.4 14.4 Z", False),
    "clips": ("M4 7.5 h11.5 v13 H4 z M8.5 3.5 H19.5 V16", False),
    "banner": ("M3.5 5.5 h17 v9.5 h-17 z M8 19.5 h8", False),
    "models": ("M7.5 7.5 h9 v9 h-9 z M10 3.5 v4 M14 3.5 v4 M10 16.5 v4 M14 16.5 v4 M3.5 10 h4 M3.5 14 h4 M16.5 10 h4 M16.5 14 h4", False),
    "console": ("M3.5 4.5 h17 v15 h-17 z M7 9 l3 3 -3 3 M12.5 15 H17", False),
    "settings": ("M12 8.6 a3.4 3.4 0 1 0 0 6.8 a3.4 3.4 0 1 0 0 -6.8 M12 2.5 v3 M12 18.5 v3 M2.5 12 h3 M18.5 12 h3 M5.3 5.3 l2.1 2.1 M16.6 16.6 l2.1 2.1 M18.7 5.3 l-2.1 2.1 M7.4 16.6 l-2.1 2.1", False),
    "plus": ("M12 5 v14 M5 12 h14", False),
    "folder": ("M3 7 h6 l2 2 h10 v10 H3 z", False),
    "search": ("M10.5 4 a6.5 6.5 0 1 0 0 13 a6.5 6.5 0 1 0 0 -13 M15.3 15.3 L21 21", False),
    "back": ("M15 5 L8 12 L15 19", False),
    "save": ("M5 4 h11 l3 3 v13 H5 z M8.5 4 v5.5 h7 V4 M8.5 13 h7 v7", False),
    "undo": ("M9 6 H4.5 v4.5 M4.8 10.4 a7.6 7.6 0 1 1 1.9 7.4", False),
    "redo": ("M15 6 H19.5 v4.5 M19.2 10.4 a7.6 7.6 0 1 0-1.9 7.4", False),
    "export": ("M12 3 v12 M7.5 10.5 L12 15 L16.5 10.5 M4 17 v3 h16 v-3", False),
    "play": ("M8 5 L19 12 L8 19 Z", True),
    "pause": ("M7 5 h3.4 v14 H7 z M13.6 5 H17 v14 h-3.4 z", True),
    "trash": ("M4.5 7 h15 M9.5 7 V4 h5 v3 M6.5 7 l1 13 h9 l1 -13", False),
    "edit": ("M4 20 h4 L20 8 l-4 -4 L4 16 Z M14.5 5.5 l4 4", False),
    "copy": ("M8.5 8.5 H20 V20 H8.5 z M15.5 8.5 V4 H4 v11.5 h4.5", False),
    "refresh": ("M20 12 a8 8 0 1 1 -2.3 -5.6 M20 4 v5 h-5", False),
    "download": ("M12 3.5 v11.5 M7.5 10.5 L12 15 L16.5 10.5 M4 20 h16", False),
    "check": ("M4.5 12.5 L9.5 17.5 L19.5 6.5", False),
    "alert": ("M12 3.5 L21.5 20.5 H2.5 Z M12 10 v4.5 M12 17.2 v.3", False),
    "cpu": ("M6.5 6.5 h11 v11 h-11 z M10 3.5 v3 M14 3.5 v3 M10 17.5 v3 M14 17.5 v3 M3.5 10 h3 M3.5 14 h3 M17.5 10 h3 M17.5 14 h3", False),
    "film": ("M3.5 5.5 h17 v13 h-17 z M7.5 5.5 v13 M16.5 5.5 v13 M3.5 9.5 h4 M3.5 14.5 h4 M16.5 9.5 h4 M16.5 14.5 h4", False),
    "scissors": ("M6 6 L18 18 M18 6 L6 18 M4.6 17.4 a2.2 2.2 0 1 0 4.4 0 a2.2 2.2 0 1 0 -4.4 0 M15 6.6 a2.2 2.2 0 1 0 4.4 0 a2.2 2.2 0 1 0 -4.4 0", False),
    "wave": ("M3 12 h2 l2 -6 l3 12 l3 -9 l2.5 6 l2 -3 h3.5", False),
    "eye": ("M2.5 12 C5.5 6.8 9 5 12 5 C15 5 18.5 6.8 21.5 12 C18.5 17.2 15 19 12 19 C9 19 5.5 17.2 2.5 12 Z M12 9.2 a2.8 2.8 0 1 0 0 5.6 a2.8 2.8 0 1 0 0 -5.6", False),
    "chevron-right": ("M9 5 L16 12 L9 19", False),
    "more": ("M5 12 h.4 M12 12 h.4 M19 12 h.4", False),
    "spark": ("M12 3 L13.8 9.2 L20 11 L13.8 12.8 L12 19 L10.2 12.8 L4 11 L10.2 9.2 Z", False),
    "layers": ("M12 3.5 L21 8 L12 12.5 L3 8 Z M3 12 L12 16.5 L21 12 M3 16 L12 20.5 L21 16", False),
}


def _svg(name: str) -> bytes:
    data = _PATHS.get(name)
    if data is None:
        data = _PATHS["chevron-right"]
    path, filled = data
    if filled:
        body = f'<path d="{path}" fill="#ffffff" stroke="none"/>'
    else:
        body = (f'<path d="{path}" fill="none" stroke="#ffffff" stroke-width="1.7" '
                'stroke-linecap="round" stroke-linejoin="round"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
            f'viewBox="0 0 24 24">{body}</svg>').encode("utf-8")


def icon(name: str, color: str = "#8b969e", size: int = 18, scale: int = 2) -> QIcon:
    """Return a tinted QIcon for ``name`` rendered at ``size`` logical px."""
    renderer = QSvgRenderer(QByteArray(_svg(name)))
    if not renderer.isValid():
        return QIcon()
    width, height = max(4, size * scale), max(4, size * scale)
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, width, height))
    painter.end()

    tinted = QPixmap(width, height)
    tinted.fill(Qt.transparent)
    painter = QPainter(tinted)
    painter.drawPixmap(0, 0, pixmap)
    painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
    painter.fillRect(tinted.rect(), QColor(color))
    painter.end()
    tinted.setDevicePixelRatio(scale)
    return QIcon(tinted)
