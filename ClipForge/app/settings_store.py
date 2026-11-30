"""Application-wide preferences (separate from per-run pipeline profiles).

``settings.json`` keeps the original pipeline profile for the "Create Clips"
section.  This module stores everything new: folders, performance limits,
export defaults, interface preferences and the last opened project.
"""
from __future__ import annotations

import copy

from clipforge_core import read_json, write_json_atomic
from app.config import APP_SETTINGS_PATH, EXPORTS_ROOT, MODEL_ROOT, PROJECTS_ROOT, TEMP_ROOT

DEFAULTS = {
    "version": 1,
    "first_run_done": False,
    "last_project": "",
    "last_section": "home",
    "general": {
        "language": "Русский",
        "theme": "Raycast + Carmine",
        "autosave": True,
        "autosave_seconds": 20,
        "notifications": True,
        "startup": "home",            # home | last_project
        "open_last_project": True,
    },
    "performance": {
        "use_gpu": True,
        "cpu_limit": 0,               # 0 = auto (half of logical cores)
        "vram_limit_mb": 0,           # 0 = no explicit limit
        "ram_limit_mb": 0,
        "parallel_jobs": 1,           # heavy tasks at once
        "sequential_models": True,
        "preview_scale": 0.6,         # preview render scale factor
    },
    "folders": {
        "projects": str(PROJECTS_ROOT),
        "sources": "",                # empty = remember per project
        "clips": "",
        "models": str(MODEL_ROOT),
        "temp": str(TEMP_ROOT),
    },
    "export": {
        "format": "mp4",
        "resolution": "1080x1920",
        "fps": 30,
        "quality": "Высокое",
        "codec": "libx264",
        "folder": str(EXPORTS_ROOT),
    },
    "interface": {
        "scale": 100,
        "show_sidebar": True,
        "animations": True,
        "timeline_follow": True,
    },
    "video": {
        "webcam_position": "bottom",  # legacy: bottom | top
        "webcam_layout": "bottom",    # bottom | top | multi | top_bottom | switching | two_bottom
        "banner_path": "",            # explicitly selected banner for clip generation
    },
    "vision": {
        "backend": "heuristics",      # heuristics | local_server
        "endpoint": "http://127.0.0.1:1234/v1",   # LM Studio default
        "model": "",
        "interval": 2.0,
    },
    "models": {
        "asr": "small",
        "pc_tier": "medium",
        "vision": "",
        "profiles": "",
        "install_dir": str(MODEL_ROOT),
    },
}


def _merge(base, overrides):
    result = copy.deepcopy(base)
    if not isinstance(overrides, dict):
        return result
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


class SettingsStore:
    def __init__(self, path=APP_SETTINGS_PATH):
        self.path = path
        raw = read_json(path, {})
        self.data = _merge(DEFAULTS, raw if isinstance(raw, dict) else {})

    def get(self, section, key=None, default=None):
        node = self.data.get(section, {})
        if key is None:
            return node
        if isinstance(node, dict):
            return node.get(key, default)
        return default

    def set(self, section, key, value, save=True):
        node = self.data.setdefault(section, {})
        if isinstance(node, dict):
            node[key] = value
        if save:
            self.save()

    def set_top(self, key, value, save=True):
        self.data[key] = value
        if save:
            self.save()

    def path_value(self, name):
        raw = str(self.data.get("folders", {}).get(name, "") or "").strip()
        return raw

    def save(self):
        write_json_atomic(self.path, self.data)


def load_settings() -> SettingsStore:
    return SettingsStore()
