"""Independent project storage for ClipForge.

Layout on disk (one folder per project, everything relative inside it)::

    projects/<slug>-<short id>/
        project.json          project metadata, clip list, links
        source/               optional copy of the source video (opt-in)
        analysis/             transcript.json, candidates.json, audio.json, vision.json
        clips/<clip id>/      clip.mp4, base.mp4 (no burned subtitles), thumb.jpg
        exports/              user exports

Original videos are never modified: projects only store a path plus a size /
duration fingerprint that is re-checked when the project is opened.
"""
from __future__ import annotations

import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path

from clipforge_core import read_json, write_json_atomic
from app.config import PROJECTS_ROOT

PROJECT_VERSION = 1
_LOCK = threading.RLock()


class ProjectError(RuntimeError):
    """A project folder is missing, damaged or cannot be written."""


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _slug(name: str) -> str:
    text = re.sub(r"[^\w\-]+", "-", (name or "").strip(), flags=re.UNICODE).strip("-")
    text = text[:40] or "project"
    return text


def _new_id(prefix=""):
    return f"{prefix}{uuid.uuid4().hex[:8]}"


class Project:
    """One project folder with lazy analysis helpers."""

    def __init__(self, path: Path, data: dict):
        self.path = Path(path)
        self.data = data if isinstance(data, dict) else {}
        if not self.data.get("id"):
            self.data["id"] = _new_id("p")
        self.data.setdefault("version", PROJECT_VERSION)
        self.data.setdefault("clips", [])
        self.data.setdefault("status", "draft")

    # ----- properties ------------------------------------------------------
    @property
    def id(self):
        return str(self.data.get("id"))

    @property
    def name(self):
        return str(self.data.get("name") or "Проект")

    @property
    def created(self):
        return str(self.data.get("created") or "")

    @property
    def modified(self):
        return str(self.data.get("modified") or self.created)

    @property
    def status(self):
        return str(self.data.get("status") or "draft")

    @property
    def clips(self) -> list[dict]:
        clips = self.data.get("clips")
        return clips if isinstance(clips, list) else []

    @property
    def clips_dir(self):
        return self.path / "clips"

    @property
    def analysis_dir(self):
        return self.path / "analysis"

    @property
    def exports_dir(self):
        return self.path / "exports"

    @property
    def source_info(self) -> dict:
        info = self.data.get("source")
        return info if isinstance(info, dict) else {}

    @property
    def source_path(self) -> Path | None:
        raw = str(self.source_info.get("path") or "").strip()
        if not raw:
            return None
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.path / candidate
        return candidate

    def source_available(self) -> bool:
        path = self.source_path
        return bool(path and path.is_file())

    def clip_dir(self, clip: dict) -> Path:
        return self.clips_dir / str(clip.get("id"))

    def clip_file(self, clip: dict) -> Path:
        return self.clip_dir(clip) / str(clip.get("file") or "clip.mp4")

    def base_file(self, clip: dict) -> Path:
        base = str(clip.get("base") or "")
        return self.clip_dir(clip) / (base or "base.mp4")

    def thumb_file(self, clip: dict) -> Path:
        return self.clip_dir(clip) / str(clip.get("thumb") or "thumb.jpg")

    def display_thumbnail(self) -> Path | None:
        thumb = self.data.get("thumbnail")
        if thumb:
            candidate = self.path / str(thumb)
            if candidate.is_file():
                return candidate
        for clip in self.clips:
            candidate = self.thumb_file(clip)
            if candidate.is_file():
                return candidate
        return None

    # ----- persistence -----------------------------------------------------
    def save(self, touch=True):
        if touch:
            self.data["modified"] = _now()
        with _LOCK:
            write_json_atomic(self.path / "project.json", self.data)

    def touch_opened(self):
        self.data["last_opened"] = _now()
        try:
            self.save(touch=False)
        except OSError:
            pass

    # ----- clips -----------------------------------------------------------
    def find_clip(self, clip_id) -> dict | None:
        for clip in self.clips:
            if str(clip.get("id")) == str(clip_id):
                return clip
        return None

    def add_clip(self, name, file_path, base_path=None, thumb_path=None, **extra) -> dict:
        clip_id = _new_id("c_")
        folder = self.clips_dir / clip_id
        folder.mkdir(parents=True, exist_ok=True)
        suffix = Path(file_path).suffix or ".mp4"
        target = folder / f"clip{suffix}"
        shutil.copy2(str(file_path), str(target))
        base_name = ""
        if base_path and Path(base_path).is_file():
            base_target = folder / "base.mp4"
            shutil.copy2(str(base_path), str(base_target))
            base_name = base_target.name
        thumb_name = ""
        if thumb_path and Path(thumb_path).is_file():
            thumb_target = folder / "thumb.jpg"
            shutil.copy2(str(thumb_path), str(thumb_target))
            thumb_name = thumb_target.name
        entry = {
            "id": clip_id,
            "name": name or "Клип",
            "file": target.name,
            "base": base_name,
            "thumb": thumb_name,
            "duration": float(extra.pop("duration", 0.0) or 0.0),
            "width": int(extra.pop("width", 1080) or 1080),
            "height": int(extra.pop("height", 1920) or 1920),
            "created": _now(),
            "status": "ready",
            "favorite": bool(extra.pop("favorite", False)),
        }
        entry.update(extra)
        self.data["clips"].append(entry)
        self.data["status"] = "generated"
        self.save()
        return entry

    def rename_clip(self, clip_id, name):
        clip = self.find_clip(clip_id)
        if clip is None:
            raise ProjectError("Клип не найден.")
        clip["name"] = str(name).strip() or clip["name"]
        self.save()

    def update_clip(self, clip_id, **fields):
        clip = self.find_clip(clip_id)
        if clip is None:
            raise ProjectError("Клип не найден.")
        clip.update(fields)
        self.save()

    def set_favorite(self, clip_id, favorite: bool) -> bool:
        """Persist a clip's favorite state without modifying its media files."""
        clip = self.find_clip(clip_id)
        if clip is None:
            raise ProjectError("Клип не найден.")
        clip["favorite"] = bool(favorite)
        self.save()
        return clip["favorite"]

    def remove_clip(self, clip_id, delete_files=True):
        clip = self.find_clip(clip_id)
        if clip is None:
            return
        folder = self.clip_dir(clip)
        self.data["clips"] = [c for c in self.clips if str(c.get("id")) != str(clip_id)]
        if not self.clips:
            self.data["status"] = "analyzed" if self.has_analysis() else "draft"
        self.save()
        if delete_files:
            shutil.rmtree(folder, ignore_errors=True)

    def duplicate_clip(self, clip_id) -> dict | None:
        clip = self.find_clip(clip_id)
        if clip is None:
            return None
        source = self.clip_file(clip)
        if not source.is_file():
            raise ProjectError("Файл клипа не найден на диске.")
        entry = self.add_clip(
            f"{clip.get('name', 'Клип')} (копия)", source,
            base_path=self.base_file(clip) if self.base_file(clip).is_file() else None,
            thumb_path=self.thumb_file(clip) if self.thumb_file(clip).is_file() else None,
            duration=clip.get("duration", 0.0), width=clip.get("width", 1080),
            height=clip.get("height", 1920), status=clip.get("status", "ready"),
            favorite=bool(clip.get("favorite", False)),
        )
        return entry

    # ----- analysis --------------------------------------------------------
    def analysis_file(self, name):
        return self.analysis_dir / f"{name}.json"

    def has_analysis(self):
        return self.analysis_file("candidates").is_file()

    def save_analysis(self, name, payload):
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.analysis_file(name), payload)

    def load_analysis(self, name, default=None):
        return read_json(self.analysis_file(name), default)

    # ----- integrity -------------------------------------------------------
    def missing_files(self) -> list[str]:
        missing = []
        if self.source_info and not self.source_available():
            missing.append(str(self.source_path))
        for clip in self.clips:
            if not self.clip_file(clip).is_file():
                missing.append(str(self.clip_file(clip)))
        return missing


class ProjectStore:
    """Directory of projects with atomic metadata and independent folders."""

    def __init__(self, root: Path | str = PROJECTS_ROOT):
        self.root = Path(root)

    def ensure_root(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    def _load_folder(self, folder: Path) -> Project | None:
        data = read_json(folder / "project.json", None)
        if not isinstance(data, dict):
            return None
        project = Project(folder, data)
        if not data.get("id"):
            project.save(touch=False)
        return project

    def list(self) -> list[Project]:
        self.ensure_root()
        projects = []
        for folder in self.root.iterdir():
            if not folder.is_dir():
                continue
            try:
                project = self._load_folder(folder)
            except OSError:
                project = None
            if project is not None:
                projects.append(project)
        projects.sort(key=lambda p: p.modified or "", reverse=True)
        return projects

    def create(self, name="Новый проект", source_path=None, source_info=None) -> Project:
        self.ensure_root()
        project_id = _new_id("p")
        folder = self.root / f"{_slug(name)}-{project_id}"
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "clips").mkdir()
        (folder / "analysis").mkdir()
        (folder / "exports").mkdir()
        data = {
            "version": PROJECT_VERSION,
            "id": project_id,
            "name": name or "Новый проект",
            "created": _now(),
            "modified": _now(),
            "last_opened": _now(),
            "status": "draft",
            "source": None,
            "clips": [],
        }
        if source_path:
            data["source"] = dict(source_info or {}, path=str(Path(source_path)))
            data["status"] = "source"
        project = Project(folder, data)
        project.save(touch=False)
        return project

    def load(self, project_id) -> Project:
        self.ensure_root()
        for folder in self.root.iterdir():
            if not folder.is_dir():
                continue
            if folder.name.endswith(str(project_id)):
                project = self._load_folder(folder)
                if project is not None:
                    return project
        raise ProjectError(f"Проект {project_id} не найден в {self.root}.")

    def rename(self, project_id, name) -> Project:
        project = self.load(project_id)
        project.data["name"] = str(name).strip() or project.name
        project.save()
        return project

    def duplicate(self, project_id) -> Project:
        original = self.load(project_id)
        name = f"{original.name} (копия)"
        copy = self.create(name)
        # Copy clips and analysis without touching the original.
        original.save(touch=False)
        data = dict(original.data)
        data["id"] = copy.id
        data["name"] = name
        data["created"] = _now()
        data["modified"] = _now()
        data["clips"] = []
        for clip in original.clips:
            try:
                entry = copy.add_clip(
                    str(clip.get("name") or "Клип"), original.clip_file(clip),
                    base_path=original.base_file(clip) if original.base_file(clip).is_file() else None,
                    thumb_path=original.thumb_file(clip) if original.thumb_file(clip).is_file() else None,
                    duration=clip.get("duration", 0.0), width=clip.get("width", 1080),
                    height=clip.get("height", 1920), status=clip.get("status", "ready"),
                    favorite=bool(clip.get("favorite", False)),
                )
            except (OSError, ProjectError):
                continue
        for name_ in ("transcript", "candidates", "audio", "vision", "meta"):
            source = original.analysis_file(name_)
            if source.is_file():
                try:
                    shutil.copy2(source, copy.analysis_file(name_))
                except OSError:
                    pass
        data["clips"] = copy.data["clips"]
        copy.data = data
        copy.save(touch=False)
        return copy

    def delete(self, project_id):
        project = self.load(project_id)
        shutil.rmtree(project.path, ignore_errors=True)


def find_project_for_source(projects: list[Project], source_path) -> Project | None:
    target = str(Path(source_path).expanduser().resolve()).casefold()
    for project in projects:
        path = project.source_path
        if path is None:
            continue
        try:
            if str(path.resolve()).casefold() == target:
                return project
        except OSError:
            continue
    return None
