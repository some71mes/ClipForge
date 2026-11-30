"""Safe cleanup for ClipForge-owned temporary artifacts.

Only the dedicated temporary root and the hidden per-job ``.work`` folders
inside ClipForge Output are eligible for removal. Completed MP4 files, project
folders, settings, model weights, banner libraries and export folders are never
modified by this module.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from app.config import OUTPUT_ROOT, TEMP_ROOT


def cleanup_temporary_files(temp_root: Path | str = TEMP_ROOT,
                            output_root: Path | str = OUTPUT_ROOT) -> list[str]:
    """Remove stale temporary folders/files and return human-readable paths.

    ``temp_root`` is a dedicated cache/temp directory configured by ClipForge;
    it is safe to empty. In the output tree only ``.work`` folders are removed.
    """
    removed: list[str] = []
    temp = Path(temp_root).expanduser()
    if temp.exists() and temp.is_dir() and not temp.is_symlink():
        try:
            children = list(temp.iterdir())
        except OSError:
            children = []
        for child in children:
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
                removed.append(str(child))
            except OSError:
                # A locked/actively used cache entry is left intact.
                continue

    outputs = Path(output_root).expanduser()
    if outputs.exists() and outputs.is_dir() and not outputs.is_symlink():
        try:
            project_outputs = list(outputs.iterdir())
        except OSError:
            project_outputs = []
        for project_output in project_outputs:
            if not project_output.is_dir() or project_output.is_symlink():
                continue
            work = project_output / ".work"
            if work.is_dir() and not work.is_symlink():
                try:
                    shutil.rmtree(work)
                    removed.append(str(work))
                except OSError:
                    continue
    return removed
