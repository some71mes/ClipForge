"""Real, resumable downloader for the local faster-whisper models.

The rest of the application runs with ``HF_HUB_OFFLINE=1``.  Only a model
installation task switches the downloader on, and it reports actual bytes and
speed through the normal :class:`app.tasks.TaskContext`.  Already installed
files are detected and never downloaded again; interrupted files resume from
``*.part`` when the server supports HTTP ranges.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

from app.model_catalog import find_model
from app.whisper_setup import model_directory, model_files_present

CHUNK_SIZE = 1024 * 1024
USER_AGENT = "ClipForge/1.0 (+local model installer)"

_REQUIRED_NAMES = {
    "config.json",
    "model.bin",
    "tokenizer.json",
    "preprocessor_config.json",
}


class ModelDownloadError(RuntimeError):
    """A model could not be downloaded or verified."""


def _human_bytes(value):
    value = float(max(0, value))
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if value < 1024.0 or unit == "ТБ":
            return f"{value:.1f} {unit}" if unit != "Б" else f"{int(value)} {unit}"
        value /= 1024.0
    return f"{value:.1f} ТБ"


def _human_time(seconds):
    if seconds is None or seconds < 0 or seconds == float("inf"):
        return "—"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} с"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} мин {seconds:02d} с"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} ч {minutes:02d} мин"


def _wanted(filename):
    name = str(filename).rsplit("/", 1)[-1].lower()
    return name in _REQUIRED_NAMES or name.startswith("vocabulary.")


def _open(url, headers=None, timeout=60):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(request, timeout=timeout)


def _repo_files(repo, require_whisper=True):
    """Return [{'name': ..., 'size': ...}] from the public HF API."""
    url = "https://huggingface.co/api/models/" + urllib.parse.quote(repo, safe="/") + "?blobs=true"
    try:
        with _open(url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except Exception as exc:
        raise ModelDownloadError(
            "Не удалось получить список файлов модели с Hugging Face. "
            "Проверьте подключение к интернету и повторите попытку.\n" + str(exc)
        ) from exc
    files = []
    for sibling in payload.get("siblings") or []:
        name = str(sibling.get("rfilename") or "")
        if not name or (require_whisper and not _wanted(name)):
            continue
        lfs = sibling.get("lfs") or {}
        blob = sibling.get("blob") or {}
        try:
            size = int(sibling.get("size") or lfs.get("size") or blob.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        oid = str(lfs.get("oid") or "")
        sha256 = oid.split(":", 1)[-1] if oid.startswith("sha256:") else ""
        files.append({"name": name, "size": size, "sha256": sha256})
    if not files or (require_whisper and not any(item["name"] == "model.bin" for item in files)):
        raise ModelDownloadError("Hugging Face не сообщил необходимые файлы модели. Повторите установку позже.")
    return files


def _resolve_url(repo, name):
    return ("https://huggingface.co/" + urllib.parse.quote(repo, safe="/")
            + "/resolve/main/" + urllib.parse.quote(name, safe="/") + "?download=true")


class _SpeedMeter:
    """Small sliding window so the displayed speed reflects current download."""

    def __init__(self):
        self.samples = deque(maxlen=12)
        self.last_time = None
        self.last_bytes = 0

    def update(self, total_bytes):
        now = time.monotonic()
        if self.last_time is None:
            self.last_time, self.last_bytes = now, total_bytes
            self.samples.append((now, total_bytes))
            return 0.0
        if now - self.last_time < 0.35:
            return self.speed()
        self.samples.append((now, total_bytes))
        self.last_time, self.last_bytes = now, total_bytes
        return self.speed()

    def speed(self):
        if len(self.samples) < 2:
            return 0.0
        first_time, first_bytes = self.samples[0]
        last_time, last_bytes = self.samples[-1]
        elapsed = max(0.001, last_time - first_time)
        return max(0.0, (last_bytes - first_bytes) / elapsed)


def _download_file(url, destination, expected_size, on_progress, ctx):
    """Download one file with range resume.

    ``on_progress(file_bytes)`` reports the number of bytes currently present in
    the file, including a resumed prefix.  Returns the final file size.
    """
    part = Path(str(destination) + ".part")
    local_size = part.stat().st_size if part.is_file() else 0
    if expected_size and local_size > expected_size:
        part.unlink(missing_ok=True)
        local_size = 0
    if expected_size and local_size == expected_size:
        on_progress(local_size)
        os.replace(part, destination)
        return local_size

    headers = {"Accept": "application/octet-stream"}
    if local_size:
        headers["Range"] = f"bytes={local_size}-"
    try:
        response = _open(url, headers=headers)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected_size and local_size == expected_size:
            on_progress(local_size)
            os.replace(part, destination)
            return local_size
        raise ModelDownloadError(f"Сервер отклонил загрузку файла {Path(destination).name}: {exc}") from exc
    except Exception as exc:
        raise ModelDownloadError(
            f"Не удалось начать загрузку файла {Path(destination).name}: {exc}"
        ) from exc

    with response:
        status = getattr(response, "status", 200)
        if local_size and status != 206:
            # The server ignored Range and sent the whole file.
            local_size = 0
        on_progress(local_size)
        mode = "ab" if local_size else "wb"
        written = local_size
        with part.open(mode) as handle:
            while True:
                ctx.check()
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                on_progress(written)
            handle.flush()
            os.fsync(handle.fileno())

    actual = part.stat().st_size if part.is_file() else 0
    if expected_size and actual != expected_size:
        raise ModelDownloadError(
            f"Файл {Path(destination).name} загружен не полностью "
            f"({_human_bytes(actual)} из {_human_bytes(expected_size)})."
        )
    os.replace(part, destination)
    return actual


def download_model(model_id, ctx):
    """Download and verify one ASR model, reporting real progress through ctx."""
    entry = find_model(model_id)
    if not entry or entry.get("kind") != "ASR":
        raise ModelDownloadError(f"Модель «{model_id}» отсутствует в локальном каталоге.")
    repo = str(entry.get("repo") or "").strip()
    if not repo:
        raise ModelDownloadError(f"Для модели «{entry.get('name', model_id)}» не указан репозиторий.")

    target = model_directory(model_id)
    if model_files_present(target):
        ctx.stage("Готово")
        ctx.progress(100, "Модель уже установлена — повторная загрузка не требуется.")
        return str(target)

    ctx.stage("Подготовка")
    ctx.progress(0, f"Подготовка {entry.get('name', model_id)}…")
    files = _repo_files(repo)
    target.mkdir(parents=True, exist_ok=True)

    total = sum(max(0, item["size"]) for item in files)
    if total <= 0:
        total = sum(1 for _ in files)
    completed = 0
    # Count files that are already present and complete.
    pending = []
    for item in files:
        final = target / item["name"]
        if final.is_file() and (not item["size"] or final.stat().st_size == item["size"]):
            completed += item["size"] if item["size"] else 1
        else:
            pending.append(item)

    if not pending and model_files_present(target):
        ctx.stage("Готово")
        ctx.progress(100, "Все файлы модели уже установлены.")
        return str(target)

    ctx.stage("Скачивание")
    meter = _SpeedMeter()
    current_bytes = completed
    last_report = 0.0

    def report(force=False):
        nonlocal last_report
        now = time.monotonic()
        if not force and now - last_report < 0.12:
            return
        last_report = now
        speed = meter.update(current_bytes)
        percent = 100.0 * current_bytes / max(1.0, total)
        remaining = max(0.0, total - current_bytes)
        eta = remaining / speed if speed > 0.5 else None
        detail = (f"{_human_bytes(current_bytes)} / {_human_bytes(total)}"
                  f"  ·  {_human_bytes(speed)}/с"
                  f"  ·  осталось {_human_time(eta)}")
        ctx.progress(min(99.0, percent), detail)

    for index, item in enumerate(pending, 1):
        ctx.check()
        name = item["name"]
        size = int(item["size"] or 0)
        ctx.message(f"Скачивание {index} из {len(pending)}: {name}")
        file_start = current_bytes

        def on_progress(file_bytes, start=file_start):
            nonlocal current_bytes
            current_bytes = start + max(0, file_bytes)
            if current_bytes > total:
                # Unknown sizes are handled by the final verification.
                current_bytes = total
            report()

        actual = _download_file(_resolve_url(repo, name), target / name, size, on_progress, ctx)
        current_bytes = file_start + actual
        completed = current_bytes
        report(force=True)

    ctx.stage("Установка")
    ctx.progress(99, "Проверка целостности и локальная установка…")
    if not model_files_present(target):
        raise ModelDownloadError(
            "Файлы скачаны, но модель не прошла проверку целостности. "
            "Повторите загрузку: она продолжится с сохранённых фрагментов."
        )
    ctx.stage("Готово")
    ctx.progress(100, f"{entry.get('name', model_id)} установлена и готова к использованию.")
    return str(target)


def download_hf_snapshot(repo, target, ctx, display_name="Vision-модель"):
    """Download a complete public Hugging Face repository with byte progress and resume."""
    target = Path(target)
    ctx.stage("Подготовка")
    ctx.progress(0, f"Получение списка файлов {display_name}…")
    files = _repo_files(repo, require_whisper=False)
    total = sum(max(0, int(item["size"] or 0)) for item in files)
    target.mkdir(parents=True, exist_ok=True)
    completed = 0
    pending = []
    for item in files:
        dest = target / item["name"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = int(item["size"] or 0)
        if dest.is_file() and (not size or dest.stat().st_size == size):
            completed += size or dest.stat().st_size
        else:
            pending.append(item)
    if not pending and _vision_snapshot_valid(target):
        ctx.stage("Готово")
        ctx.progress(100, f"{display_name} уже установлена.")
        return str(target)
    if total <= 0:
        total = max(1, len(files))
    current = completed
    meter = _SpeedMeter()
    last_report = 0.0

    def report(force=False):
        nonlocal last_report
        now = time.monotonic()
        if not force and now - last_report < 0.12:
            return
        last_report = now
        speed = meter.update(current)
        remaining = max(0, total - current)
        eta = remaining / speed if speed > 0.5 else None
        ctx.progress(min(99, 100 * current / max(1, total)),
                     f"{_human_bytes(current)} / {_human_bytes(total)} · "
                     f"{_human_bytes(speed)}/с · осталось {_human_time(eta)}")
    ctx.stage("Скачивание")
    for number, item in enumerate(pending, 1):
        ctx.check()
        name, size = item["name"], int(item["size"] or 0)
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        start = current
        ctx.message(f"{display_name}: файл {number}/{len(pending)} — {name}")
        def progress(file_bytes, base=start):
            nonlocal current
            current = min(total, base + max(0, file_bytes))
            report()
        actual = _download_file(_resolve_url(repo, name), dest, size, progress, ctx)
        current = start + actual
        report(True)
    ctx.stage("Проверка")
    # Verify Hugging Face LFS SHA-256 digests when the API provides them.
    import hashlib
    for item in files:
        expected = item.get("sha256")
        if not expected:
            continue
        ctx.check()
        file_path = target / item["name"]
        digest = hashlib.sha256()
        try:
            with file_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
                    ctx.check()
                    digest.update(chunk)
        except OSError as exc:
            raise ModelDownloadError(f"Не удалось проверить файл {item['name']}: {exc}") from exc
        if digest.hexdigest().lower() != expected.lower():
            file_path.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"Файл {item['name']} не прошёл SHA-256 проверку. "
                "Повторите загрузку — повреждённый файл будет загружен заново."
            )
    if not _vision_snapshot_valid(target):
        raise ModelDownloadError(
            f"{display_name}: скачивание завершилось, но набор файлов не прошёл проверку. "
            "Повторите загрузку — сохранённые фрагменты будут использованы."
        )
    ctx.stage("Готово")
    ctx.progress(100, f"{display_name}: файлы проверены и готовы к локальному запуску.")
    return str(target)


def _vision_snapshot_valid(folder):
    folder = Path(folder)
    try:
        if not (folder / "config.json").is_file():
            return False
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        weights = list(folder.glob("*.safetensors")) + list(folder.glob("pytorch_model*.bin"))
        weights += list(folder.glob("*.safetensors.index.json"))
        if not weights:
            return False
        if not any(p.suffix in (".safetensors", ".bin") and p.stat().st_size > 1024 * 1024 for p in weights):
            return False
        return bool(config.get("model_type") or config.get("architectures"))
    except (OSError, ValueError):
        return False
