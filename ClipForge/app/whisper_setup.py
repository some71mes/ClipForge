"""Local Whisper model discovery, installation, PyAV check and CUDA status."""
from __future__ import annotations

import os, json, shutil, threading, time
from contextlib import contextmanager
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from app.config import APP_DIR, MODEL_ROOT, NO_WINDOW, WHISPER_REPOSITORY



@contextmanager
def _huggingface_online_mode():
    """Temporarily enable Hub requests even if the app started in offline mode.

    huggingface_hub reads HF_HUB_OFFLINE during import and caches the result in
    ``huggingface_hub.constants``. Updating only os.environ after that import is
    not enough, so update both the environment and the cached constant.
    """
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
    previous_env = {key: os.environ.get(key) for key in keys}
    hub_constants = None
    previous_hub_offline = None
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        try:
            import huggingface_hub.constants as hub_constants
            previous_hub_offline = getattr(hub_constants, "HF_HUB_OFFLINE", None)
            if previous_hub_offline is not None:
                hub_constants.HF_HUB_OFFLINE = False
        except ImportError:
            # The caller will raise the user-friendly dependency error.
            hub_constants = None
        yield
    finally:
        if hub_constants is not None and previous_hub_offline is not None:
            hub_constants.HF_HUB_OFFLINE = previous_hub_offline
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

def model_directory(model_size):
    """Return the model folder inside the project. This function never accesses the network."""
    return MODEL_ROOT / f"whisper-{model_size}"


def model_files_present(folder):
    """Check that a downloaded faster-whisper model is complete enough to load locally."""
    folder = Path(folder)
    try:
        required = ("config.json", "model.bin", "tokenizer.json")
        if not all((folder / name).is_file() for name in required):
            return False
        vocabulary_files = list(folder.glob("vocabulary.*"))
        if not any(path.is_file() and path.stat().st_size > 1024 for path in vocabulary_files):
            return False
        # Tiny is intentionally smaller than 100 MB; reject only clearly partial files.
        if (folder / "model.bin").stat().st_size < 10 * 1024 * 1024:
            return False
        json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def migrate_legacy_whisper_model(target):
    """Reuse only a matching legacy model; never copy (for example) Small into Tiny."""
    legacy_root = Path.home() / ".clipforge" / "models"
    requested = Path(target).name.lower().replace("whisper-", "")
    if not legacy_root.is_dir():
        return False

    for model_file in legacy_root.rglob("model.bin"):
        source = model_file.parent
        source_hint = str(source).lower()
        if requested and requested not in source_hint:
            continue
        if not model_files_present(source):
            continue
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if not item.is_file():
                continue
            if item.name in {"config.json", "model.bin", "tokenizer.json", "preprocessor_config.json"} or item.name.startswith("vocabulary."):
                shutil.copy2(item, target / item.name)
        if model_files_present(target):
            print(f"Найдена прежняя локальная модель: {source}", flush=True)
            print("Переношу её в папку проекта без скачивания из интернета.", flush=True)
            return True
    return False


def check_pyav_compatibility():
    """Fail early with a clear explanation if PyAV 19+ is paired with faster-whisper 1.2.1."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "Не установлена библиотека PyAV (пакет av). "
            "Запустите repair_dependencies.bat или install.bat."
        ) from exc

    version_text = getattr(av, "__version__", "0")
    try:
        major_version = int(version_text.split(".", 1)[0])
    except (TypeError, ValueError):
        raise RuntimeError(
            f"Не удалось определить версию PyAV: {version_text!r}. "
            "Запустите repair_dependencies.bat."
        )

    if major_version >= 19:
        raise RuntimeError(
            f"Обнаружена несовместимая версия PyAV {version_text}.\n\n"
            "faster-whisper 1.2.1 использует параметр metadata_errors, "
            "который удалён в PyAV 19.\n"
            "Исправление: закройте ClipForge и запустите repair_dependencies.bat "
            "при подключённом интернете. Локальная модель Whisper не будет удалена "
            "или скачана повторно."
        )
    return version_text


def run_whisper_installer(ctx):
    """Run the existing installer without changing the workspace's offline mode."""
    ctx.check()
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0",
               HF_HUB_DISABLE_TELEMETRY="1", PYTHONIOENCODING="utf-8")
    ctx.message("Подготовка, загрузка и локальная проверка Whisper Small…")
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe" and executable.with_name("python.exe").is_file():
        executable = executable.with_name("python.exe")
    with subprocess.Popen(
        [str(executable), "-u", str(APP_DIR / "main.py"), "--install-whisper"],
        cwd=APP_DIR, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
        encoding="utf-8", errors="replace",
    ) as process:
        try:
            while True:
                ctx.check()
                try:
                    output, _ = process.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
    if process.returncode:
        details = (output or "").strip()
        raise RuntimeError(details[-1600:] or f"Код завершения установщика: {process.returncode}")
    ctx.progress(100, "Модель установлена и проверена")



WHISPER_REPOSITORIES = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
}

def install_whisper_model_with_progress(model_size, ctx):
    """Install one selected CTranslate2 model and report real Hub byte progress."""
    model_size = str(model_size or "small").lower()
    if model_size not in WHISPER_REPOSITORIES:
        raise ValueError(f"Неизвестная модель Whisper: {model_size}")
    ctx.check()
    target = model_directory(model_size)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    if model_files_present(target):
        ctx.progress(100, f"Готово: Whisper {model_size} уже установлена")
        return str(target)
    if migrate_legacy_whisper_model(target) and model_files_present(target):
        ctx.progress(100, f"Готово: Whisper {model_size} перенесена из прежнего хранилища")
        return str(target)

    ctx.message(f"Подготовка загрузки Whisper {model_size}…")
    try:
        # Set the environment BEFORE importing huggingface_hub. The helper also
        # updates its cached offline flag in case another module imported it
        # earlier while ClipForge was running in offline mode.
        with _huggingface_online_mode():
            from huggingface_hub import snapshot_download
            from tqdm.auto import tqdm as TqdmBase

            lock = threading.Lock()
            bars = {}
            started = time.monotonic()
            last = {"time": started, "bytes": 0}

            class ProgressTqdm(TqdmBase):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    with lock:
                        bars[id(self)] = {"n": 0, "total": int(self.total or 0)}

                def update(self, n=1):
                    result = super().update(n)
                    with lock:
                        bars[id(self)] = {"n": int(self.n), "total": int(self.total or 0)}
                        total = sum(v["total"] for v in bars.values())
                        done = sum(min(v["n"], v["total"] or v["n"]) for v in bars.values())
                    now = time.monotonic()
                    elapsed = max(0.001, now - last["time"])
                    speed = max(0.0, (done - last["bytes"]) / elapsed)
                    last["time"], last["bytes"] = now, done
                    ctx.check()
                    if total > 0:
                        percent = min(99.0, done * 100.0 / total)
                        remaining = max(0, total - done)
                        eta = remaining / speed if speed > 1 else None

                        def size(n):
                            units = ("Б", "КБ", "МБ", "ГБ", "ТБ")
                            value = float(n)
                            for unit in units:
                                if value < 1024 or unit == units[-1]:
                                    return f"{value:.1f} {unit}"
                                value /= 1024

                        eta_text = f" · осталось ~{int(eta // 60)} мин {int(eta % 60)} с" if eta is not None else ""
                        speed_text = f" · {size(speed)}/с" if speed > 0 else ""
                        ctx.progress(
                            percent,
                            f"Скачивание: {size(done)} из {size(total)} · осталось {size(remaining)}{speed_text}{eta_text}",
                        )
                    return result

            snapshot_download(
                repo_id=WHISPER_REPOSITORIES[model_size],
                repo_type="model",
                local_dir=str(target),
                allow_patterns=["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
                tqdm_class=ProgressTqdm,
                local_files_only=False,
            )

        ctx.check()
        ctx.progress(99, "Установка: проверка целостности файлов модели…")
        if not model_files_present(target):
            raise RuntimeError(
                f"Загрузка Whisper {model_size} завершилась, но модель неполная. "
                "Проверьте свободное место и повторите попытку."
            )
        ctx.progress(100, f"Готово: Whisper {model_size} установлена")
        return str(target)
    except ImportError as exc:
        raise RuntimeError(
            "Для загрузки моделей установите huggingface-hub и tqdm (запустите install.bat)."
        ) from exc


def install_whisper_model():
    """Download the small model once during setup and verify it using its local path."""
    print("=== ClipForge: установка локальной модели Whisper small ===", flush=True)
    check_pyav_compatibility()
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    target = model_directory("small")

    if model_files_present(target):
        print(f"Модель уже установлена: {target}", flush=True)
        print("Повторная загрузка не требуется.", flush=True)
    elif migrate_legacy_whisper_model(target):
        print("Старая модель успешно перенесена в папку проекта.", flush=True)
    else:
        # Enable network access before importing the Hub SDK. The helper also
        # clears the SDK's cached offline flag if it was imported earlier.
        try:
            with _huggingface_online_mode():
                from huggingface_hub import snapshot_download
                print("Загружаю Systran/faster-whisper-small в папку aifortt...", flush=True)
                snapshot_download(
                    repo_id=WHISPER_REPOSITORY,
                    repo_type="model",
                    local_dir=str(target),
                    allow_patterns=["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
                    local_files_only=False,
                )
        except ImportError as exc:
            raise RuntimeError(
                "Не установлен huggingface-hub. Повторно запустите install.bat."
            ) from exc
        if not model_files_present(target):
            raise RuntimeError(
                "Загрузка Whisper завершилась, но локальная модель неполная. "
                "Проверьте свободное место на диске и повторите install.bat."
            )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        from faster_whisper import WhisperModel
        test_model = WhisperModel(str(target), device="cpu", compute_type="int8")
        del test_model
    except Exception as exc:
        raise RuntimeError(
            "Файлы Whisper сохранены, но модель не прошла локальную проверку. "
            f"Ошибка: {exc}"
        ) from exc

    print(f"Модель Whisper small успешно установлена и проверена: {target}", flush=True)
    print("Теперь ClipForge может работать без интернета.", flush=True)
    return 0


@lru_cache(maxsize=1)
def cuda_status():
    """Return (available, human-readable detail) without touching the network."""
    try:
        import ctranslate2
    except Exception as exc:
        return False, f"модуль ctranslate2 недоступен: {exc}"
    try:
        count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        return False, f"не удалось проверить CUDA: {exc}"
    if count > 0:
        try:
            return True, f"обнаружено устройств CUDA: {count}"
        except Exception:
            return True, "CUDA доступна"
    return False, "CUDA-устройства не найдены"
