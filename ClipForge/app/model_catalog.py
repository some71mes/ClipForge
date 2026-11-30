"""Local model catalog and hardware capability reporting.

Catalog entries describe local ASR and Vision model choices. Vision weights are
downloaded directly from Hugging Face and loaded in-process with Transformers.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

from app.config import MODEL_ROOT
from app.whisper_setup import cuda_status, model_directory, model_files_present

ASR_CATALOG = [
    {"id": "tiny", "name": "Whisper Tiny", "kind": "ASR", "tier": "Слабые ПК", "size": "~150 МБ", "ram": "4 ГБ", "vram": "не требуется", "verified": False},
    {"id": "base", "name": "Whisper Base", "kind": "ASR", "tier": "Слабые ПК", "size": "~300 МБ", "ram": "8 ГБ", "vram": "не требуется", "verified": False},
    {"id": "small", "name": "Whisper Small", "kind": "ASR", "tier": "Средние ПК", "size": "~500 МБ", "ram": "8 ГБ", "vram": "4 ГБ", "verified": True},
    {"id": "medium", "name": "Whisper Medium", "kind": "ASR", "tier": "Средние ПК", "size": "~1.5 ГБ", "ram": "16 ГБ", "vram": "6 ГБ", "verified": False},
    {"id": "large-v3", "name": "Whisper Large-v3", "kind": "ASR", "tier": "Мощные ПК", "size": "~3 ГБ", "ram": "32 ГБ", "vram": "10 ГБ", "verified": False},
]

VISION_PROFILES = [
    {"id": "heuristics", "name": "Встроенный анализ кадров", "kind": "Vision", "tier": "Все ПК", "size": "0 МБ", "ram": "4 ГБ", "vram": "не требуется", "verified": True, "installed": True},
    {"id": "smolvlm", "name": "SmolVLM 256M", "kind": "Vision", "tier": "Средние ПК", "size": "~500 МБ", "ram": "8+ ГБ", "vram": "не требуется", "verified": True, "installed": False, "repo": "HuggingFaceTB/SmolVLM-256M-Instruct"},
    {"id": "qwen2.5-vl", "name": "Qwen2.5-VL 3B", "kind": "Vision", "tier": "Мощные ПК", "size": "~6.5 ГБ", "ram": "16+ ГБ", "vram": "8+ ГБ", "verified": True, "installed": False, "repo": "Qwen/Qwen2.5-VL-3B-Instruct"},
]

CATALOG = ASR_CATALOG + VISION_PROFILES


def _memory_gb() -> tuple[float, float]:
    """Return total and currently available physical RAM in GiB.

    Uses the Windows memory-status API on the primary target platform and
    sysconf on POSIX. psutil is an optional final fallback, not a requirement.
    """
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                scale = float(1024 ** 3)
                return (round(status.ullTotalPhys / scale, 1),
                        round(status.ullAvailPhys / scale, 1))
        else:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            total_pages = int(os.sysconf("SC_PHYS_PAGES"))
            available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            scale = float(1024 ** 3)
            return (round(page_size * total_pages / scale, 1),
                    round(page_size * available_pages / scale, 1))
    except (AttributeError, OSError, TypeError, ValueError):
        pass

    try:
        import psutil
        memory = psutil.virtual_memory()
        scale = float(1024 ** 3)
        return round(memory.total / scale, 1), round(memory.available / scale, 1)
    except Exception:
        return 0.0, 0.0


def _nvidia_smi_info() -> tuple[str | None, float]:
    """Read NVIDIA GPU name/VRAM without requiring torch or CTranslate2."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None, 0.0
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
            encoding="utf-8", errors="replace",
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None, 0.0
        first = result.stdout.strip().splitlines()[0]
        name, _, memory = first.rpartition(",")
        return name.strip() or first.strip(), round(float(memory.strip()) / 1024, 1)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, 0.0


def find_model(model_id):
    """Return one catalog entry by its stable ID."""
    return next((entry for entry in CATALOG if entry.get("id") == str(model_id)), None)


def detect_hardware():
    """Collect local hardware/runtime facts used for model compatibility hints."""
    cpu = os.cpu_count() or 1
    ram_gb, available_ram_gb = _memory_gb()
    cuda, cuda_detail = cuda_status()
    gpu_name = "CUDA-устройство" if cuda else "Не обнаружена"
    vram_gb = 0.0
    nvidia_name, nvidia_vram = _nvidia_smi_info()
    if nvidia_name:
        gpu_name, vram_gb = nvidia_name, nvidia_vram
    cuda_runtime = "не установлен"
    try:
        import torch
        cuda_runtime = str(torch.version.cuda or "не обнаружен")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    except Exception:
        pass
    disk = shutil.disk_usage(str(MODEL_ROOT.parent if MODEL_ROOT.parent.exists() else Path.home()))
    modules = {
        name: importlib.util.find_spec(name) is not None
        for name in ("faster_whisper", "ctranslate2", "av", "cv2", "numpy", "torch", "transformers", "PIL")
    }
    ffmpeg_path, ffprobe_path = shutil.which("ffmpeg"), shutil.which("ffprobe")
    return {
        "cpu_threads": cpu, "ram_gb": ram_gb, "available_ram_gb": available_ram_gb,
        "gpu": gpu_name, "cuda": cuda, "cuda_detail": cuda_detail,
        "cuda_runtime": cuda_runtime, "vram_gb": vram_gb,
        "free_disk_gb": round(disk.free / (1024 ** 3), 1),
        "modules": modules, "ffmpeg": ffmpeg_path, "ffprobe": ffprobe_path,
    }


def model_diagnostics(asr_model_id: str | None = None, vision_model_id: str | None = "heuristics") -> list[dict]:
    """Return actionable availability/compatibility checks for selected models."""
    facts = detect_hardware()
    results: list[dict] = []
    modules = facts["modules"]

    required_common = ("faster_whisper", "ctranslate2", "av", "numpy", "cv2")
    missing = [module for module in required_common if not modules.get(module)]
    if missing:
        results.append({"status": "error", "title": "Компоненты обработки",
                        "detail": "Не найдены: " + ", ".join(missing),
                        "recommendation": "Запустите repair_dependencies.bat или install.bat и дождитесь завершения."})
    else:
        results.append({"status": "ok", "title": "Компоненты обработки",
                        "detail": "Python-модули Whisper, CTranslate2, PyAV, NumPy и OpenCV доступны.",
                        "recommendation": ""})

    if not facts["ffmpeg"] or not facts["ffprobe"]:
        results.append({"status": "error", "title": "FFmpeg / FFprobe",
                        "detail": "Одна или обе программы не найдены в PATH.",
                        "recommendation": "Установите FFmpeg и добавьте папку bin в PATH, затем перезапустите ClipForge."})
    else:
        results.append({"status": "ok", "title": "FFmpeg / FFprobe",
                        "detail": "Обе утилиты найдены.", "recommendation": ""})

    if asr_model_id:
        entry = find_model(asr_model_id)
        folder = model_directory(asr_model_id)
        installed = bool(entry and model_files_present(folder))
        if installed:
            results.append({"status": "ok", "title": f"Whisper {asr_model_id}",
                            "detail": "Обязательные файлы присутствуют, JSON-конфигурация читается, размер весов не похож на незавершённую загрузку.",
                            "recommendation": ""})
        else:
            results.append({"status": "warning", "title": f"Whisper {asr_model_id}",
                            "detail": f"Модель не установлена или файлы неполные: {folder}",
                            "recommendation": "Загрузите выбранную модель во вкладке «ИИ-модели»."})
        min_ram = {"tiny": 4, "base": 8, "small": 8, "medium": 16, "large-v3": 32}.get(asr_model_id, 8)
        if facts["ram_gb"] and facts["ram_gb"] < min_ram:
            results.append({"status": "warning", "title": "Оперативная память",
                            "detail": f"Для Whisper {asr_model_id} рекомендуется около {min_ram} ГБ RAM; обнаружено {facts['ram_gb']} ГБ.",
                            "recommendation": "Выберите более лёгкую Whisper Tiny/Base или закройте другие программы. Запуск на слабой системе может быть медленным."})

    if vision_model_id and vision_model_id != "heuristics":
        from app.vision_models import vision_model_installed, VISION_MODELS
        installed = vision_model_installed(vision_model_id)
        runtime_ok = False
        if installed and all(modules.get(name) for name in ("torch", "transformers", "PIL")):
            try:
                from app.vision_models import vision_runtime_available
                runtime_ok = bool(vision_runtime_available())
            except Exception:
                runtime_ok = False
        title = VISION_MODELS.get(vision_model_id, {}).get("name", str(vision_model_id))
        if not installed:
            results.append({"status": "warning", "title": title,
                            "detail": "Модель не найдена или локальная папка не прошла проверку конфигурации/весов.",
                            "recommendation": "Загрузите Vision-модель из вкладки «ИИ-модели»."})
        elif not runtime_ok:
            results.append({"status": "error", "title": f"Зависимости {title}",
                            "detail": "Файлы модели найдены, но для запуска отсутствуют PyTorch, Transformers или Pillow.",
                            "recommendation": "Выполните install_vision_dependencies.bat и перезапустите ClipForge."})
        else:
            results.append({"status": "ok", "title": title,
                            "detail": "Файлы модели и базовые runtime-зависимости обнаружены.",
                            "recommendation": "Фактическую загрузку весов проверьте коротким тестовым видео перед большим заданием."})
        if vision_model_id == "smolvlm" and facts["ram_gb"] and facts["ram_gb"] < 8:
            results.append({"status": "warning", "title": "Совместимость SmolVLM",
                            "detail": f"Рекомендуется от 8 ГБ RAM; обнаружено {facts['ram_gb']} ГБ.",
                            "recommendation": "Закройте ресурсоёмкие приложения или используйте встроенный анализ кадров."})
        if vision_model_id == "qwen2.5-vl" and facts["ram_gb"] and facts["ram_gb"] < 16:
            results.append({"status": "warning", "title": "Совместимость Qwen2.5-VL",
                            "detail": f"Рекомендуется от 16 ГБ RAM; обнаружено {facts['ram_gb']} ГБ.",
                            "recommendation": "Для этого компьютера лучше выбрать SmolVLM или встроенный анализ кадров."})
        if vision_model_id == "qwen2.5-vl" and (not facts["cuda"] or facts["vram_gb"] < 8):
            vram_text = f"обнаружено {facts['vram_gb']} ГБ" if facts["vram_gb"] else "совместимая CUDA-видеопамять не обнаружена"
            results.append({"status": "warning", "title": "Видеопамять Qwen2.5-VL",
                            "detail": f"Для комфортного запуска рекомендуется CUDA GPU с 8+ ГБ VRAM; {vram_text}. Модель может запуститься на CPU, но будет значительно медленнее и потребует больше RAM.",
                            "recommendation": "Выберите SmolVLM или встроенный анализ кадров, либо проверьте доступную VRAM и CUDA-драйвер."})
        minimum_free_ram = 6.0 if vision_model_id == "qwen2.5-vl" else 3.0
        if facts["available_ram_gb"] and facts["available_ram_gb"] < minimum_free_ram:
            results.append({"status": "warning", "title": "Свободная оперативная память",
                            "detail": f"Сейчас доступно {facts['available_ram_gb']} ГБ RAM; для запуска выбранной Vision-модели желательно не менее {minimum_free_ram:.0f} ГБ свободной памяти.",
                            "recommendation": "Закройте другие приложения или временно переключитесь на встроенный анализ кадров."})
    else:
        results.append({"status": "ok", "title": "Встроенный анализ кадров",
                        "detail": "Работает без отдельной Vision-модели и может использоваться локально.",
                        "recommendation": ""})
    return results


def model_state(entry):
    if entry.get("kind") == "Vision":
        if entry.get("id") == "heuristics":
            return "встроен"
        from app.vision_models import vision_model_installed
        return "файлы найдены" if vision_model_installed(entry["id"]) else "готова к установке"
    installed = model_files_present(model_directory(entry["id"]))
    return "файлы найдены" if installed else ("готова к установке" if entry.get("verified") else "не проверена")
