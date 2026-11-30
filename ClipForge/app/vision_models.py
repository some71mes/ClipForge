"""Direct Hugging Face Vision model installation and local inference (no Ollama)."""
from __future__ import annotations

from pathlib import Path
import threading

from app.config import MODEL_ROOT

VISION_MODELS = {
    "qwen2.5-vl": {
        "name": "Qwen2.5-VL 3B",
        "repo": "Qwen/Qwen2.5-VL-3B-Instruct",
        "folder": "vision-qwen2.5-vl",
        "ram": "16+ ГБ",
        "vram": "8+ ГБ",
    },
    "smolvlm": {
        "name": "SmolVLM 256M",
        "repo": "HuggingFaceTB/SmolVLM-256M-Instruct",
        "folder": "vision-smolvlm",
        "ram": "8+ ГБ",
        "vram": "не требуется (медленнее на CPU)",
    },
}

_MODEL_CACHE = {}
_MODEL_LOCK = threading.RLock()


def vision_model_directory(model_id):
    entry = VISION_MODELS.get(str(model_id))
    return MODEL_ROOT / entry["folder"] if entry else MODEL_ROOT / "vision-unknown"


def _snapshot_valid(folder):
    folder = Path(folder)
    try:
        if not (folder / "config.json").is_file():
            return False
        import json
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        weights = list(folder.glob("*.safetensors")) + list(folder.glob("*.bin"))
        weights += list(folder.glob("*.safetensors.index.json")) + list(folder.glob("pytorch_model*.bin"))
        return bool(config.get("model_type") or config.get("architectures")) and any(
            p.is_file() and p.stat().st_size > 1024 * 1024 for p in weights
        )
    except (OSError, ValueError):
        return False


def vision_model_installed(model_id):
    if model_id in (None, "", "heuristics"):
        return True
    if str(model_id) not in VISION_MODELS:
        return False
    return _snapshot_valid(vision_model_directory(model_id))


def install_vision_model(model_id, ctx):
    entry = VISION_MODELS.get(str(model_id))
    if not entry:
        raise RuntimeError("Неизвестная Vision-модель.")
    target = vision_model_directory(model_id)
    if vision_model_installed(model_id):
        ctx.stage("Готово")
        ctx.progress(100, "Модель уже установлена — повторная загрузка не требуется.")
        return str(target)
    from app.model_download import download_hf_snapshot
    return download_hf_snapshot(entry["repo"], target, ctx, entry["name"])



def vision_runtime_available():
    """Return whether local inference dependencies can be imported."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        return False

def _load_model(model_id):
    if not vision_model_installed(model_id):
        raise RuntimeError("Файлы Vision-модели не найдены или повреждены. Установите модель во вкладке «ИИ-модели».")
    with _MODEL_LOCK:
        if model_id in _MODEL_CACHE:
            return _MODEL_CACHE[model_id]
        try:
            import torch
            from transformers import AutoProcessor
        except Exception as exc:
            raise RuntimeError(
                "Для локального запуска Vision необходимы PyTorch и Transformers. "
                "Выполните install_vision_dependencies.bat в папке ClipForge и перезапустите программу.\n" + str(exc)
            ) from exc
        folder = str(vision_model_directory(model_id))
        processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        kwargs = {"local_files_only": True, "trust_remote_code": False, "low_cpu_mem_usage": True}
        if torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.float16
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.float32

        # Use the architecture-specific class where available. Qwen2.5-VL is
        # not consistently registered in AutoModelForVision2Seq across the
        # supported Transformers releases, while SmolVLM is.
        try:
            if model_id == "qwen2.5-vl":
                from transformers import Qwen2_5_VLForConditionalGeneration
                model_class = Qwen2_5_VLForConditionalGeneration
            else:
                try:
                    from transformers import AutoModelForImageTextToText as model_class
                except ImportError:
                    from transformers import AutoModelForVision2Seq as model_class
            model = model_class.from_pretrained(folder, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                "Не удалось загрузить Vision-модель локально. Проверьте версию Transformers и целостность файлов: "
                + str(exc)
            ) from exc
        if not torch.cuda.is_available():
            model.to("cpu")
        model.eval()
        _MODEL_CACHE[model_id] = (processor, model, torch)
        return _MODEL_CACHE[model_id]


def describe_frame_local(model_id, frame):
    """Run one BGR frame through the installed local image-text model."""
    try:
        import cv2
        from PIL import Image
    except Exception as exc:
        raise RuntimeError("Для обработки кадров требуются OpenCV и Pillow: " + str(exc)) from exc
    processor, model, torch = _load_model(model_id)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    prompt = (
        "Опиши кратко по-русски, что происходит в кадре видео. "
        "Выдели важные действия, людей, объекты и заметный текст. "
        "Верни только JSON: {\"description\":\"...\",\"interesting\":0.0,"
        "\"tags\":[\"...\"],\"text_on_screen\":\"...\"}. "
        "interesting — оценка визуальной событийности от 0 до 1."
    )
    conversation = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    try:
        formatted_prompt = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False,
        )
        inputs = processor(text=formatted_prompt, images=[image], return_tensors="pt")
    except Exception as exc:
        raise RuntimeError("Не удалось подготовить изображение для Vision-модели: " + str(exc)) from exc
    try:
        device = next(model.parameters()).device
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        input_ids = inputs.get("input_ids")
        generated = output[:, input_ids.shape[1]:] if input_ids is not None else output
        answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    except Exception as exc:
        raise RuntimeError("Ошибка локального запуска Vision-модели: " + str(exc)) from exc
    from app.vision import _parse_answer
    return _parse_answer(answer)
