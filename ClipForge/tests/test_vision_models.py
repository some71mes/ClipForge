import json

from app import vision_models


def test_vision_models_use_huggingface_repositories():
    assert vision_models.VISION_MODELS["qwen2.5-vl"]["repo"] == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert vision_models.VISION_MODELS["smolvlm"]["repo"] == "HuggingFaceTB/SmolVLM-256M-Instruct"
    assert all("ollama" not in str(value).lower() for value in vision_models.VISION_MODELS.values())


def test_vision_model_installed_checks_local_files(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_models, "MODEL_ROOT", tmp_path)
    folder = vision_models.vision_model_directory("smolvlm")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "smolvlm"}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * (1024 * 1024 + 1))
    assert vision_models.vision_model_installed("smolvlm")
    (folder / "model.safetensors").unlink()
    assert not vision_models.vision_model_installed("smolvlm")


def test_heuristics_are_always_available():
    assert vision_models.vision_model_installed("heuristics")
    assert not vision_models.vision_model_installed("unknown")
