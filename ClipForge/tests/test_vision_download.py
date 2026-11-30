import io
import json

from app import model_download


class Response:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_huggingface_snapshot_lists_all_repository_files(monkeypatch):
    payload = {"siblings": [
        {"rfilename": "config.json", "size": 20},
        {"rfilename": "model.safetensors", "size": 4096,
         "lfs": {"oid": "sha256:" + "a" * 64}},
        {"rfilename": "tokenizer.json", "size": 100},
    ]}
    monkeypatch.setattr(model_download, "_open", lambda *args, **kwargs: Response(payload))
    files = model_download._repo_files("example/model", require_whisper=False)
    assert [item["name"] for item in files] == [
        "config.json", "model.safetensors", "tokenizer.json"
    ]
    assert files[1]["sha256"] == "a" * 64


def test_huggingface_snapshot_rejects_empty_repository(monkeypatch):
    monkeypatch.setattr(model_download, "_open", lambda *args, **kwargs: Response({"siblings": []}))
    try:
        model_download._repo_files("example/empty", require_whisper=False)
    except model_download.ModelDownloadError:
        pass
    else:
        raise AssertionError("An empty model repository must be rejected")


def test_huggingface_snapshot_uses_lfs_size_when_top_level_size_missing(monkeypatch):
    payload = {"siblings": [
        {"rfilename": "config.json", "lfs": {"size": 20}},
        {"rfilename": "model.safetensors", "lfs": {"size": 4096,
         "oid": "sha256:" + "b" * 64}},
    ]}
    monkeypatch.setattr(model_download, "_open", lambda *args, **kwargs: Response(payload))
    files = model_download._repo_files("example/model", require_whisper=False)
    assert [item["size"] for item in files] == [20, 4096]
