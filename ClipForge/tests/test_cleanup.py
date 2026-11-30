"""Only ClipForge-owned temporary artifacts may be deleted."""
from pathlib import Path

from app.cleanup import cleanup_temporary_files


def test_cleanup_preserves_ready_outputs_and_unrelated_files(tmp_path: Path):
    temp_root = tmp_path / "temp"
    (temp_root / "old-session").mkdir(parents=True)
    (temp_root / "old-session" / "cache.bin").write_bytes(b"temporary")
    (temp_root / "single.tmp").write_bytes(b"temporary")

    output_root = tmp_path / "output"
    project_dir = output_root / "project-1"
    (project_dir / ".work").mkdir(parents=True)
    (project_dir / ".work" / "render.part").write_bytes(b"in progress")
    ready = project_dir / "clip_01.mp4"
    ready.write_bytes(b"final video")
    report = project_dir / "report.json"
    report.write_text("[]", encoding="utf-8")

    removed = cleanup_temporary_files(temp_root, output_root)

    assert removed
    assert list(temp_root.iterdir()) == []
    assert not (project_dir / ".work").exists()
    assert ready.read_bytes() == b"final video"
    assert report.read_text(encoding="utf-8") == "[]"
