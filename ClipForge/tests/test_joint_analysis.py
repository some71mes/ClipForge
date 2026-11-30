import json

from app.analysis import make_candidates
from app.whisper_setup import model_files_present
from clipforge_core import get_webcam_enabled, get_webcam_regions, set_webcam_regions


def test_visual_event_can_create_candidate_without_transcript():
    visual = {"events": [{"t": 32.0, "kind": "webcam_motion", "score": 0.9}]}
    candidates = make_candidates([], min_len=15, max_len=180, visual=visual, duration=90)
    assert candidates
    assert candidates[0]["start"] <= 32.0 <= candidates[0]["end"]
    assert candidates[0]["visual_bonus"] > 0


def test_webcam_region_contributes_to_combined_candidate_score():
    units = [[
        {"text": "That", "start": 20.0, "end": 20.2},
        {"text": "is", "start": 20.2, "end": 20.4},
        {"text": "interesting.", "start": 20.4, "end": 20.8},
    ]]
    visual = {"events": [{"t": 20.5, "kind": "webcam_motion", "score": 0.8}]}
    candidates = make_candidates(units, min_len=0.5, max_len=30, visual=visual, duration=40)
    assert candidates
    assert any(item["visual_bonus"] > 0 for item in candidates)


def test_webcam_toggle_persists_without_manual_region(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    db = set_webcam_regions({"version": 1, "videos": {}}, video, [], enabled=True)
    assert get_webcam_enabled(db, video) is True
    assert get_webcam_regions(db, video) == []
    db = set_webcam_regions(db, video, [], enabled=False)
    assert get_webcam_enabled(db, video) is False


def test_tiny_whisper_model_is_not_rejected_for_being_under_100mb(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "whisper"}), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "vocabulary.txt").write_text("v" * 2048, encoding="utf-8")
    (tmp_path / "model.bin").write_bytes(b"0" * (11 * 1024 * 1024))
    assert model_files_present(tmp_path)
