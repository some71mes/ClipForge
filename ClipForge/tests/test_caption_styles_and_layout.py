"""Subtitle style and webcam-composition regression coverage."""
from pathlib import Path

import numpy as np

from clipforge_core import CAPTION_STYLES, build_ass, compose_webcam_frame


SAMPLE_WORDS = [
    {"text": "Это", "start": 0.00, "end": 0.24, "seg": 0},
    {"text": "проверка", "start": 0.22, "end": 0.80, "seg": 0},
    {"text": "русских", "start": 0.82, "end": 1.20, "seg": 0},
    {"text": "субтитров", "start": 1.18, "end": 1.80, "seg": 0},
    {"text": "работает?", "start": 1.80, "end": 2.30, "seg": 0},
    {"text": "Да!", "start": 2.31, "end": 2.70, "seg": 0},
]


def test_all_caption_styles_write_unicode_ass_files(tmp_path: Path):
    for style in CAPTION_STYLES:
        output = tmp_path / f"{style}.ass"
        result = build_ass(SAMPLE_WORDS, 0.0, 3.0, output, style=style)
        content = output.read_text(encoding="utf-8-sig")
        assert result == str(output)
        assert "[Events]" in content
        assert "Dialogue:" in content
        normalized = content.casefold()
        assert "русских" in normalized
        assert "субтитров" in normalized


def test_subtitle_group_intervals_do_not_overlap_next_group(tmp_path: Path):
    output = tmp_path / "captions.ass"
    build_ass(SAMPLE_WORDS, 0.0, 3.0, output, style="Классика")
    events = [line for line in output.read_text(encoding="utf-8-sig").splitlines()
              if line.startswith("Dialogue:")]
    assert len(events) >= 2
    # ASS time fields are centisecond timestamps; first subtitle's end is
    # bounded by the next group's start despite slightly overlapping ASR words.
    first = events[0].split(",")
    second = events[1].split(",")
    assert first[2] <= second[1]


def test_near_simultaneous_caption_groups_are_not_extended_over_each_other(tmp_path: Path):
    words = [
        {"text": "Первый?", "start": 0.00, "end": 0.80, "seg": 0},
        {"text": "Второй!", "start": 0.02, "end": 0.90, "seg": 1},
    ]
    output = tmp_path / "close-events.ass"
    build_ass(words, 0.0, 2.0, output, style="Классика")
    events = [line for line in output.read_text(encoding="utf-8-sig").splitlines()
              if line.startswith("Dialogue:")]
    assert len(events) == 2
    first, second = [line.split(",") for line in events]
    assert first[2] <= second[1]


def test_webcam_strip_can_be_composed_at_top_or_bottom():
    # Left crop is blue (main video); right crop is red (webcam). These distinct
    # regions make the strip ordering observable without rendering a full clip.
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    frame[:, :60] = (255, 0, 0)
    frame[:, 60:] = (0, 0, 255)
    main_box = (0, 0, 60, 120)
    camera_boxes = [(60, 0, 60, 120)]
    bottom = compose_webcam_frame(frame, main_box, camera_boxes, webcam_position="bottom")
    top = compose_webcam_frame(frame, main_box, camera_boxes, webcam_position="top")
    assert bottom.shape == top.shape == (1920, 1080, 3)
    # Webcam strip height is 640px. Red webcam is at the top only in top mode.
    assert tuple(top[10, 100]) == (0, 0, 255)
    assert tuple(bottom[10, 100]) == (255, 0, 0)
    assert tuple(top[700, 100]) == tuple(bottom[700, 100]) == (255, 0, 0)


def test_tiktok_phrase_events_never_overlap_and_share_one_layout(tmp_path: Path):
    words = [
        {"text": "Текст", "start": 0.00, "end": 0.48, "seg": 0},
        {"text": "всегда", "start": 0.40, "end": 0.78, "seg": 0},
        {"text": "ровный", "start": 0.75, "end": 1.28, "seg": 0},
        {"text": "здесь", "start": 1.20, "end": 1.68, "seg": 0},
    ]
    output = tmp_path / "tiktok-stable.ass"
    build_ass(words, 0.0, 2.0, output, style="TikTok")
    events = [line for line in output.read_text(encoding="utf-8-sig").splitlines()
              if line.startswith("Dialogue:")]
    assert len(events) >= len(words)

    parsed = []
    for event in events:
        fields = event.split(",", 9)
        parsed.append((fields[1], fields[2], fields[9]))
    parsed.sort(key=lambda item: item[0])
    for previous, current in zip(parsed, parsed[1:]):
        assert previous[1] <= current[0]

    # Every active state contains the entire caption phrase and uses one
    # centred anchor rather than separate per-word coordinates/scaling.
    for _, _, text in parsed:
        assert "ТЕКСТ" in text
        assert "ВСЕГДА" in text
        assert "РОВНЫЙ" in text
        assert "ЗДЕСЬ" in text
        assert text.count(r"\pos(540,") == 1
        assert r"\fscx" not in text


def test_tiktok_long_word_is_scaled_down_to_safe_font_size(tmp_path: Path):
    words = [
        {"text": "Сверхдлинноепоследовательноесловодляпроверки", "start": 0.0, "end": 1.3},
    ]
    output = tmp_path / "tiktok-wrap.ass"
    build_ass(words, 0.0, 2.0, output, style="TikTok")
    content = output.read_text(encoding="utf-8-sig")
    dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    assert dialogues
    assert all(r"\pos(540," in line for line in dialogues)
    sizes = [int(part.split("\\fs", 1)[1].split("\\", 1)[0])
             for part in dialogues]
    assert min(sizes) < 56
