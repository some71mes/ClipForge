"""Regression tests for the multi-webcam video layouts and their constraints."""
import numpy as np
import pytest

from app.camera_layout import validate_webcam_layout, webcam_layout_enabled
from app.faces import choose_active_webcam
from clipforge_core import compose_webcam_frame


def _sample_frame():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[:100, :100] = (0, 0, 255)       # camera 1: red
    frame[:100, 100:] = (255, 0, 0)      # camera 2: blue
    frame[100:, :] = (0, 255, 0)         # gameplay: green
    return frame


def _boxes():
    return [(0, 0, 100, 100), (100, 0, 100, 100)]


def test_multi_camera_mode_splits_bottom_strip_evenly():
    result = compose_webcam_frame(_sample_frame(), (0, 100, 200, 100), _boxes(), webcam_layout="multi")
    assert result.shape == (1920, 1080, 3)
    assert tuple(result[1500, 200]) == (0, 0, 255)
    assert tuple(result[1500, 850]) == (255, 0, 0)


def test_top_bottom_mode_places_camera_feeds_at_both_edges():
    result = compose_webcam_frame(_sample_frame(), (0, 100, 200, 100), _boxes(), webcam_layout="top_bottom")
    assert result.shape == (1920, 1080, 3)
    assert tuple(result[100, 200]) == (0, 0, 255)
    assert tuple(result[1000, 200]) == (0, 255, 0)
    assert tuple(result[1800, 850]) == (255, 0, 0)


def test_two_bottom_and_switching_use_expected_camera_feeds():
    frame = _sample_frame()
    two_bottom = compose_webcam_frame(frame, (0, 100, 200, 100), _boxes(), webcam_layout="two_bottom")
    switching = compose_webcam_frame(frame, (0, 100, 200, 100), _boxes(), webcam_layout="switching", active_camera_index=1)
    assert tuple(two_bottom[1500, 200]) == (0, 0, 255)
    assert tuple(two_bottom[1500, 850]) == (255, 0, 0)
    assert tuple(switching[1500, 540]) == (255, 0, 0)


def test_all_top_bottom_and_legacy_compositions_keep_vertical_size():
    frame = _sample_frame()
    for mode in ("bottom", "top", "multi", "top_bottom", "switching", "two_bottom"):
        result = compose_webcam_frame(frame, (0, 100, 200, 100), _boxes(), webcam_layout=mode)
        assert result.shape == (1920, 1080, 3)


def test_multi_camera_modes_are_disabled_for_one_camera():
    for mode in ("multi", "top_bottom", "switching", "two_bottom"):
        assert not webcam_layout_enabled(mode, 1)
    assert webcam_layout_enabled("bottom", 1)
    assert webcam_layout_enabled("top", 1)


def test_two_bottom_requires_exactly_two_regions():
    assert webcam_layout_enabled("two_bottom", 2)
    assert not webcam_layout_enabled("two_bottom", 3)
    with pytest.raises(ValueError):
        validate_webcam_layout("two_bottom", 3)
    with pytest.raises(ValueError):
        validate_webcam_layout("switching", 1)
    validate_webcam_layout("top_bottom", 2)


class _ColorFaceDetector:
    """Tiny fake Haar-style detector: a face exists only in blue/green crops."""
    def detectMultiScale(self, gray, **_kwargs):
        # Distinguish the two camera crops through a deterministic mean level.
        if float(gray.mean()) > 60:
            return [(10, 10, 30, 30)]
        return []


def test_face_selector_retains_previous_camera_when_no_face_is_detected():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :100] = (0, 0, 0)
    frame[:, 100:] = (255, 255, 255)
    index, scores = choose_active_webcam(frame, [(0, 0, 100, 100), (100, 0, 100, 100)], _ColorFaceDetector(), 0)
    assert index == 1
    assert scores[1][0] == 1
    index, scores = choose_active_webcam(np.zeros_like(frame), [(0, 0, 100, 100), (100, 0, 100, 100)], _ColorFaceDetector(), 1)
    assert index == 1


def test_multi_camera_mode_distributes_four_cameras_evenly():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    frame[:200, :200] = (0, 0, 255)
    frame[:200, 200:] = (0, 255, 0)
    frame[200:, :200] = (255, 0, 0)
    frame[200:, 200:] = (0, 255, 255)
    boxes = [(0, 0, 200, 200), (200, 0, 200, 200),
             (0, 200, 200, 200), (200, 200, 200, 200)]
    result = compose_webcam_frame(frame, (0, 0, 400, 400), boxes, webcam_layout="multi")
    assert tuple(result[1500, 100]) == (0, 0, 255)
    assert tuple(result[1500, 360]) == (0, 255, 0)
    assert tuple(result[1500, 620]) == (255, 0, 0)
    assert tuple(result[1500, 900]) == (0, 255, 255)


def test_two_bottom_renderer_rejects_more_than_two_camera_regions():
    with pytest.raises(ValueError, match="ровно две"):
        compose_webcam_frame(_sample_frame(), (0, 100, 200, 100),
                             _boxes() + [(0, 0, 20, 20)], webcam_layout="two_bottom")
