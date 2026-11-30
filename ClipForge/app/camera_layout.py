"""Rules and validation for single- and multi-webcam output layouts."""

MULTI_CAMERA_LAYOUTS = frozenset({"multi", "top_bottom", "switching", "two_bottom"})


def webcam_layout_enabled(layout: str, camera_count: int) -> bool:
    """Whether a layout can be selected for the number of configured cameras."""
    count = max(0, int(camera_count or 0))
    layout = str(layout or "bottom").lower()
    if count <= 0:
        return False
    if layout == "two_bottom":
        return count == 2
    if layout in MULTI_CAMERA_LAYOUTS:
        return count >= 2
    return True


def validate_webcam_layout(layout: str, camera_count: int) -> None:
    """Raise a user-facing error when a selected layout lacks camera regions."""
    layout = str(layout or "bottom").lower()
    count = max(0, int(camera_count or 0))
    if layout in MULTI_CAMERA_LAYOUTS and count < 2:
        raise ValueError("Выбранный режим требует минимум две области веб-камеры.")
    if layout == "two_bottom" and count != 2:
        raise ValueError("Режим «Две веб-камеры снизу» рассчитан ровно на две выбранные области.")
