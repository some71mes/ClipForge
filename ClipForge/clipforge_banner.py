"""Automatic green-screen banner-video inserts for ClipForge.

The banner is a normal video file chosen by the user in the GUI.  At each
calculated trigger the main frame freezes, the banner plays in full (video and
audio), then the main video continues from the same source frame.  This module
contains no Qt code and no new third-party dependencies: OpenCV and NumPy are
already part of ClipForge.

Key properties:
* green background is keyed out per banner frame with a soft matte and despill;
* transparent borders are trimmed using one global bounding box, so animated
  artwork stays stable instead of jumping between frames;
* the banner video keeps its aspect ratio and is centred exactly;
* keyed banner frames are cached (LRU) and decoded only for visible insertions,
  avoiding unnecessary full-video preprocessing.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np

from clipforge_core import OUT_H, OUT_W

BANNER_MAX_WIDTH_RATIO = 0.96      # banner must stay fully inside the frame
BANNER_MAX_HEIGHT_RATIO = 0.96
BANNER_MIN_AREA_RATIO = 0.25       # requested minimum visible area
BANNER_PLAYBACK_SPEED = 1.1        # max requested playback speed
BANNER_FRAME_CACHE = 120           # keyed frames kept in memory (~100 MB max)
BANNER_MAX_SOURCE_SECONDS = 60.0   # guard against selecting a whole long video
BANNER_OUTPUT_FPS = 30.0


class BannerError(RuntimeError):
    """The banner video is missing, unreadable or contains no visible pixels."""


def _smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    span = max(1e-6, float(edge1) - float(edge0))
    t = np.clip((values - float(edge0)) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _green_matte(bgr: np.ndarray) -> np.ndarray:
    """Return a soft 0..1 mask where 1 is green background."""
    import cv2

    pixels = bgr.astype(np.float32)
    blue, green, red = cv2.split(pixels)
    maximum_rb = np.maximum(red, blue)
    green_excess = green - maximum_rb
    green_ratio = green_excess / (green + 1.0)
    excess_score = _smoothstep(0.10, 0.55, green_ratio)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.float32)
    saturation = hsv[..., 1].astype(np.float32) / 255.0
    value = hsv[..., 2].astype(np.float32) / 255.0
    hue_score = _smoothstep(32.0, 42.0, hue) * (1.0 - _smoothstep(86.0, 98.0, hue))
    saturation_score = _smoothstep(0.16, 0.36, saturation)
    value_score = _smoothstep(0.02, 0.10, value)
    hsv_score = hue_score * saturation_score * value_score

    return np.clip(np.maximum(excess_score, hsv_score * 0.92), 0.0, 1.0)


def _key_frame(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Key green, despill the edges and return (BGR, alpha uint8)."""
    import cv2

    mask = _green_matte(bgr)
    # Steep curve: everything that is clearly artwork becomes 100% opaque,
    # the green background becomes 100% transparent, only the thin edge is soft.
    alpha_float = _smoothstep(0.04, 0.90, 1.0 - mask)

    # Pull green out of semi-transparent key edges.  Without this step the
    # anti-aliased border keeps a green fringe over the source video.
    despilled = bgr.copy()
    pixels = despilled.astype(np.int16)
    blue, green, red = cv2.split(pixels)
    maximum_rb = np.maximum(red, blue)
    has_green_dominance = green > maximum_rb
    if np.any(has_green_dominance):
        green = np.where(has_green_dominance, maximum_rb, green)
        despilled = cv2.merge([blue.astype(np.uint8), green.astype(np.uint8), red.astype(np.uint8)])

    alpha = np.clip(alpha_float * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha[alpha < 4] = 0
    alpha[alpha > 251] = 255
    # A tiny blur softens the keyed edge; despill above prevents a green halo.
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    alpha[alpha < 3] = 0
    return despilled, alpha


def _resize_even(image: np.ndarray, width: int, height: int, is_alpha: bool) -> np.ndarray:
    import cv2

    width = max(2, int(width) // 2 * 2)
    height = max(2, int(height) // 2 * 2)
    shrinking = width < image.shape[1] or height < image.shape[0]
    if is_alpha:
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    else:
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interpolation)


def _capture_fps(cap) -> float:
    import cv2
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps < 1.0 or fps > 240.0:
        return 30.0
    return fps


@dataclass(frozen=True)
class BannerFrame:
    """One keyed, cropped and scaled banner frame."""

    bgr: np.ndarray
    alpha: np.ndarray
    premultiplied: np.ndarray
    inverse_alpha: np.ndarray
    x: int
    y: int

    @property
    def width(self) -> int:
        return int(self.alpha.shape[1])

    @property
    def height(self) -> int:
        return int(self.alpha.shape[0])


class BannerVideo:
    """Lazy decoder/cache for the user-selected banner video."""

    def __init__(self, path: Path, fps: float, frame_count: int,
                 crop_box: tuple[int, int, int, int], target_width: int,
                 target_height: int, source_width: int, source_height: int):
        self.path = path
        self.fps = float(fps)
        self.frame_count = int(frame_count)
        self.crop_box = tuple(int(v) for v in crop_box)
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.source_width = int(source_width)
        self.source_height = int(source_height)
        self.x = (OUT_W - self.target_width) // 2
        self.y = (OUT_H - self.target_height) // 2
        self.area_ratio = (self.target_width * self.target_height) / float(OUT_W * OUT_H)
        self._cap = None
        self._next_index = -1
        self._cache: OrderedDict[int, BannerFrame] = OrderedDict()

    @property
    def duration(self) -> float:
        return self.frame_count / max(1.0, self.fps)

    def _open(self):
        import cv2
        if self._cap is None:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = None
                raise BannerError(f"Не удалось открыть видео баннера:\n{self.path}")
            self._next_index = -1

    def _make_frame(self, image: np.ndarray) -> BannerFrame:
        import cv2
        keyed, alpha = _key_frame(image)
        x1, y1, x2, y2 = self.crop_box
        keyed = keyed[y1:y2, x1:x2]
        alpha = alpha[y1:y2, x1:x2]
        keyed = _resize_even(keyed, self.target_width, self.target_height, is_alpha=False)
        alpha = _resize_even(alpha, keyed.shape[1], keyed.shape[0], is_alpha=True)
        # Resampling can mix red and blue neighbours and re-create a small green
        # dominance.  Despill once more on the final overlay pixels.
        blue, green, red = cv2.split(keyed)
        green = np.minimum(green, np.maximum(red, blue))
        keyed = cv2.merge([blue, green, red])
        alpha_float = alpha.astype(np.float32)[..., None] / 255.0
        return BannerFrame(
            bgr=keyed,
            alpha=alpha,
            premultiplied=keyed.astype(np.float32) * alpha_float,
            inverse_alpha=1.0 - alpha_float,
            x=self.x,
            y=self.y,
        )

    def frame_at(self, elapsed: float) -> BannerFrame | None:
        """Return the keyed banner frame for the elapsed time in seconds."""
        import cv2

        index = int(max(0.0, float(elapsed)) * self.fps + 1e-6)
        index = max(0, min(self.frame_count - 1, index))
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached

        self._open()
        try:
            if index != self._next_index:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self._cap.read()
            if not ok:
                # Some containers fail on an exact seek; reopen and retry once.
                self._cap.release()
                self._cap = None
                self._open()
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = self._cap.read()
            if not ok:
                return None
            self._next_index = index + 1
            frame = self._make_frame(image)
        except BannerError:
            raise
        except Exception as exc:
            raise BannerError(f"Ошибка чтения кадра видео баннера:\n{self.path}\n{exc}") from exc

        self._cache[index] = frame
        while len(self._cache) > BANNER_FRAME_CACHE:
            self._cache.popitem(last=False)
        return frame

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cache.clear()


def _scan_banner(path: Path) -> tuple[float, int, tuple[int, int, int, int], int, int]:
    """First pass: validate the video and find a stable global content box."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise BannerError(
            f"Не удалось открыть видео баннера:\n{path}\n"
            "Поддерживаются MP4, MOV, MKV, AVI и WEBM."
        )
    fps = _capture_fps(cap)
    estimated_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    if estimated_frames > 0 and estimated_frames / fps > BANNER_MAX_SOURCE_SECONDS + 1.0:
        cap.release()
        raise BannerError(
            "Видео баннера слишком длинное. Выберите короткий ролик "
            f"(не более {int(BANNER_MAX_SOURCE_SECONDS)} секунд)."
        )
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first_size = None
    min_x = min_y = None
    max_x = max_y = None
    frames = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frames += 1
            if frames / fps > BANNER_MAX_SOURCE_SECONDS + 1.0:
                raise BannerError(
                    "Видео баннера слишком длинное. Выберите короткий ролик "
                    f"(не более {int(BANNER_MAX_SOURCE_SECONDS)} секунд)."
                )
            if first_size is None:
                first_size = (int(image.shape[1]), int(image.shape[0]))
            _, alpha = _key_frame(image)
            visible = np.argwhere(alpha > 8)
            if visible.size == 0:
                continue
            top, left = visible.min(axis=0)
            bottom, right = visible.max(axis=0) + 1
            min_x = left if min_x is None else min(min_x, int(left))
            min_y = top if min_y is None else min(min_y, int(top))
            max_x = right if max_x is None else max(max_x, int(right))
            max_y = bottom if max_y is None else max(max_y, int(bottom))
    finally:
        cap.release()

    if frames == 0 or first_size is None:
        raise BannerError(f"Видео баннера не содержит читаемых кадров:\n{path}")
    if source_width < 2 or source_height < 2:
        source_width, source_height = first_size
    if min_x is None:
        raise BannerError(
            "После удаления зелёного фона в видео баннера не осталось видимых "
            "пикселей. Проверьте, что фон действительно зелёный."
        )
    width = max_x - min_x
    height = max_y - min_y
    if width < 4 or height < 4:
        raise BannerError("Видимая область видео баннера слишком маленькая.")
    return fps, frames, (min_x, min_y, max_x, max_y), source_width, source_height


def prepare_banner_video(path: os.PathLike | str) -> BannerVideo:
    """Validate and prepare a green-screen banner video for timed overlay."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise BannerError(
            "Видео баннера не найдено:\n"
            f"{source}\n\n"
            "Выберите существующий видеофайл баннера в интерфейсе ClipForge."
        )

    try:
        fps, frames, crop_box, source_width, source_height = _scan_banner(source)
    except BannerError:
        raise
    except Exception as exc:
        raise BannerError(f"Не удалось подготовить видео баннера:\n{source}\n{exc}") from exc
    content_width = crop_box[2] - crop_box[0]
    content_height = crop_box[3] - crop_box[1]
    max_width = max(2, int(round(OUT_W * BANNER_MAX_WIDTH_RATIO)))
    max_height = max(2, int(round(OUT_H * BANNER_MAX_HEIGHT_RATIO)))
    scale = min(max_width / float(content_width), max_height / float(content_height))
    target_width = max(2, int(round(content_width * scale)) // 2 * 2)
    target_height = max(2, int(round(content_height * scale)) // 2 * 2)
    target_width = min(target_width, max_width // 2 * 2)
    target_height = min(target_height, max_height // 2 * 2)

    return BannerVideo(
        path=source,
        fps=fps,
        frame_count=frames,
        crop_box=crop_box,
        target_width=target_width,
        target_height=target_height,
        source_width=source_width,
        source_height=source_height,
    )


def overlay_banner(frame: np.ndarray, banner: BannerVideo, elapsed: float) -> None:
    """Composite the banner frame for ``elapsed`` over a BGR frame in place."""
    prepared = banner.frame_at(elapsed)
    if prepared is None:
        return
    height, width = prepared.height, prepared.width
    x, y = prepared.x, prepared.y
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise BannerError("Внутренняя ошибка: кадр для баннера должен быть BGR.")
    if y < 0 or x < 0 or y + height > frame.shape[0] or x + width > frame.shape[1]:
        return
    region = frame[y:y + height, x:x + width].astype(np.float32)
    region *= prepared.inverse_alpha
    region += prepared.premultiplied
    frame[y:y + height, x:x + width] = np.clip(region, 0, 255).astype(np.uint8)


def banner_trigger_times(duration: float) -> list[float]:
    """Return source-timeline trigger points for the automatic banner.

    Every complete minute has exactly one trigger at its 30-second mark
    (00:30, 01:30, 02:30, ...).  The final partial minute is handled
    independently: if it is strictly longer than 10 seconds, add one trigger
    at the midpoint of that remainder.  No trigger is added for a remainder
    of 10 seconds or less.

    Examples: 8 s -> []; 12 s -> [6]; 60 s -> [30]; 72 s -> [30, 66];
    80 s -> [30, 70]; 120 s -> [30, 90]; 150 s -> [30, 90, 135].

    Keep the computed floating-point timestamps unrounded so sub-second source
    durations (including milliseconds) are retained for downstream audio/video
    synchronization.
    """
    try:
        duration = float(duration)
    except (TypeError, ValueError, OverflowError):
        return []
    if not np.isfinite(duration) or duration <= 0.0:
        return []

    full_minutes = int(duration // 60.0)
    times = [minute * 60.0 + 30.0 for minute in range(full_minutes)]

    remainder = duration - full_minutes * 60.0
    if remainder > 10.0:
        times.append(full_minutes * 60.0 + remainder / 2.0)

    return times


def banner_trigger_times_for_clip(clip_start: float, clip_end: float) -> list[float]:
    """Trigger points for one output clip, on the source timeline.

    The rules of ``banner_trigger_times`` are applied to the clip's own length
    (without banners), so every finished video gets its banners in the middle
    of each of its minutes, whatever part of the long source it was cut from.
    """
    start = float(clip_start)
    length = float(clip_end) - start
    return [start + t for t in banner_trigger_times(length)]


def banner_insertions_for_clip(clip_start: float, clip_end: float, trigger_times: list[float],
                               banner_duration: float,
                               speed: float = BANNER_PLAYBACK_SPEED) -> list[dict]:
    """Build full banner-insertion descriptors for one source clip.

    The main video is frozen at ``source_time`` while the banner plays.  A
    trigger close to the clip end still plays the full banner; the remaining
    main frames continue afterwards.  If the clip begins in the middle of a
    banner, the remaining part of that banner is played at the clip start.

    Each descriptor contains absolute/local source times, the banner offset,
    native playback length, output frame count and speed-adjusted output
    duration.
    """
    start = float(clip_start)
    end = float(clip_end)
    banner_duration = max(0.01, float(banner_duration))
    speed = max(1.0, min(1.1, float(speed)))
    if end <= start:
        return []

    insertions: list[dict] = []
    for point in trigger_times:
        point = float(point)
        if point >= end - 1e-6:
            continue
        if point + banner_duration <= start + 1e-6:
            continue
        source_time = max(start, point)
        offset = max(0.0, start - point)
        play_seconds = banner_duration - offset
        if play_seconds <= 0.01:
            continue
        frames = max(1, int(np.ceil(play_seconds / speed * BANNER_OUTPUT_FPS)))
        output_duration = frames / BANNER_OUTPUT_FPS
        insertions.append({
            "source_time": source_time,
            "local_source_time": source_time - start,
            "banner_offset": offset,
            "play_seconds": play_seconds,
            "frames": frames,
            "output_duration": round(output_duration, 6),
            "speed": round(speed, 4),
        })
    return sorted(insertions, key=lambda item: item["source_time"])


def format_trigger_list(trigger_times: list[float], limit: int = 5) -> str:
    """Compact human-readable list for the processing log."""
    if not trigger_times:
        return "нет"
    shown = [f"{int(t // 60):02d}:{t % 60:05.2f}" for t in trigger_times[:limit]]
    suffix = "…" if len(trigger_times) > limit else ""
    return ", ".join(shown) + suffix
