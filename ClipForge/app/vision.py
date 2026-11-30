"""Local visual analysis of video.

Two layers, both fully offline:

1. **Frame heuristics** (always available): sampled frames are compared for
   scene changes, motion energy, edge density and brightness.  No model, no
   network, no GPU required.
2. **Local vision-language model** (optional): an installed Hugging Face
   Transformers model describes selected keyframes directly in this process.
   No Ollama, HTTP endpoint, or external server is required.

Nothing in this module uploads media anywhere else.
"""
from __future__ import annotations

import base64
import json
import math
import urllib.error
import urllib.parse
import urllib.request

SCENE_THRESHOLD = 0.30
MOTION_THRESHOLD = 0.085
MAX_DESCRIPTION_FRAMES = 40


class VisionError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Heuristic frame analysis
# ---------------------------------------------------------------------------
def _frame_features(small, prev_gray, prev_hist):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    scene = 0.0
    motion = 0.0
    if prev_hist is not None:
        scene = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
    if prev_gray is not None:
        diff = cv2.absdiff(gray, prev_gray)
        motion = float(diff.mean()) / 255.0
    edges = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    brightness = float(gray.mean()) / 255.0
    return {
        "scene": round(scene, 4),
        "motion": round(motion, 4),
        "edges": round(min(1.0, edges / 900.0), 4),
        "brightness": round(brightness, 4),
    }, gray, hist


def analyze_frames(video_path, duration, ctx, interval=2.0, max_frames=6000, webcam_regions=None):
    """Sample frames and return activity events on the source timeline."""
    import cv2
    import numpy as np

    interval = max(0.5, min(10.0, float(interval or 2.0)))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VisionError("Не удалось открыть видео для визуального анализа.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps < 1 or fps > 240:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        total = int(duration * fps)
    step = max(1, int(round(interval * fps)))
    targets = set(range(0, max(total, step), step))
    if len(targets) > max_frames:
        # Keep coverage bounded for very long sources.
        factor = int(math.ceil(len(targets) / float(max_frames)))
        targets = set(sorted(targets)[::factor])

    frames = []
    events = []
    prev_gray = None
    prev_hist = None
    webcam_previous = [None for _ in (webcam_regions or [])]
    index = 0
    last_check = 0
    try:
        while index in targets or index < total:
            if index % 150 == 0:
                ctx.check()
                if total:
                    ctx.progress(100.0 * index / float(total),
                                 f"Видеоанализ: {int(100 * index / max(1, total))}%")
            if index not in targets:
                if not cap.grab():
                    break
                index += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            small = cv2.resize(frame, (320, max(2, int(180 * height / max(1, width)))),
                               interpolation=cv2.INTER_AREA) if width > 320 else frame
            features, prev_gray, prev_hist = _frame_features(small, prev_gray, prev_hist)
            t = index / fps
            record = {"t": round(t, 3), **features}
            frames.append(record)
            if prev_gray is not None:
                if features["scene"] >= SCENE_THRESHOLD:
                    events.append({"t": record["t"], "kind": "scene",
                                   "score": round(min(1.0, features["scene"] / 0.6), 3),
                                   "detail": "смена сцены"})
                elif features["motion"] >= MOTION_THRESHOLD:
                    events.append({"t": record["t"], "kind": "motion",
                                   "score": round(min(1.0, features["motion"] / 0.2), 3),
                                   "detail": "динамика в кадре"})
            # Analyse manually selected webcam rectangles separately from the full frame.
            if webcam_regions:
                for region_index, region in enumerate(webcam_regions[:4]):
                    try:
                        rx, ry, rw, rh = [float(v) for v in region]
                        x1, y1 = max(0, int(rx * width)), max(0, int(ry * height))
                        x2, y2 = min(width, int((rx + rw) * width)), min(height, int((ry + rh) * height))
                        crop = frame[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue
                        crop = cv2.resize(crop, (160, 90), interpolation=cv2.INTER_AREA)
                        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        previous = webcam_previous[region_index]
                        if previous is not None:
                            cam_motion = float(cv2.absdiff(crop_gray, previous).mean()) / 255.0
                            if cam_motion >= MOTION_THRESHOLD * 0.8:
                                events.append({"t": record["t"], "kind": "webcam_motion",
                                               "region": region_index, "score": round(min(1.0, cam_motion / 0.18), 3),
                                               "detail": f"движение в области веб-камеры {region_index + 1}"})
                        webcam_previous[region_index] = crop_gray
                    except (TypeError, ValueError, IndexError):
                        continue
            index += 1
    finally:
        cap.release()

    if not frames:
        raise VisionError("Не удалось прочитать кадры для визуального анализа.")
    return {
        "interval": interval,
        "fps": round(fps, 3),
        "frames": frames,
        "events": events,
        "webcam_regions_analyzed": len(webcam_regions or []),
        "backend": "heuristics",
    }


# ---------------------------------------------------------------------------
# Optional local Hugging Face Vision model (no HTTP server / Ollama)
# ---------------------------------------------------------------------------
def describe_keyframes(video_path, vision, ctx, model_id, limit=MAX_DESCRIPTION_FRAMES):
    """Describe selected keyframes with an installed local Transformers model."""
    import cv2
    from app.vision_models import describe_frame_local

    events = vision.get("events") or []
    duration = float((vision.get("frames") or [{"t": 0}])[-1]["t"])
    times = [float(event["t"]) for event in events if event.get("kind") == "scene"]
    if len(times) < 4:
        step = max(4.0, duration / 8.0)
        times.extend(t for t in (step * i for i in range(1, 8)) if t < duration)
    times = sorted(set(round(t, 2) for t in times))[:limit]
    if not times:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    results = []
    try:
        for order, moment in enumerate(times):
            ctx.check()
            cap.set(cv2.CAP_PROP_POS_MSEC, moment * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            try:
                info = describe_frame_local(model_id, frame)
            except Exception as error:
                ctx.log(f"Кадр {moment:.1f} с: локальная Vision-модель не ответила ({error})", "warning")
                continue
            results.append({"t": round(moment, 2), **info})
            ctx.progress(100.0 * (order + 1) / len(times),
                         f"Локальный Vision-анализ: {order + 1} из {len(times)} кадров")
    finally:
        cap.release()
    return results
