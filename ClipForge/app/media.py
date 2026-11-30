"""Video probing, thumbnails and small media helpers shared by all sections."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from app.config import NO_WINDOW
from app.ffmpeg_tools import check_tools, run_cmd


def _fps_value(text):
    try:
        if "/" in str(text):
            num, den = str(text).split("/", 1)
            den = float(den)
            return float(num) / den if den else 0.0
        return float(text)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def probe(path) -> dict:
    """Return metadata for a video file (raises RuntimeError on failure)."""
    _, ffprobe = check_tools()
    raw = run_cmd([
        ffprobe, "-v", "error",
        "-show_entries", "format=duration,format_name,size:stream=width,height,r_frame_rate,codec_type,codec_name",
        "-of", "json", str(path),
    ])
    data = json.loads(raw)
    fmt = data.get("format") or {}
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise RuntimeError("В файле не обнаружена видеодорожка.")
    try:
        duration = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise RuntimeError("Не удалось определить длительность видео.")
    p = Path(path)
    try:
        size = int(fmt.get("size") or p.stat().st_size)
    except (TypeError, ValueError, OSError):
        size = 0
    return {
        "path": str(p),
        "name": p.name,
        "duration": duration,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": _fps_value(video.get("r_frame_rate")),
        "size": size,
        "format": (str(fmt.get("format_name") or "")).split(",")[0].upper() or p.suffix.lstrip(".").upper(),
        "codec": str(video.get("codec_name") or ""),
    }


def make_thumbnail(video_path, out_path, at=0.5, width=480) -> bool:
    """Save one JPEG thumbnail using OpenCV (falls back to FFmpeg)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return False
            total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if total > 0 and fps > 0:
                seconds = max(0.0, min(total / fps - 0.1, float(at)))
                cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok:
                return False
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, max(2, int(h * width / w))), interpolation=cv2.INTER_AREA)
            return bool(cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88]))
        finally:
            cap.release()
    except Exception:
        pass
    try:
        ffmpeg, _ = check_tools()
        subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, float(at)):.3f}",
             "-i", str(video_path), "-frames:v", "1", "-vf", f"scale={width}:-2", str(out_path)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW, timeout=30,
        )
        return out_path.is_file() and out_path.stat().st_size > 0
    except Exception:
        return False


def extract_frame_bgr(video_path, seconds=0.0):
    """Return one BGR frame (numpy) at ``seconds`` or None."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(seconds)) * 1000.0)
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()
    except Exception:
        return None


def audio_waveform(video_path, buckets=1200):
    """Cheap RMS envelope (0..1) for the timeline audio track."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    try:
        process = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(video_path), "-map", "0:a:0?", "-ac", "1",
             "-ar", "4000", "-f", "s16le", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW, timeout=120,
        )
        if process.returncode != 0 or not process.stdout:
            return []
        data = np.frombuffer(process.stdout, dtype="<i2").astype(np.float32) / 32768.0
        if data.size < buckets:
            return []
        chunk = data.size // buckets
        trimmed = data[:chunk * buckets].reshape(buckets, chunk)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-9)
        top = float(rms.max()) or 1.0
        return [round(min(1.0, float(v) / top), 3) for v in rms]
    except Exception:
        return []


def find_ffmpeg():
    return shutil.which("ffmpeg")


def default_output_dir():
    from app.config import EXPORTS_ROOT
    folder = Path(EXPORTS_ROOT)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        folder = Path.home()
    return folder
