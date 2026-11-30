"""FFmpeg / FFprobe wrappers and video probing."""
from __future__ import annotations

import re, json, shutil, subprocess
from app.common import Cancelled
from app.config import NO_WINDOW


def run_cmd(args, log=None):
    p = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if p.returncode != 0:
        tail = (p.stdout or "")[-5000:]
        raise RuntimeError(f"Команда завершилась с кодом {p.returncode}:\n{' '.join(map(str,args))}\n{tail}")
    return p.stdout


def run_ffmpeg(args, total_seconds, on_progress, cancelled):
    """Run ffmpeg and report real encoding progress (0..1) from its -progress output."""
    ffmpeg, _ = check_tools()
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1"] + list(map(str, args))
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    tail = []
    total = max(0.1, float(total_seconds))
    try:
        for line in p.stdout:
            line = line.strip()
            if line.startswith(("out_time_us=", "out_time_ms=")):
                try:
                    on_progress(max(0.0, min(1.0, int(line.split("=", 1)[1]) / 1e6 / total)))
                except ValueError:
                    pass
            elif line and not re.match(r"^[a-z_0-9]+=", line):
                tail.append(line)
                tail = tail[-40:]
            if cancelled():
                raise Cancelled()
    except BaseException:
        p.kill(); p.wait()
        raise
    code = p.wait()
    if code != 0:
        raise RuntimeError(f"FFmpeg завершился с кодом {code}:\n" + "\n".join(tail))


def check_tools():
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Не найден FFmpeg/FFprobe. Установите FFmpeg и добавьте папку bin в PATH, затем перезапустите программу.")
    return ffmpeg, ffprobe


def probe_video(path):
    _, ffprobe = check_tools()
    raw = run_cmd([ffprobe, "-v", "error", "-show_entries", "format=duration:stream=width,height,r_frame_rate,codec_type", "-of", "json", str(path)])
    data = json.loads(raw)
    try:
        duration = float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise RuntimeError("Не удалось определить длительность видео.")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        raise RuntimeError("В файле не обнаружена видеодорожка.")
    return duration, int(v["width"]), int(v["height"])


def has_audio_stream(path):
    """Return True when the file contains at least one audio stream."""
    _, ffprobe = check_tools()
    raw = run_cmd([
        ffprobe, "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
    ])
    return bool(raw.strip())
