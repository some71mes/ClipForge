"""Offline audio-energy analysis for ClipForge.

The application intentionally does not require librosa or any cloud service.
FFmpeg decodes the audio track to a temporary mono WAV file and NumPy computes:

* a normalised loudness envelope;
* silence/pause runs (useful for dramatic beats);
* a simple zero-crossing / spectral-flatness heuristic for applause;
* a rhythmic energy-burst heuristic for possible laughter.

The heuristics are deliberately conservative and only add a modest bonus to a
candidate.  They never decide a clip on their own and a failure in this module
is non-fatal for the main video pipeline.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

SAMPLE_RATE = 8000
SUB_SECONDS = 0.05
BIN_SECONDS = 0.5
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class AudioAnalysisError(RuntimeError):
    """The audio track could not be decoded or analysed."""


class AudioCancelled(Exception):
    """The user pressed Stop during audio analysis."""


def _tail(path: Path, limit: int = 2500) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:].strip()


def extract_audio_wav(video_path: os.PathLike | str, ffmpeg: str, destination: os.PathLike | str,
                      cancelled: Callable[[], bool] | None = None) -> Path:
    """Decode the first audio stream to mono 8 kHz PCM using FFmpeg."""
    destination = Path(destination)
    log_path = destination.with_suffix(".ffmpeg.log")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(video_path), "-map", "0:a:0", "-vn",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
        str(destination),
    ]
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=log_file, creationflags=NO_WINDOW,
        )
        try:
            while process.poll() is None:
                if cancelled and cancelled():
                    process.kill()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    raise AudioCancelled()
                time.sleep(0.12)
        finally:
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    if process.returncode != 0:
        detail = _tail(log_path)
        raise AudioAnalysisError(
            "FFmpeg не смог извлечь аудиодорожку. Проверьте, что в видео есть звук.\n" + detail
        )
    if not destination.is_file() or destination.stat().st_size < 1024:
        raise AudioAnalysisError("Аудиодорожка пуста или слишком короткая для анализа.")
    return destination


def _read_wav(path: os.PathLike | str) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.getnframes()
        if sample_width != 2:
            raise AudioAnalysisError(f"Неожиданный формат WAV: {sample_width * 8} бит.")
        raw = wav.readframes(frames)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data


def _runs(mask: np.ndarray, minimum: int = 1, gap: int = 0) -> list[tuple[int, int]]:
    """Return (start, end) runs of True values; ``end`` is exclusive."""
    runs: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(bool(v) for v in mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    if gap > 0 and runs:
        merged = [runs[0]]
        for start, end in runs[1:]:
            prev_start, prev_end = merged[-1]
            if start - prev_end <= gap:
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))
        runs = merged
    return [(start, end) for start, end in runs if end - start >= minimum]


def _intervals(mask: np.ndarray, minimum_bins: int = 1, gap_bins: int = 0) -> list[dict]:
    return [
        {"start": round(start * BIN_SECONDS, 2), "end": round(end * BIN_SECONDS, 2)}
        for start, end in _runs(mask, minimum=minimum_bins, gap=gap_bins)
    ]


def _spectral_features(samples: np.ndarray, sample_rate: int = SAMPLE_RATE,
                       cancelled: Callable[[], bool] | None = None
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-bin spectral flatness, centroid and normalised flux."""
    win = max(64, int(sample_rate * BIN_SECONDS))
    count = len(samples) // win
    flatness = np.zeros(count, dtype=np.float32)
    centroid = np.zeros(count, dtype=np.float32)
    flux = np.zeros(count, dtype=np.float32)
    if count == 0:
        return flatness, centroid, flux
    frequencies = np.fft.rfftfreq(win, d=1.0 / sample_rate)
    window = np.hanning(win).astype(np.float32)
    previous = None
    for index in range(count):
        if cancelled and index % 256 == 0 and cancelled():
            raise AudioCancelled()
        chunk = samples[index * win:(index + 1) * win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        spectrum = np.abs(np.fft.rfft(chunk * window)) + 1e-9
        power = spectrum * spectrum
        mean_power = float(power.mean()) + 1e-12
        geo_mean = float(np.exp(np.log(power + 1e-12).mean()))
        flatness[index] = max(0.0, min(1.0, geo_mean / mean_power))
        total = float(power.sum()) + 1e-12
        centroid[index] = float((frequencies * power).sum() / total)
        if previous is not None:
            flux[index] = float(np.maximum(0.0, spectrum - previous).sum() / (spectrum.sum() + 1e-12))
        previous = spectrum
    return flatness, centroid, flux


def analyze_samples(samples: Sequence[float], sample_rate: int = SAMPLE_RATE,
                    cancelled: Callable[[], bool] | None = None,
                    progress: Callable[[float], None] | None = None) -> dict:
    """Analyse mono PCM samples and return time-binned features.

    ``samples`` may be a NumPy array of float values in [-1, 1] (or int16,
    which is converted automatically).  The result contains NumPy arrays; use
    :func:`public_summary` before writing it to JSON.
    """
    data = np.asarray(samples)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype.kind in ("i", "u"):
        data = data.astype(np.float32) / 32768.0
    else:
        data = data.astype(np.float32)
    if data.size < int(sample_rate * 0.5):
        raise AudioAnalysisError("Слишком короткая аудиодорожка для анализа.")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    data = np.clip(data, -1.0, 1.0)

    sub_len = max(1, int(sample_rate * SUB_SECONDS))
    sub_count = data.size // sub_len
    frames = data[:sub_count * sub_len].reshape(sub_count, sub_len)
    rms_sub = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    signs = np.signbit(frames)
    zcr_sub = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    per_bin = max(1, int(round(BIN_SECONDS / SUB_SECONDS)))
    bin_count = sub_count // per_bin
    if bin_count == 0:
        raise AudioAnalysisError("Слишком короткая аудиодорожка для анализа.")
    rms = rms_sub[:bin_count * per_bin].reshape(bin_count, per_bin).mean(axis=1)
    zcr = zcr_sub[:bin_count * per_bin].reshape(bin_count, per_bin).mean(axis=1)

    flatness, centroid, flux = _spectral_features(data, sample_rate, cancelled)
    if len(flatness) < bin_count:
        flatness = np.pad(flatness, (0, bin_count - len(flatness)))
        centroid = np.pad(centroid, (0, bin_count - len(centroid)))
        flux = np.pad(flux, (0, bin_count - len(flux)))
    flatness = flatness[:bin_count]
    centroid = centroid[:bin_count]
    flux = flux[:bin_count]

    db = 20.0 * np.log10(rms + 1e-7)
    noise_db = float(np.percentile(db, 20))
    speech_db = float(np.percentile(db, 90))
    if speech_db - noise_db < 2.0:
        level = np.zeros(bin_count, dtype=np.float32)
    else:
        level = np.clip((db - noise_db) / (speech_db - noise_db), 0.0, 1.0).astype(np.float32)

    # A finer 50 ms envelope is used only for rhythm detection (laughter).
    sub_db = 20.0 * np.log10(rms_sub + 1e-7)
    if speech_db - noise_db < 2.0:
        sub_level = np.zeros(sub_count, dtype=np.float32)
    else:
        sub_level = np.clip((sub_db - noise_db) / (speech_db - noise_db), 0.0, 1.0).astype(np.float32)

    # A short smoothing pass removes single-bin flicker without hiding pauses.
    if bin_count >= 3:
        level_smooth = np.convolve(level, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
    else:
        level_smooth = level

    # Applause: broadband, high zero-crossing noise.  Require a sustained run.
    applause_core = (level_smooth > 0.38) & (zcr > 0.12) & (flatness > 0.26)
    if bin_count >= 3:
        support = np.convolve(applause_core.astype(np.float32), np.ones(3, dtype=np.float32), mode="same")
        applause_mask = support >= 2
    else:
        applause_mask = applause_core
    applause_mask = np.array([bool(v) for v in applause_mask])

    # Laughter: repeated short energy bursts with speech-like zero crossings.
    core = ((level_smooth > 0.48) & (zcr > 0.055) & (zcr < 0.24)
            & (flatness > 0.008) & (flatness < 0.32)
            & (centroid > 260) & (centroid < 3200))
    # Count rising edges in the fine 50 ms envelope.  Continuous speech has
    # one or two edges per sentence; laughter has several per second.
    above = sub_level > 0.55
    rising = np.flatnonzero(np.diff(above.astype(np.int8)) == 1) + 1
    laugh_mask = np.zeros(bin_count, dtype=bool)
    if core.any() and len(rising) >= 3:
        for index in range(bin_count):
            if not core[index]:
                continue
            # ±3.5 s around this half-second bin.
            left_sub = max(0, int((index - 3) * per_bin))
            right_sub = min(sub_count, int((index + 4) * per_bin))
            local_edges = np.count_nonzero((rising >= left_sub) & (rising < right_sub))
            if local_edges >= 4:
                laugh_mask[index] = True
    # Close tiny holes and require at least one second.
    if bin_count >= 3:
        support = np.convolve(laugh_mask.astype(np.float32), np.ones(3, dtype=np.float32), mode="same")
        laugh_mask = support >= 2

    laugh_intervals = _intervals(laugh_mask, minimum_bins=2, gap_bins=1)
    applause_intervals = _intervals(applause_mask, minimum_bins=2, gap_bins=1)

    if cancelled and cancelled():
        raise AudioCancelled()
    if progress:
        progress(1.0)

    result = {
        "sample_rate": sample_rate,
        "bin_seconds": BIN_SECONDS,
        "bins": bin_count,
        "duration": round(bin_count * BIN_SECONDS, 2),
        "rms_db": db.astype(np.float32),
        "level": level_smooth.astype(np.float32),
        "sub_level": sub_level.astype(np.float32),
        "zcr": zcr.astype(np.float32),
        "flatness": flatness.astype(np.float32),
        "centroid": centroid.astype(np.float32),
        "flux": flux.astype(np.float32),
        "laugh_intervals": laugh_intervals,
        "applause_intervals": applause_intervals,
        "noise_db": round(noise_db, 2),
        "speech_db": round(speech_db, 2),
    }
    return result


def analyze_video(video_path: os.PathLike | str, ffmpeg: str,
                  cancelled: Callable[[], bool] | None = None,
                  progress: Callable[[float], None] | None = None,
                  temp_dir: os.PathLike | str | None = None) -> dict:
    """Decode and analyse a video's first audio stream.

    The temporary WAV/log files are created in a private directory and are
    always removed, including on failure or cancellation.
    """
    if not ffmpeg:
        raise AudioAnalysisError("FFmpeg не найден; аудиоанализ пропущен.")
    with tempfile.TemporaryDirectory(prefix="clipforge_audio_", dir=str(temp_dir) if temp_dir else None) as tmp:
        wav_path = Path(tmp) / "audio.wav"
        extract_audio_wav(video_path, ffmpeg, wav_path, cancelled)
        if progress:
            progress(0.08)
        data = _read_wav(wav_path)
        # Keep progress visible even though decoding is already complete.
        if progress:
            progress(0.15)
        result = analyze_samples(data, SAMPLE_RATE, cancelled, progress=progress)
        result["source"] = str(Path(video_path).name)
        return result


def _overlap_seconds(intervals: Sequence[dict], start: float, end: float) -> float:
    total = 0.0
    for item in intervals or []:
        left = max(float(start), float(item.get("start", 0.0)))
        right = min(float(end), float(item.get("end", 0.0)))
        if right > left:
            total += right - left
    return total


def candidate_audio_bonus(analysis: dict | None, start: float, end: float) -> tuple[float, str, dict]:
    """Return (score bonus, human reason, metrics) for a candidate window."""
    metrics = {
        "audio_score": 0.0,
        "audio_reason": "",
        "laugh_seconds": 0.0,
        "applause_seconds": 0.0,
    }
    if not analysis:
        return 0.0, "", metrics
    level = analysis.get("level")
    if level is None or len(level) < 3:
        return 0.0, "", metrics
    seconds = max(0.05, float(end) - float(start))
    bin_seconds = float(analysis.get("bin_seconds", BIN_SECONDS))
    first = max(0, int(math.floor(float(start) / bin_seconds)))
    last = min(len(level), int(math.ceil(float(end) / bin_seconds)))
    segment = np.asarray(level[first:last], dtype=np.float32)
    if segment.size < 2:
        return 0.0, "", metrics
    values = segment * 100.0
    loudness = float(values.mean())
    peak = float(values.max())
    dynamic = float(np.percentile(values, 90) - np.percentile(values, 20))

    bonus = 0.0
    reasons: list[str] = []

    if dynamic >= 18.0:
        bonus += min(1.0, 0.35 + dynamic / 80.0)
        reasons.append("перепады громкости")
    if loudness >= 52.0:
        bonus += 0.25
        reasons.append("уверенная громкость речи")

    # Pauses inside the candidate (ignore the first/last 10% so sentence
    # boundaries do not count as dramatic pauses).
    inner_start = int(segment.size * 0.10)
    inner_end = max(inner_start + 1, int(segment.size * 0.90))
    quiet = segment[inner_start:inner_end] < 0.13
    pause_runs = [r for r in _runs(quiet, minimum=1, gap=0) if r[1] - r[0] >= 1]
    if pause_runs:
        bonus += min(0.75, 0.22 * len(pause_runs))
        reasons.append("выразительные паузы")

    # A loud burst near the opening is a classic hook.
    if peak >= 82.0 and int(np.argmax(segment)) <= max(2, int(segment.size * 0.30)):
        bonus += 0.35
        reasons.append("громкий старт")

    laugh_seconds = _overlap_seconds(analysis.get("laugh_intervals", []), start, end)
    applause_seconds = _overlap_seconds(analysis.get("applause_intervals", []), start, end)
    metrics["laugh_seconds"] = round(laugh_seconds, 2)
    metrics["applause_seconds"] = round(applause_seconds, 2)
    if laugh_seconds >= max(0.7, seconds * 0.05):
        bonus += 2.1
        reasons.append("возможный смех")
    if applause_seconds >= max(0.9, seconds * 0.06):
        bonus += 1.8
        reasons.append("возможные аплодисменты")

    bonus = round(min(4.2, max(0.0, bonus)), 2)
    metrics["audio_score"] = bonus
    metrics["audio_reason"] = ", ".join(reasons)
    return bonus, metrics["audio_reason"], metrics


def public_summary(analysis: dict | None) -> dict:
    """Small JSON-safe summary for report.json and the UI log."""
    if not analysis:
        return {}
    return {
        "duration": analysis.get("duration", 0),
        "laugh_events": len(analysis.get("laugh_intervals", [])),
        "applause_events": len(analysis.get("applause_intervals", [])),
        "noise_db": analysis.get("noise_db"),
        "speech_db": analysis.get("speech_db"),
        "laugh_intervals": analysis.get("laugh_intervals", [])[:12],
        "applause_intervals": analysis.get("applause_intervals", [])[:12],
    }


def describe_analysis(analysis: dict) -> str:
    summary = public_summary(analysis)
    return (f"аудио: {summary.get('duration', 0):.0f} с, "
            f"смех: {summary.get('laugh_events', 0)} фрагм., "
            f"аплодисменты: {summary.get('applause_events', 0)} фрагм.")
