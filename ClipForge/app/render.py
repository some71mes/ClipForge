"""Vertical video rendering, banner insertion and final FFmpeg export of one clip."""
from __future__ import annotations

import math
from clipforge_banner import BANNER_PLAYBACK_SPEED, overlay_banner
from clipforge_core import CAM_H, DEFAULT_CAPTION_STYLE, MAIN_ASPECT, OUT_H, OUT_W, build_ass, caption_fontsdir, compose_webcam_frame, find_main_crop_box, fit_with_blur
from app.common import Cancelled
from app.config import CPU_THREADS
from app.faces import (choose_active_webcam, detect_face_centers,
                       make_face_detector, make_yunet_face_detector)
from app.ffmpeg_tools import run_ffmpeg


def render_video_crop(input_path, start, end, silent_path, log, report=None, cancelled=None,
                      webcam_boxes=None, main_box=None, bottom_mode="fill",
                      main_zoom=1.0, main_dx=0.0, main_dy=0.0,
                      cam_zoom=1.0, cam_dx=0.0, cam_dy=0.0,
                      banner=None, banner_insertions=None, webcam_position="bottom", webcam_layout=None):
    import cv2
    report = report or (lambda f: None)
    cancelled = cancelled or (lambda: False)
    cv2.setNumThreads(CPU_THREADS)
    cap = cv2.VideoCapture(str(input_path))
    fps = 30.0
    W = OUT_W
    H = OUT_H
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(src_fps) or src_fps < 1 or src_fps > 240:
        src_fps = 30.0
    if src_w < 2 or src_h < 2:
        cap.release()
        raise RuntimeError("Не удалось прочитать размеры видеокадра.")
    main_count = max(1, int(round((end - start) * fps)))
    insertions = sorted(banner_insertions or [], key=lambda item: item["source_time"])
    if banner is None:
        insertions = []
    total_frames = main_count + sum(max(0, int(item["frames"])) for item in insertions)
    source_index = -1
    source_frame = None
    frames_written = 0
    main_written = 0
    insertion_index = 0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(silent_path), fourcc, fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Не удалось создать временное видео. Проверьте свободное место и права на папку.")
    cam_mode = bool(webcam_boxes)
    detector = None
    last_center = None
    smooth = None
    face_mode = False
    webcam_layout = str(webcam_layout or webcam_position or "bottom").lower()
    webcam_detector = None
    active_camera_index = 0
    last_camera_detection = -999
    if cam_mode and webcam_layout == "switching":
        webcam_detector = make_yunet_face_detector(log)
        if webcam_detector is None:
            cap.release(); writer.release()
            raise RuntimeError(
                "Для режима «Меняющиеся веб-камеры» нужна нейросеть YuNet. "
                "Откройте настройки раскладки камер и установите детектор лиц."
            )
    if not cam_mode:
        detector = make_face_detector(log)
    if cam_mode:
        if main_box is None:
            main_box = find_main_crop_box(src_w, src_h, webcam_boxes, MAIN_ASPECT)
    try:
        for idx in range(main_count):
            if idx % 10 == 0:
                if cancelled():
                    raise Cancelled()
                report(frames_written / float(max(1, total_frames)))
            wanted_index = int(round(idx * src_fps / fps))
            read_failed = False
            while source_index < wanted_index:
                if source_index + 1 < wanted_index:
                    ok = cap.grab()
                    if not ok:
                        read_failed = True
                        break
                else:
                    ok, next_frame = cap.read()
                    if not ok:
                        read_failed = True
                        break
                    source_frame = next_frame
                source_index += 1
            if read_failed or source_frame is None:
                break
            frame = source_frame
            if cam_mode:
                if webcam_layout == "switching" and (idx - last_camera_detection >= 8):
                    previous_camera = active_camera_index
                    active_camera_index, camera_scores = choose_active_webcam(
                        frame, webcam_boxes, webcam_detector, active_camera_index,
                    )
                    last_camera_detection = idx
                    if (active_camera_index != previous_camera
                            and camera_scores and camera_scores[active_camera_index][0] > 0):
                        log(f"Нейросеть YuNet переключила веб-камеру: {previous_camera + 1} → {active_camera_index + 1}.")
                out = compose_webcam_frame(
                    frame, main_box, webcam_boxes, bottom_mode,
                    main_zoom=main_zoom, main_dx=main_dx, main_dy=main_dy,
                    cam_zoom=cam_zoom, cam_dx=cam_dx, cam_dy=cam_dy,
                    webcam_position=webcam_position, webcam_layout=webcam_layout,
                    active_camera_index=active_camera_index,
                )
            else:
                if idx % 5 == 0:
                    faces = detect_face_centers(frame, detector)
                    face_mode = len(faces) == 1
                    if face_mode:
                        last_center = (faces[0][0], faces[0][1])
                    else:
                        last_center = None
                if face_mode and last_center:
                    cx, cy = last_center
                    target_ratio = W / H
                    crop_h = src_h
                    crop_w = int(crop_h * target_ratio)
                    if crop_w > src_w:
                        crop_w = src_w
                        crop_h = int(crop_w / target_ratio)
                    desired_y = int(cy - crop_h * .40)
                    x1 = max(0, min(src_w - crop_w, int(cx - crop_w / 2)))
                    y1 = max(0, min(src_h - crop_h, desired_y))
                    if smooth is None:
                        smooth = [x1, y1]
                    smooth = [.88 * s + .12 * t for s, t in zip(smooth, [x1, y1])]
                    x1, y1 = map(int, smooth)
                    crop = frame[y1:y1 + crop_h, x1:x1 + crop_w]
                    out = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA if crop_w > W else cv2.INTER_CUBIC)
                else:
                    out = fit_with_blur(frame, W, H)

            source_time = start + idx / float(fps)
            while (insertion_index < len(insertions)
                   and (insertions[insertion_index]["source_time"] <= source_time + 0.5 / float(fps)
                        or idx == main_count - 1)):
                insertion = insertions[insertion_index]
                insertion_index += 1
                frozen = out.copy()
                speed = max(1.0, min(1.1, float(insertion.get("speed", BANNER_PLAYBACK_SPEED))))
                for banner_frame in range(int(insertion["frames"])):
                    if banner_frame % 10 == 0:
                        if cancelled():
                            raise Cancelled()
                        report(frames_written / float(max(1, total_frames)))
                    still = frozen.copy()
                    elapsed = (float(insertion["banner_offset"])
                               + banner_frame * speed / float(fps))
                    overlay_banner(still, banner, elapsed)
                    writer.write(still)
                    frames_written += 1
            writer.write(out)
            frames_written += 1
            main_written += 1
    finally:
        cap.release(); writer.release()
    if main_written == 0:
        raise RuntimeError("Не удалось прочитать кадры исходного видео в выбранном фрагменте.")
    if main_written < main_count * 0.95:
        raise RuntimeError("Не удалось прочитать весь выбранный фрагмент. Проверьте целостность исходного видео.")
    if frames_written != total_frames:
        raise RuntimeError(
            f"Не удалось собрать полный таймлайн: записано {frames_written} из {total_frames} кадров."
        )
    report(1.0)


def _ass_filter_path(path):
    value = str(path).replace("\\", "/").replace(":", "\\:")
    return value.replace("'", "\\'")


def _ass_filter(ass_path, style):
    """``ass=`` filter text; adds fontsdir when a font from assets/fonts is used."""
    text = "ass='" + _ass_filter_path(ass_path) + "'"
    fonts = caption_fontsdir(style)
    if fonts:
        text += ":fontsdir='" + _ass_filter_path(fonts) + "'"
    return text


def _captions_for_output(words, clip_start, clip_end, insertions):
    """Shift subtitle times around banner pauses and keep them off the banner."""
    if not insertions:
        return list(words)
    clip_duration = max(0.01, float(clip_end) - float(clip_start))
    points = [(float(item["local_source_time"]), float(item["output_duration"]))
              for item in insertions]
    adjusted = []
    for word in words:
        start = max(0.0, min(clip_duration, float(word.get("start", 0.0)) - float(clip_start)))
        end = max(0.0, min(clip_duration, float(word.get("end", start)) - float(clip_start)))
        if end <= 0 or start >= clip_duration:
            continue
        crossing = next((point for point, _ in points if start + 1e-6 < point < end - 1e-6), None)
        if crossing is not None:
            end = crossing
        if end - start < 0.02:
            continue
        shift_start = sum(delay for point, delay in points if point <= start + 1e-6)
        shift_end = sum(delay for point, delay in points if point < end - 1e-6)
        item = dict(word)
        # Keep millisecond/sub-millisecond word timing when banner pauses are
        # inserted; ASS itself is emitted at centisecond precision.
        item["start"] = round(start + shift_start, 6)
        item["end"] = round(end + shift_end, 6)
        # Segment number = how many banner pauses precede this word.  Captions
        # never span two segments, so no phrase stays on screen over a banner.
        item["seg"] = sum(1 for point, _ in points if point <= start + 1e-6)
        adjusted.append(item)
    return adjusted


def _audio_event_timeline(clip_start, clip_end, insertions):
    """Return alternating main-audio and banner-audio events in output order."""
    events = []
    cursor = float(clip_start)
    for insertion in insertions:
        point = float(insertion["source_time"])
        if point > cursor + 1e-6:
            events.append({"kind": "main", "start": cursor, "end": point})
        events.append({"kind": "banner", "insertion": insertion})
        cursor = point
    if float(clip_end) > cursor + 1e-6:
        events.append({"kind": "main", "start": cursor, "end": float(clip_end)})
    return events


def _build_insert_audio_filter(clip_start, clip_end, insertions, banner_has_audio):
    """Build a filter_complex audio graph that pauses main audio for banners."""
    events = _audio_event_timeline(clip_start, clip_end, insertions)
    main_events = [event for event in events if event["kind"] == "main"]
    banner_events = [event for event in events if event["kind"] == "banner"]
    lines = []
    labels = []

    main_splits = max(1, len(main_events))
    split_labels = "".join(f"[src{i}]" for i in range(main_splits))
    lines.append(
        "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"asplit={main_splits}{split_labels}"
    )
    for index, event in enumerate(main_events):
        start = float(event["start"]) - float(clip_start)
        end = float(event["end"]) - float(clip_start)
        duration = max(0.01, end - start)
        lines.append(
            f"[src{index}]atrim=start={start:.6f}:end={end:.6f},"
            "asetpts=PTS-STARTPTS,apad,"
            f"atrim=0:{duration:.6f},asetpts=PTS-STARTPTS[main{index}]"
        )

    if banner_events and banner_has_audio:
        banner_splits = len(banner_events)
        banner_labels = "".join(f"[ban{i}]" for i in range(banner_splits))
        lines.append(
            "[2:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"asplit={banner_splits}{banner_labels}"
        )

    for index, event in enumerate(events):
        insertion = event.get("insertion")
        if event["kind"] == "main":
            labels.append(f"[main{len([x for x in labels if x.startswith('[main')])}]")
            continue
        if insertion is None:
            continue
        offset = float(insertion["banner_offset"])
        play_seconds = float(insertion["play_seconds"])
        output_duration = float(insertion["output_duration"])
        speed = max(1.0, min(1.1, float(insertion.get("speed", BANNER_PLAYBACK_SPEED))))
        label = f"[banner{index}]"
        if banner_has_audio:
            banner_input_index = len([x for x in labels if x.startswith('[banner')])
            lines.append(
                f"[ban{banner_input_index}]"
                f"atrim=start={offset:.6f}:end={offset + play_seconds:.6f},"
                f"asetpts=PTS-STARTPTS,atempo={speed:.6f},apad,"
                f"atrim=0:{output_duration:.6f},asetpts=PTS-STARTPTS{label}"
            )
        else:
            lines.append(
                "anullsrc=channel_layout=stereo:sample_rate=48000,"
                f"atrim=0:{output_duration:.6f},asetpts=PTS-STARTPTS{label}"
            )
        labels.append(label)

    concat_inputs = "".join(labels)
    # apad is bounded by whole_dur: an unbounded apad keeps generating silence
    # faster than the video is encoded and can exhaust memory in newer FFmpeg.
    total_seconds = (float(clip_end) - float(clip_start)
                     + sum(float(item["output_duration"]) for item in insertions))
    lines.append(
        f"{concat_inputs}concat=n={len(labels)}:v=0:a=1,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11,apad=whole_dur={total_seconds:.6f}[aud]"
    )
    return ";".join(lines)


def export_clip(source, clip, out_path, idx, workdir, log, report=None, cancelled=None,
                webcam_boxes=None, main_box=None, bottom_mode="fill", subtitle_style=DEFAULT_CAPTION_STYLE,
                main_zoom=1.0, main_dx=0.0, main_dy=0.0, cam_zoom=1.0, cam_dx=0.0, cam_dy=0.0,
                banner=None, banner_insertions=None, banner_has_audio=False,
                webcam_position="bottom", webcam_layout=None):
    report = report or (lambda f: None)
    cancelled = cancelled or (lambda: False)
    start, end = clip["start"], clip["end"]
    insertions = list(banner_insertions or [])
    if banner is None:
        insertions = []
    main_frames = max(1, int(round((end - start) * 30.0)))
    output_duration = main_frames / 30.0 + sum(float(item["output_duration"]) for item in insertions)
    silent = workdir / f"silent_{idx:02d}.mp4"
    ass = workdir / f"subs_{idx:02d}.ass"
    render_video_crop(
        source, start, end, silent, log,
        lambda f: report(f * 0.6), cancelled,
        webcam_boxes=webcam_boxes, main_box=main_box, bottom_mode=bottom_mode,
        main_zoom=main_zoom, main_dx=main_dx, main_dy=main_dy,
        cam_zoom=cam_zoom, cam_dx=cam_dx, cam_dy=cam_dy,
        banner=banner, banner_insertions=insertions,
        webcam_position=webcam_position, webcam_layout=webcam_layout,
    )
    layout = str(webcam_layout or webcam_position or "bottom").lower()
    if not webcam_boxes or layout == "top":
        reserved_bottom = 0
    elif layout == "top_bottom":
        reserved_bottom = CAM_H // 2
    else:
        reserved_bottom = CAM_H
    if insertions:
        caption_words = _captions_for_output(clip["words"], start, end, insertions)
        build_ass(
            caption_words, 0.0, output_duration, ass, style=subtitle_style,
            reserved_bottom=reserved_bottom,
        )
    else:
        build_ass(
            clip["words"], start, end, ass, style=subtitle_style,
            reserved_bottom=reserved_bottom,
        )

    vf = _ass_filter(ass, subtitle_style)
    common_tail = [
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-threads", CPU_THREADS,
        "-r", "30", "-s", "1080x1920", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart", out_path,
    ]
    if insertions:
        audio_filter = _build_insert_audio_filter(start, end, insertions, bool(banner_has_audio))
        filter_complex = f"[0:v]{vf}[vout];{audio_filter}"
        cmd = ["-i", silent, "-ss", start, "-t", end - start, "-i", source]
        if banner_has_audio:
            cmd += ["-i", str(banner.path)]
        cmd += [
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", "[aud]",
        ] + common_tail
        finish_seconds = output_duration
    else:
        duration = end - start
        cmd = [
            "-i", silent, "-ss", start, "-i", source, "-t", duration,
            "-map", "0:v:0", "-map", "1:a:0?", "-vf", vf,
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        ] + common_tail
        finish_seconds = duration
    run_ffmpeg(cmd, finish_seconds, lambda f: report(0.6 + 0.4 * f), cancelled)
    silent.unlink(missing_ok=True); ass.unlink(missing_ok=True)
