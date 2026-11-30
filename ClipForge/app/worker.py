"""Background QThread running the full video -> clips pipeline."""
from __future__ import annotations

import os, json, shutil, traceback, csv
from concurrent.futures import ThreadPoolExecutor
from PySide6.QtCore import QThread, Signal
from clipforge_audio import AudioCancelled, analyze_video, describe_analysis, public_summary
from clipforge_banner import BANNER_MIN_AREA_RATIO, BANNER_PLAYBACK_SPEED, BannerError, banner_insertions_for_clip, banner_trigger_times_for_clip, format_trigger_list, prepare_banner_video
from clipforge_core import AGGRESSION_PRESETS, DEFAULT_CAPTION_STYLE, MAIN_ASPECT, caption_font_description, find_main_crop_box, normalized_regions_to_pixels, rect_intersection, webcam_crop_box
from pathlib import Path
from app.analysis import make_candidates, select_non_overlapping, sentence_units
from app.camera_layout import validate_webcam_layout
from app.common import Cancelled, fmt_hms, fmt_time
from app.config import CPU_THREADS, CPU_TOTAL, WHISPER_BEAM
from app.faces import find_webcam_face, yunet_model_installed
from app.ffmpeg_tools import check_tools, has_audio_stream, probe_video
from app.render import export_clip
from app.whisper_setup import check_pyav_compatibility, cuda_status, model_directory, model_files_present
from app.vision import analyze_frames, describe_keyframes


class Worker(QThread):
    progress = Signal(int)      # tenths of a percent: 0..1000
    stage = Signal(str)
    message = Signal(str)
    done = Signal(str)
    failed = Signal(str)
    stopped = Signal()
    clip_ready = Signal(dict)

    def __init__(self, source, output, options):
        super().__init__()
        self.source = Path(source)
        self.output = Path(output)
        self.options = dict(options or {})

    def log(self, s):
        self.message.emit(s)

    def pct(self, p):
        self.progress.emit(int(max(0.0, min(100.0, p)) * 10))

    def cancelled(self):
        return self.isInterruptionRequested()

    def run(self):
        workdir = None
        banner_video = None
        try:
            options = self.options
            self.stage.emit("Проверка видео…")
            check_tools()
            pyav_version = check_pyav_compatibility()
            self.log(f"PyAV {pyav_version}: версия совместима с faster-whisper.")
            self.log(f"Нагрузка на процессор ограничена: {CPU_THREADS} из {CPU_TOTAL} потоков.")
            duration, w, h = probe_video(self.source)
            self.log(f"Видео: {w}×{h}, длительность {fmt_time(duration)}")
            self.output.mkdir(parents=True, exist_ok=True)
            banner_path_text = str(options.get("banner_path", "") or "").strip()
            if not banner_path_text:
                raise RuntimeError(
                    "Не выбрано видео баннера. Откройте вкладку «Баннер» в разделе «Создать клипы» "
                    "и выберите ролик перед запуском."
                )
            banner_file = Path(banner_path_text).expanduser()
            if not banner_file.is_file():
                raise RuntimeError(
                    "Видео баннера не найдено:\n"
                    f"{banner_file}\n\n"
                    "Выберите существующий видеофайл во вкладке «Баннер»."
                )
            self.stage.emit("Подготовка видео баннера…")
            try:
                banner_video = prepare_banner_video(banner_file)
            except BannerError as banner_error:
                raise RuntimeError(f"Баннер не подготовлен:\n{banner_error}") from banner_error
            try:
                banner_has_audio = has_audio_stream(banner_file)
            except Exception as audio_probe_error:
                banner_has_audio = False
                self.log(f"Не удалось проверить звук баннера: {audio_probe_error}. Баннер будет без звука.")
            self.log(
                f"Баннер: {banner_file.name}, {banner_video.target_width}×{banner_video.target_height} px "
                f"({banner_video.area_ratio * 100:.1f}% площади кадра), "
                f"длительность {banner_video.duration:.2f} с, fps {banner_video.fps:.2f}. "
                f"Скорость {BANNER_PLAYBACK_SPEED:.2f}x, звук: {'есть' if banner_has_audio else 'нет'}."
            )
            if banner_video.area_ratio < BANNER_MIN_AREA_RATIO:
                self.log("Внимание: из-за очень широкого формата баннер занимает меньше 25% "
                         "площади при сохранении пропорций.")
            self.log(
                "Баннеры: по одному в середине каждой минуты каждого клипа "
                "(клип до 1:10 — один баннер ровно посередине; неполная последняя минута "
                "длиннее 10 с — ещё один посередине остатка)."
            )
            if options.get("subtitle_style", DEFAULT_CAPTION_STYLE) == "TikTok":
                font_name = caption_font_description("TikTok")
                self.log(f"Субтитры TikTok: шрифт «{font_name}». Для максимально точного вида положите "
                         "Montserrat-ExtraBold.ttf в папку assets/fonts.")
            self.pct(1)

            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise RuntimeError("Не установлен faster-whisper. Запустите install.bat и дождитесь завершения установки.")
            local_model = model_directory(str(options.get("model", "small")))
            if not model_files_present(local_model):
                raise RuntimeError(
                    f"Локальная модель Whisper '{options.get('model', 'small')}' не найдена или повреждена. "
                    "Для модели small запустите install.bat при подключённом интернете. "
                    "Программа не будет скачивать модель во время обработки видео."
                )

            gpu_requested = bool(options.get("use_gpu"))
            gpu_available, gpu_detail = cuda_status()
            device, compute = "cpu", "int8"
            whisper = None
            if gpu_requested and gpu_available:
                self.stage.emit("Загрузка модели Whisper на GPU…")
                self.pct(1.5)
                self.log(f"CUDA: {gpu_detail}. Пробую GPU (float16)…")
                try:
                    whisper = WhisperModel(str(local_model), device="cuda", compute_type="float16", num_workers=1)
                    device, compute = "cuda", "float16"
                except Exception as gpu_error:
                    self.log(f"GPU не удалось запустить ({gpu_error}). Автоматически перехожу на CPU int8.")
                    whisper = None
            elif gpu_requested:
                self.log(f"GPU запрошен, но {gpu_detail}. Использую CPU int8.")
            if whisper is None:
                self.stage.emit("Загрузка модели Whisper…")
                self.pct(1.5)
                self.log(f"Загрузка Whisper '{options.get('model', 'small')}' с локального диска (CPU, int8, {CPU_THREADS} потоков)…")
                whisper = WhisperModel(str(local_model), device="cpu", compute_type="int8", cpu_threads=CPU_THREADS, num_workers=1)
            if self.cancelled():
                raise Cancelled()
            self.pct(4)
            self.log(f"Модель Whisper загружена ({device.upper()}, {compute}); начинаю распознавание.")

            language = options.get("language", "Автоопределение")
            lang = None if language == "Автоопределение" else ("ru" if language == "Русский" else "en")
            self.stage.emit("Распознавание речи…")

            def transcribe_rows(model):
                segments, inf = model.transcribe(
                    str(self.source), language=lang, word_timestamps=True, vad_filter=True,
                    beam_size=WHISPER_BEAM, condition_on_previous_text=False,
                )
                rows = []
                for s in segments:
                    if self.cancelled():
                        raise Cancelled()
                    rows.append({
                        "start": s.start, "end": s.end, "text": s.text,
                        "words": [{"word": x.word, "start": x.start, "end": x.end}
                                  for x in (s.words or [])],
                    })
                    frac = min(1.0, s.end / max(1.0, duration))
                    self.pct(4 + 22 * frac)
                    self.stage.emit(f"Распознавание речи: {fmt_hms(s.end)} из {fmt_hms(duration)}")
                return rows, inf

            try:
                data, info = transcribe_rows(whisper)
            except Cancelled:
                raise
            except Exception as gpu_run_error:
                if device != "cuda":
                    raise
                self.log(f"Ошибка GPU во время распознавания ({gpu_run_error}). "
                         "Повторяю на CPU int8.")
                self.stage.emit("Повторное распознавание на CPU…")
                self.pct(4)
                whisper = WhisperModel(str(local_model), device="cpu", compute_type="int8",
                                       cpu_threads=CPU_THREADS, num_workers=1)
                device, compute = "cpu", "int8"
                data, info = transcribe_rows(whisper)
            self.log(f"Whisper работает в режиме: {device.upper()}, {compute}.")
            if data:
                self.log(f"Распознан язык: {info.language}. Подготавливаю общую шкалу событий…")
                units = sentence_units(data)
            else:
                self.log("Речь не распознана. Продолжаю по визуальным событиям и звуковым реакциям, если они обнаружатся.")
                units = []
            self.pct(27)

            # Video and audio streams are analysed concurrently, then their event
            # timestamps are fused into one candidate-scoring pass.
            audio = None
            visual = None
            ffmpeg, _ = check_tools()
            class VisionProgress:
                def check(inner_self):
                    if self.cancelled():
                        raise Cancelled()
                def progress(inner_self, value, message=None):
                    self.pct(27 + 2.5 * max(0.0, min(100.0, float(value))) / 100.0)
                    if message:
                        self.stage.emit(str(message))
                def message(inner_self, message):
                    self.stage.emit(str(message))
                def log(inner_self, message, level="info"):
                    self.log(str(message))
            vision_ctx = VisionProgress()
            webcam_regions = options.get("webcam_regions") or [] if options.get("webcam") else []
            detected_webcam_face = None
            if options.get("webcam") and not webcam_regions:
                self.stage.emit("Поиск области веб-камеры для отдельного анализа…")
                try:
                    detected_webcam_face = find_webcam_face(self.source, duration, w, h, self.log, self.cancelled)
                    if detected_webcam_face is not None:
                        wx, wy, ww, wh = webcam_crop_box(detected_webcam_face, w, h)
                        webcam_regions = [[wx / float(w), wy / float(h), ww / float(w), wh / float(h)]]
                        self.log("Область веб-камеры определена автоматически и будет анализироваться отдельно.")
                    else:
                        self.log("Автоматически определить веб-камеру не удалось; анализирую полный кадр. Укажите область вручную для отдельного анализа камеры.")
                except Cancelled:
                    raise
                except Exception as webcam_error:
                    self.log(f"Автоопределение веб-камеры пропущено: {webcam_error}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                vision_future = pool.submit(
                    analyze_frames, self.source, duration, vision_ctx,
                    interval=2.0, webcam_regions=webcam_regions,
                ) if options.get("analyze_video", True) else None
                audio_future = pool.submit(
                    analyze_video, self.source, ffmpeg, self.cancelled,
                    progress=lambda f: self.pct(29.5 + 2.5 * f), temp_dir=str(self.output),
                ) if options.get("analyze_audio", True) else None
                if vision_future is not None:
                    try:
                        visual = vision_future.result()
                        selected_vision = str(options.get("vision_model") or "heuristics")
                        if selected_vision != "heuristics":
                            from app.vision_models import VISION_MODELS, vision_model_installed
                            if selected_vision not in VISION_MODELS or not vision_model_installed(selected_vision):
                                raise RuntimeError("Выбранная локальная Vision-модель не установлена или повреждена.")
                            self.stage.emit("Дополнительный локальный анализ кадров Vision-моделью…")
                            descriptions = describe_keyframes(
                                self.source, visual, vision_ctx, selected_vision,
                            )
                            for item in descriptions:
                                visual.setdefault("events", []).append({
                                    "kind": "vlm", "t": float(item.get("t", 0)),
                                    "score": float(item.get("interesting", 0)),
                                    "description": item.get("description", ""),
                                    "tags": item.get("tags", []),
                                })
                            self.log(f"Vision-модель обработала кадров: {len(descriptions)}.")
                        event_count = len(visual.get("events") or [])
                        self.log(f"Видеоанализ завершён: кадров {len(visual.get('frames') or [])}, визуальных событий {event_count}; областей веб-камеры отдельно: {visual.get('webcam_regions_analyzed', 0)}.")
                    except Cancelled:
                        raise
                    except Exception as vision_error:
                        self.log(f"Видеоанализ недоступен, аудиоанализ продолжится: {vision_error}")
                if audio_future is not None:
                    try:
                        audio = audio_future.result()
                        self.log(describe_analysis(audio).capitalize())
                    except AudioCancelled:
                        raise Cancelled()
                    except Cancelled:
                        raise
                    except Exception as audio_error:
                        audio = None
                        self.log(f"Аудиоанализ недоступен, видеоанализ продолжится: {audio_error}")
            self.pct(32)

            aggression = options.get("aggressiveness", "Баланс")
            preset = AGGRESSION_PRESETS.get(aggression, AGGRESSION_PRESETS["Баланс"])
            self.stage.emit("Поиск лучших моментов…")
            candidates = make_candidates(units, preset["min_len"], preset["max_len"],
                                          audio=audio, visual=visual, duration=duration)
            if not candidates:
                raise RuntimeError(
                    f"Не найдено интересных фрагментов длиной {preset['min_len']}–{preset['max_len']} секунд. "
                    "Проверьте качество видео и звука или выберите режим «Больше клипов»."
                )
            chosen = select_non_overlapping(candidates, int(options.get("max_clips", 10)))
            self.log(f"Кандидатов: {len(candidates)}. Режим нарезки: «{aggression}». Выбрано клипов: {len(chosen)}.")
            self.pct(33)

            webcam_boxes = None
            main_box = None
            if options.get("webcam"):
                manual_regions = options.get("webcam_regions") or []
                if manual_regions:
                    webcam_boxes = normalized_regions_to_pixels(manual_regions, w, h)
                    self.log(f"Использую сохранённые вручную области веб-камеры: {len(webcam_boxes)}.")
                else:
                    if detected_webcam_face is None:
                        self.log("Веб-камера не найдена автоматически. Клип будет сделан в обычной раскладке. "
                                 "Выберите область веб-камеры вручную для отдельного анализа и раскладки.")
                    else:
                        webcam_boxes = [webcam_crop_box(detected_webcam_face, w, h)]
                        self.log(f"Веб-камера найдена: область {webcam_boxes[0][2]}×{webcam_boxes[0][3]} "
                                 f"в точке ({webcam_boxes[0][0]}, {webcam_boxes[0][1]}).")
                if webcam_boxes:
                    webcam_layout = str(options.get("webcam_layout") or options.get("webcam_position", "bottom")).lower()
                    try:
                        validate_webcam_layout(webcam_layout, len(webcam_boxes))
                    except ValueError as layout_error:
                        raise RuntimeError(str(layout_error) + " Добавьте или исправьте области во вкладке «Видео».") from layout_error
                    if webcam_layout == "switching" and not yunet_model_installed():
                        raise RuntimeError("Для автоматического переключения камер установите нейросеть YuNet во вкладке «Генерация клипов».")

                    main_box = find_main_crop_box(w, h, webcam_boxes, MAIN_ASPECT)
                    self.log(f"Основной кадр обрезан под доступную игровую область: "
                             f"{main_box[2]}×{main_box[3]} в точке ({main_box[0]}, {main_box[1]}).")
                    overlap = sum(rect_intersection(main_box, box) for box in webcam_boxes)
                    if overlap:
                        percent = 100.0 * overlap / max(1, main_box[2] * main_box[3])
                        self.log(f"Внимание: области камер пересекаются с игровым кадром на {percent:.1f}%. "
                                 "Уточните прямоугольники камер, если заметно перекрытие.")
                    slot_count = len(webcam_boxes)
                    layout_descriptions = {
                        "bottom": "веб-камеры внизу, игровые кадры сверху",
                        "top": "веб-камеры сверху, игровое видео снизу",
                        "multi": f"{slot_count} веб-камеры равномерно делят нижнюю треть",
                        "top_bottom": "веб-камеры сверху и снизу, игровое видео посередине",
                        "switching": "нижняя камера автоматически меняется по распознаванию лиц нейросетью YuNet",
                        "two_bottom": "две веб-камеры делят нижнюю треть поровну",
                    }
                    self.log(f"Камер: {slot_count}. Раскладка: {layout_descriptions.get(webcam_layout, layout_descriptions['bottom'])}.")
                    if options.get("manual_layout"):
                        self.log("Ручная раскладка включена: применяю масштаб и позицию из ползунков.")
            self.pct(35)

            workdir = self.output / ".work"
            workdir.mkdir(exist_ok=True)
            report_rows = []
            total_len = sum(c["end"] - c["start"] for c in chosen) or 1.0
            span = 99.5 - 35.0
            done_len = 0.0
            for n, c in enumerate(chosen, 1):
                name = f"clip_{n:02d}.mp4"
                clip_len = c["end"] - c["start"]
                banner_times = banner_trigger_times_for_clip(c["start"], c["end"])
                banner_insertions = banner_insertions_for_clip(
                    c["start"], c["end"], banner_times, banner_video.duration
                )
                output_len = (int(round(clip_len * 30.0)) / 30.0
                              + sum(float(item["output_duration"]) for item in banner_insertions))
                base = 35.0 + span * done_len / total_len
                width = span * clip_len / total_len
                self.log(f"Рендер {name}: {fmt_time(c['start'])} — {fmt_time(c['end'])}")
                if banner_insertions:
                    self.log(
                        f"  Баннер в {name}: {len(banner_insertions)} вставк(и) на "
                        f"{format_trigger_list([t - c['start'] for t in banner_times])} клипа, "
                        f"итоговая длительность {fmt_time(output_len)}."
                    )
                else:
                    self.log(f"  Баннер в {name}: точка появления не попадает в этот фрагмент.")
                self.stage.emit(f"Рендер клипа {n} из {len(chosen)}…")

                def clip_progress(f, base=base, width=width, n=n, total=len(chosen)):
                    self.pct(base + width * f)
                    self.stage.emit(f"Рендер клипа {n} из {total}: {int(f * 100)}%")

                export_clip(
                    self.source, c, self.output / name, n, workdir, self.log, clip_progress, self.cancelled,
                    webcam_boxes=webcam_boxes, main_box=main_box,
                    bottom_mode=options.get("bottom_mode", "fill"),
                    subtitle_style=options.get("subtitle_style", DEFAULT_CAPTION_STYLE),
                    main_zoom=options.get("main_zoom", 1.0) if options.get("manual_layout") else 1.0,
                    main_dx=options.get("main_dx", 0.0) if options.get("manual_layout") else 0.0,
                    main_dy=options.get("main_dy", 0.0) if options.get("manual_layout") else 0.0,
                    cam_zoom=options.get("cam_zoom", 1.0) if options.get("manual_layout") else 1.0,
                    cam_dx=options.get("cam_dx", 0.0) if options.get("manual_layout") else 0.0,
                    cam_dy=options.get("cam_dy", 0.0) if options.get("manual_layout") else 0.0,
                    banner=banner_video, banner_insertions=banner_insertions,
                    banner_has_audio=banner_has_audio,
                    webcam_position=options.get("webcam_position", "bottom"),
                    webcam_layout=options.get("webcam_layout"),
                )
                done_len += clip_len
                clip_report = {
                    "file": name, "source_start": fmt_time(c["start"]), "source_end": fmt_time(c["end"]),
                    "duration_seconds": round(c["end"] - c["start"], 2),
                    "output_duration_seconds": round(output_len, 2),
                    "banner_count": len(banner_insertions),
                    "score": c["score"], "reason": c["reason"],
                    "audio_bonus": c.get("audio_bonus", 0.0), "audio_reason": c.get("audio_reason", ""),
                    "visual_bonus": c.get("visual_bonus", 0.0), "visual_reason": c.get("visual_reason", ""),
                    "laugh_seconds": c.get("laugh_seconds", 0.0), "applause_seconds": c.get("applause_seconds", 0.0),
                    "transcript": " ".join(x["text"] for x in c["words"]),
                }
                report_rows.append(clip_report)
                self.clip_ready.emit({"path": str(self.output / name), **clip_report})
                self.pct(35.0 + span * done_len / total_len)

            self.stage.emit("Сохранение отчётов…")
            (self.output / "report.json").write_text(json.dumps(report_rows, ensure_ascii=False, indent=2), encoding="utf-8")
            with (self.output / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
                writer.writeheader()
                writer.writerows(report_rows)
            if audio:
                (self.output / "audio_summary.json").write_text(
                    json.dumps(public_summary(audio), ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if visual:
                visual_summary = {"backend": visual.get("backend", "heuristics"),
                                  "frames_analyzed": len(visual.get("frames") or []),
                                  "events": visual.get("events") or [],
                                  "webcam_regions_analyzed": visual.get("webcam_regions_analyzed", 0)}
                (self.output / "visual_summary.json").write_text(
                    json.dumps(visual_summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            self.pct(100)
            self.done.emit(str(self.output))
        except (Cancelled, AudioCancelled):
            self.stopped.emit()
        except Exception as e:
            self.failed.emit(str(e) + "\n\nПодробности:\n" + traceback.format_exc()[-3500:])
        finally:
            if banner_video is not None:
                banner_video.close()
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)
