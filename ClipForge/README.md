# ClipForge TikTok for Windows

ClipForge is a local Windows application that turns long videos into vertical
1080×1920 clips. It runs fully offline after the one-time installation: speech
recognition uses a local faster-whisper model, rendering uses FFmpeg/OpenCV, and
no cloud API, telemetry or model download happens during normal processing.

The companion Russian manual is [README_RU.md](README_RU.md).

## What is new in this build

### 1. Smart captions

- Caption words that are hooks from the built-in `HOOKS` list (for example
  “секрет”, “почему”, “never”, “the truth”) are shown **bold and slightly
  larger**.
- Words ending with `!`, `?` or `…` receive the same emphasis, even if they are
  not in the hook list.
- Three subtitle looks are available in the GUI:
  - **Классика / Classic** — clean monochrome captions with a strong outline.
  - **Караоке / Karaoke** — the spoken word fills from grey to white while it is
    pronounced.
  - **Неон / Neon** — white text with a magenta/cyan neon edge.
- Caption grouping respects sentence punctuation and never crosses a clip.
- Captions are automatically lifted above the bottom webcam strip, so they
  never cover the camera panels.

### 2. Reworked webcam layout

- The layout is now **2/3 main video on top, 1/3 webcam on the bottom**. This is
  the reverse of the previous “camera on top” arrangement.
- When a webcam area is known, the main video is **side-cropped so the camera
  region is not visible in the main frame**. The crop is chosen to keep the
  largest possible clean area; if a perfectly clean crop is impossible, the
  smallest-overlap crop is used and the details are written to the log.
- “Fill frame” and “Fit with blur” still control how the cropped main area fills
  its 2/3 panel. Both use the camera-free crop.
- **Manual region picker:** press “Выбрать области…” / “Select regions…”, move
  the frame slider or type a timestamp, then draw one or more rectangles over
  the webcam picture. The selected frame is displayed in the dialog.
- The selection is stored in `webcam_regions.json`, keyed by the absolute video
  path and file size. Opening the same video again reuses the saved rectangles
  automatically.
- **Several webcams:** up to four rectangles can be saved. The bottom third is
  split into one slot per camera. With more than four regions the first four are
  used (a technical limit that keeps the resulting slots readable).
- **Manual scaling:** “Ручное масштабирование видео” is enabled by default. It
  reveals independent zoom and X/Y pan sliders for the main video and for the
  webcam. Pan stays inside the original camera-free/camera region, so it cannot
  accidentally bring the webcam back into the main frame. Turning the option off
  restores the fully automatic layout.

### 3. Better moment selection

- Audio is decoded locally with FFmpeg and analysed with NumPy. No librosa,
  torchaudio or downloadable audio model is required.
- The candidate score now considers:
  - loudness and loudness bursts;
  - dramatic pauses inside the fragment;
  - a loud opening;
  - speech tempo from the Whisper word timings;
  - possible laughter (repeated short energy bursts);
  - possible applause (sustained broadband, high zero-crossing noise).
- Audio evidence adds only a bounded bonus. The transcript score remains the
  main signal; a long applause section cannot select an otherwise empty clip.
- **Cutting aggressiveness** is selectable:
  - “Больше клипов” — 8–60 s candidates, short and frequent;
  - “Баланс” — 15–180 s;
  - “Меньше, но длиннее” — 30–240 s, deeper moments.
- `report.json` / `report.csv` include `audio_bonus`, `audio_reason`,
  `laugh_seconds` and `applause_seconds`. If audio analysis runs, a compact
  `audio_summary.json` is also written.

### 4. Profiles and a new visual design

- The editing options can be saved to a named JSON profile and loaded later.
- The normal launch profile is stored automatically in `settings.json` in the
  application folder and restored on the next start.
- The interface has been redesigned in a black / grey / white palette. Wine,
  gold and serif display accents are gone. Buttons use a short opacity animation
  on hover and press.
- The source video is not stored in a profile; webcam rectangles are stored
  separately per video.

### 5. Optional NVIDIA GPU (CUDA)

- A checkbox “Использовать GPU (если доступно)” is present in the source group.
- At startup ClipForge checks `ctranslate2.get_cuda_device_count()`.
- If CUDA is available and the option is enabled, faster-whisper is loaded with
  `device="cuda"` and `compute_type="float16"`.
- If CUDA is unavailable, the checkbox is disabled and the app uses CPU
  `int8`. If GPU model loading fails, ClipForge logs the error and automatically
  retries on CPU; video processing is not aborted.
- GPU acceleration is optional and does **not** affect the offline guarantee.
  The CUDA 12 runtime (cuBLAS + cuDNN 9) and a current NVIDIA driver must be
  installed separately. This is a system runtime, not a Python dependency.

### 6. Automatic centred banner with a main-video pause

- The banner is a **video file selected by the user** in “Монтаж” with the
  “Обзор…” button. There is no fixed banner path. The selected path is stored in
  `settings.json` and named profiles.
- At every calculated point the main video freezes, the banner plays in full
  (including its own audio), then the main video resumes at exactly the same
  source frame. The finished clip becomes longer by the banner duration.
- The source audio is silent during the banner, so source and banner audio never
  overlap. The banner audio is time-stretched together with the video at 1.1×.
- The green background is removed frame by frame with the existing soft
  chroma-key matte and green despill.
- A single global content bounding box is calculated for the whole banner clip,
  so animated artwork does not jump or change size between frames.
- The banner keeps its aspect ratio, is never cropped and is centred exactly on
  the 1080×1920 canvas. It is scaled to at least 25% of the screen area where the
  aspect ratio allows it. The banner layer is composited at full opacity over the
  frozen frame; only the green-screen background is transparent.
- Keyed banner frames are cached (LRU); no second video pass or extra encode is
  added.

## Automatic banner in detail

### Selecting the banner video

1. Open the “Монтаж” group.
2. Press “Обзор…” next to “Баннер (видео)”.
3. Select a short video with a green background (MP4, MOV, MKV, AVI or WEBM;
   up to 60 seconds).
4. The status line shows whether the file exists.

The selected path is saved automatically in `settings.json` and in named
profiles, so it is restored on the next launch.

If the field is empty or the file does not exist, the Start button stops the job
and a message box shows the problem. No transcription or rendering starts.

### Timing rules

| Source duration | Trigger points |
|---|---|
| ≤ 1:10 (70 s) | one point at the exact midpoint |
| longer than 1:10 | `00:30`, `01:30`, `02:30`, … in every full minute |
| final partial minute > 10 s | additional point at the midpoint of that remainder |

Examples:

| Source duration | Banner points |
|---|---|
| 0:50 | 0:25 |
| 1:10 | 0:35 |
| 1:20 | 0:30, 1:10 |
| 2:30 | 0:30, 1:30, 2:15 |
| 3:20 | 0:30, 1:30, 2:30, 3:10 |

The trigger is embedded in the source-video timeline, not restarted for every
clip. If a clip overlaps a trigger, the banner is inserted there. A trigger close
to the clip end still plays the full banner before the remaining main frames
finish. If the clip begins in the middle of a banner, the remainder of that
banner is played at the clip start.

### Pause, audio and speed

- The main frame at the trigger is frozen while the banner plays.
- The banner is decoded from its first frame (or the correct offset when the clip
  starts mid-banner) and played completely.
- Banner video and banner audio both run at 1.1×. Audio uses FFmpeg `atempo`, so
  pitch is preserved and audio stays synchronised with the banner picture.
- Main source audio is trimmed to end at the trigger and resumes at the same
  trigger after the banner. It is not mixed with banner audio.
- If the banner has no audio stream, exact-duration silence is inserted for the
  pause so the rest of the soundtrack remains aligned.
- Subtitles are shifted around inserted banners and never displayed over the
  banner.
- `report.json` / `report.csv` add `output_duration_seconds` and `banner_count`.

### Chroma key, size and positioning

1. Decode the banner with OpenCV; Cyrillic paths are supported.
2. Build a soft green mask per frame from hue, saturation, value and green
   dominance.
3. Despill the RGB edges (`G = min(G, max(R, B))`).
4. Scan the whole banner once to find a stable global content bounding box.
5. Crop every frame to that box, keeping animated content in a fixed position.
6. Scale with preserved aspect ratio: up to 96% of width and 96% of height. No
   crop and no stretch. The target is normally at least 25% of the 1080×1920
   screen area; for an extremely wide banner this may be physically impossible
   without cropping, and ClipForge logs a warning.
7. Dimensions are forced even so `(1080 - width) / 2` and `(1920 - height) / 2`
   are exact integers.
8. Cache up to 120 keyed frames and composite only during the pause.

The source video file is not modified. Banner video, banner audio and the
original source audio are assembled in the existing FFmpeg encode that already
burns subtitles. Only the already-installed OpenCV, NumPy and FFmpeg are used, so
`requirements.txt` does not change.

## Requirements

- Windows 10 or 11, 64-bit.
- Python **3.10, 3.11 or 3.12**.
- FFmpeg **and** FFprobe on `PATH` (`ffmpeg -version`, `ffprobe -version`).
- About 1 GB free space for the environment, Whisper small, temporary video and
  output clips (more for long sources).
- Optional: NVIDIA GPU with CUDA 12, cuBLAS and cuDNN 9 for faster transcription.

## First-time installation

Internet is needed only during this step.

1. Install Python 3.10–3.12 and enable “Add python.exe to PATH”.
2. Install FFmpeg with FFprobe and add its `bin` folder to `PATH`. Open a new
   Command Prompt and check both commands.
3. Extract the `ClipForge_TikTok` folder to a normal writable folder, for
   example `C:\ClipForge`. Avoid a protected `Program Files` folder.
4. Run `install.bat` and wait for `SETUP COMPLETE`.
5. The installer creates `.venv`, installs `requirements.txt`, downloads
   `Systran/faster-whisper-small` into `aifortt\whisper-small`, and verifies the
   model from its local path.

Running `install.bat` again is safe. A complete local model is reused and is not
downloaded twice. A legacy model in `%USERPROFILE%\.clipforge\models` is migrated
when possible.

## Normal use

1. Run `start.bat`. It starts through `pythonw.exe`, so no console window is
   shown. Startup errors appear in a message box and in `clipforge_error.log`.
2. Choose the source video and the output folder.
3. Select the speech language, local Whisper model, clip limit and cutting
   aggressiveness.
4. Choose a subtitle style and enable audio analysis if desired.
5. For a webcam stream:
   - enable “В видео есть веб-камера”;
   - by default the app tries to find a fixed face automatically;
   - if automatic detection fails, use “Выбрать области…”, pick a clear frame
     and draw the camera rectangle(s). The coordinates are saved for this video;
   - adjust the main/camera zoom and pan if “Ручное масштабирование видео” is on;
   - choose “Заполнить кадр” or “Вписать целиком (с размытием)”.
6. Press “АНАЛИЗИРОВАТЬ И СОЗДАТЬ КЛИПЫ”. Progress, stage and remaining time are
   shown in real time. “СТОП” interrupts the job safely.
7. Find `clip_01.mp4`, `clip_02.mp4`, `report.json`, `report.csv` and, when
   audio analysis was enabled, `audio_summary.json` in the output folder.

## Manual webcam selection in detail

The picker reads the frame with OpenCV, so it works with the same FFmpeg-enabled
build as the rest of the app.

1. Select the video first. The region button is only useful then.
2. Press “Выбрать области…”. If FFmpeg/FFprobe are missing, a clear error is
   shown.
3. Move the frame slider or type a time in seconds. The frame preview updates
   after a short debounce.
4. Drag a rectangle over each webcam. Up to four rectangles are supported.
5. Use “Удалить выбранную” / “Очистить все” to correct a selection.
6. Press “Сохранить области”. The app writes the normalized coordinates and the
   chosen frame time to `webcam_regions.json`.

The video is identified by its absolute path and size. If the file is renamed,
moved or replaced, the cached selection is not reused; draw it again. Deleting
`webcam_regions.json` clears all per-video selections.

## Caption styles

| Style | Look | Highlights |
|---|---|---|
| Классика / Classic | Monochrome white-grey text, black outline | Hooks and `! ? …` words are bold and larger |
| Караоке / Karaoke | Grey-to-white karaoke fill per word | Hooks are bold and larger |
| Неон / Neon | Magenta/cyan neon outline and shadow | Hooks are cyan, bold and larger |

Styles are burned into the encoded video with FFmpeg/libass. Punctuation is
preserved. Captions are grouped by short phrases and never cross sentence
boundaries.

## Profiles

- `settings.json` stores the normal startup profile and is updated when the app
  closes. It contains model, language, clip count, aggressiveness, caption
  style, webcam mode, manual layout values, audio-analysis switch, GPU switch and
  output folder.
- “Сохранить профиль…” writes the same structure to any JSON file.
- “Загрузить профиль…” validates every value and ignores unknown keys.
- The source video and per-video webcam rectangles are intentionally not part of
  a profile.

## GPU notes

faster-whisper 1.2.1 uses CTranslate2. Its Windows GPU build expects:

- an NVIDIA driver with CUDA 12 support;
- cuBLAS 12;
- cuDNN 9.

If these DLLs are not available, CUDA detection may report zero devices or GPU
model creation may fail. ClipForge treats this as a normal condition: it records
the reason in the log and continues with CPU `int8`. CPU-only operation remains
the safest default and needs no CUDA installation.

## Offline behaviour and PyAV compatibility

- Normal processing uses local files only; `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` prevent unintended network requests.
- When the user presses **Download selected model**, ClipForge temporarily enables
  Hugging Face Hub access, downloads the selected model, then restores offline mode.
- Whisper is loaded from the local directory `aifortt\whisper-<size>`, never by a
  model name that could trigger a Hub lookup.
- Audio analysis uses the local FFmpeg executable; it does not download a
  classifier or call an online service.
- `requirements.txt` deliberately pins `av>=11,<19`. faster-whisper 1.2.1 passes
  the removed `metadata_errors` argument to PyAV 19, so PyAV 19 is rejected at
  startup with a clear message. Use `repair_dependencies.bat` if the environment
  contains an incompatible PyAV.
- GPU support does not change the offline model path. It only changes the
  CTranslate2 execution device.

## Project files

| File | Purpose |
|---|---|
| `main.py` | PySide6 GUI, worker thread, Whisper/FFmpeg pipeline, rendering |
| `clipforge_core.py` | Caption builder, crop/layout geometry, profiles, webcam-region cache |
| `clipforge_audio.py` | Offline loudness, pause, laughter and applause analysis |
| `clipforge_banner.py` | Green-screen keying, banner-video cache, pause inserts and timing |
| `requirements.txt` | Python dependencies and optional-GPU notes |
| `install.bat` | One-time environment and model setup |
| `start.bat` | Offline application launcher |
| `check_ffmpeg.bat` | FFmpeg/FFprobe diagnostic |
| `repair_dependencies.bat` | Repairs a broken PyAV/faster-whisper environment |
| `assets/` | Minimal monochrome UI icons |
| `README_RU.md` | Russian documentation |

Runtime files created locally:

- `settings.json` — startup profile;
- `webcam_regions.json` — manual webcam rectangles for processed videos;
- `clipforge_error.log` — unexpected-error details;
- `aifortt/whisper-*` — local models.

## Troubleshooting

- **FFmpeg/FFprobe not found:** install both and update `PATH`, then run
  `check_ffmpeg.bat` in a new terminal.
- **Local Whisper model missing or damaged:** run `install.bat` while online. The
  app never downloads a model during normal processing.
- **PyAV 19 error:** run `repair_dependencies.bat`. Do not edit the pin manually.
- **GPU checkbox disabled:** CUDA was not found by CTranslate2. This is not an
  error; CPU processing works. Check the NVIDIA driver and CUDA 12 runtime if GPU
  support is expected.
- **GPU fails after detection:** read the log line “GPU не удалось запустить…”;
  the app automatically continues on CPU. You can also uncheck the GPU option.
- **Webcam not found automatically:** draw the area manually. A moving face,
  an overlay without a visible face, or a game screen may defeat the Haar
  detector.
- **Camera is still visible in the main frame:** increase main-video zoom or
  redraw the camera rectangle. A camera covering the whole frame centre cannot
  be fully removed; the log explains the fallback.
- **Too many short clips:** choose “Меньше, но длиннее”; adjust the clip limit.
- **No subtitles:** check that the video has clear speech and that the selected
  local model is present. The log shows the recognized language.
- **Laughter/applause false positives:** these are intentionally simple local
  heuristics. Disable “Анализировать громкость, паузы, смех и аплодисменты” to
  rank only by speech.
- **“Не выбрано видео баннера” / “Не найден баннер”:** choose an existing banner
  video with the “Обзор…” button. The selected path is shown in the message and
  saved in the profile.
- **Banner has a green fringe:** use a clean, evenly lit green screen and a
  lossless or high-quality source. ClipForge despills green edges, but heavy
  compression can leave colour noise.
- **Banner does not appear in a clip:** banner points belong to the source
  timeline. The clip must overlap a trigger point (or start inside a banner
  playback window).
- **Clip is longer than expected:** this is intentional. The main video pauses
  for every banner, so the finished clip includes the banner duration.
- **Banner audio is missing:** the selected banner has no audio stream; ClipForge
  inserts silence for that pause so the rest of the timeline stays in sync.
- **Disk space:** model ~500 MB, plus the temporary render and final clips.

## Output and privacy

All processing happens on the local machine. No source video, audio, transcript
or profile is uploaded. The only network access in the project is the one-time
model download performed explicitly by `install.bat` / `main.py
--install-whisper`.

## License and third-party components

The project is a local wrapper around PySide6, faster-whisper, CTranslate2,
OpenCV and FFmpeg. Refer to each component's licence before redistribution.
