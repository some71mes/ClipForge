"""Face detection helpers used for webcam discovery and automatic camera switching.

YuNet is the lightweight neural detector used by the dynamic webcam layout.  The
legacy Haar detector remains available for the existing automatic single-webcam
crop so installations keep their previous behaviour when YuNet is not installed.
"""
from __future__ import annotations

import hashlib
import math
import os
import urllib.request
from pathlib import Path

from app.common import Cancelled

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / YUNET_MODEL_NAME


def yunet_model_installed() -> bool:
    """Return True only for the expected YuNet model artifact."""
    if not YUNET_MODEL_PATH.is_file() or YUNET_MODEL_PATH.stat().st_size < 50_000:
        return False
    try:
        digest = hashlib.sha256(YUNET_MODEL_PATH.read_bytes()).hexdigest()
    except OSError:
        return False
    return digest == YUNET_MODEL_SHA256


def download_yunet_model(ctx) -> str:
    """Download and checksum-verify the small YuNet ONNX model on user request."""
    YUNET_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(YUNET_MODEL_PATH) + ".part")
    request = urllib.request.Request(
        YUNET_MODEL_URL,
        headers={"User-Agent": "ClipForge/2.0 local face detector installer",
                 "Accept": "application/octet-stream"},
    )
    ctx.stage("Загрузка нейросети")
    ctx.progress(0, "Подключение к OpenCV Zoo…")
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            total = int(response.headers.get("Content-Length") or 0)
            digest = hashlib.sha256()
            written = 0
            with partial.open("wb") as handle:
                while True:
                    ctx.check()
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    pct = (written * 100.0 / total) if total > 0 else min(99.0, written / 2400.0)
                    ctx.progress(min(99.0, pct), f"Загружено {written // 1024} КБ…")
                handle.flush()
                os.fsync(handle.fileno())
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    if digest.hexdigest() != YUNET_MODEL_SHA256:
        partial.unlink(missing_ok=True)
        raise RuntimeError("Контрольная сумма нейросети YuNet не совпала. Файл удалён, повторите загрузку.")
    os.replace(partial, YUNET_MODEL_PATH)
    ctx.progress(100, "Нейросеть YuNet установлена и проверена.")
    ctx.stage("Готово")
    return str(YUNET_MODEL_PATH)


def make_yunet_face_detector(log=lambda _message: None):
    """Create OpenCV's YuNet neural face detector, or return None if unavailable."""
    if not yunet_model_installed():
        log("Нейросеть YuNet не установлена. Для автоматической смены камер установите детектор лиц.")
        return None
    try:
        import cv2
        factory = getattr(getattr(cv2, "FaceDetectorYN", None), "create", None)
        if factory is None:
            log("В установленной сборке OpenCV нет FaceDetectorYN. Обновите opencv-python.")
            return None
        return factory(str(YUNET_MODEL_PATH), "", (320, 320), 0.62, 0.30, 5000)
    except Exception as detector_error:
        log(f"Не удалось запустить нейросеть YuNet: {detector_error}")
        return None


# ---------------------------------------------------------------------------
# Legacy detector (kept for automatic single-camera crop)
# ---------------------------------------------------------------------------
def make_face_detector(log):
    """Haar face detector, or None if this OpenCV build has no cascade support."""
    import cv2
    try:
        cascade_path = getattr(getattr(cv2, "data", None), "haarcascades", None)
        cascade_class = getattr(cv2, "CascadeClassifier", None)
        if cascade_path and cascade_class:
            candidate = cascade_class(cascade_path + "haarcascade_frontalface_default.xml")
            if not candidate.empty():
                return candidate
        log("OpenCV face detector is unavailable; using safe full-frame blurred background.")
    except Exception as detector_error:
        log(f"Face detection disabled ({detector_error}); using full-frame blurred background.")
    return None


def detect_face_centers(frame, detector, max_side=960, min_face=60):
    """Return face rectangles as (center_x, center_y, width, height).

    Supports both OpenCV Haar Cascade and YuNet FaceDetectorYN without changing
    the old call sites.
    """
    if detector is None:
        return []
    import cv2
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / float(max(w, h)))
    small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
    if hasattr(detector, "detectMultiScale"):
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        ms = max(24, int(min_face * scale))
        faces = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(ms, ms))
        rectangles = [(x, y, fw, fh) for x, y, fw, fh in faces]
    else:
        # FaceDetectorYN requires its input size to match the supplied frame.
        try:
            detector.setInputSize((small.shape[1], small.shape[0]))
            result = detector.detect(small)
            faces = result[1] if isinstance(result, tuple) and len(result) > 1 else result
        except Exception:
            faces = None
        rectangles = []
        if faces is not None:
            for row in faces:
                if len(row) >= 4:
                    x, y, fw, fh = row[:4]
                    if fw >= min_face * scale and fh >= min_face * scale:
                        rectangles.append((x, y, fw, fh))
    inv = 1.0 / scale
    return [((x + fw / 2) * inv, (y + fh / 2) * inv, fw * inv, fh * inv)
            for x, y, fw, fh in rectangles]


def score_webcam_regions(frame, webcam_boxes, detector):
    """Score each configured camera by face count, then by detected face area."""
    h, w = frame.shape[:2]
    scores = []
    for box in webcam_boxes or []:
        x, y, bw, bh = (int(round(value)) for value in box)
        x = max(0, min(w - 1, x)); y = max(0, min(h - 1, y))
        bw = max(1, min(w - x, bw)); bh = max(1, min(h - y, bh))
        crop = frame[y:y + bh, x:x + bw]
        faces = detect_face_centers(crop, detector, max_side=640, min_face=20) if crop.size else []
        largest = max((fw * fh for _cx, _cy, fw, fh in faces), default=0.0)
        scores.append((len(faces), largest))
    return scores


def choose_active_webcam(frame, webcam_boxes, detector, previous_index=0):
    """Choose the configured camera containing the strongest face detection.

    Empty detections retain the previous camera to avoid rapid flicker when a
    person briefly turns away or a face is missed for a single frame.
    """
    scores = score_webcam_regions(frame, webcam_boxes, detector)
    if not scores:
        return 0, scores
    best = max(range(len(scores)), key=lambda idx: (scores[idx][0], scores[idx][1]))
    if scores[best][0] <= 0:
        return max(0, min(len(scores) - 1, int(previous_index or 0))), scores
    return best, scores


def find_webcam_face(source, duration, src_w, src_h, log, cancelled, samples=14):
    """Look for a face that stays at the same place during the whole video."""
    import cv2
    detector = make_face_detector(log)
    if detector is None:
        return None
    cap = cv2.VideoCapture(str(source))
    hits = []
    try:
        for i in range(samples):
            if cancelled():
                raise Cancelled()
            cap.set(cv2.CAP_PROP_POS_MSEC, duration * (i + 0.5) / samples * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            hits.extend(detect_face_centers(frame, detector, max_side=1280, min_face=40))
    finally:
        cap.release()
    if not hits:
        return None
    radius = 0.05 * src_w
    best = []
    for h in hits:
        group = [o for o in hits if math.hypot(o[0] - h[0], o[1] - h[1]) <= radius]
        if len(group) > len(best):
            best = group
    if len(best) < 3:
        return None
    med = lambda k: sorted(g[k] for g in best)[len(best) // 2]
    return med(0), med(1), med(2), med(3)
