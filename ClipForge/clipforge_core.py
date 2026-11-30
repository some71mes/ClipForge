"""ClipForge core helpers.

This module intentionally contains no Qt code.  It is responsible for the
pieces that are easy to test in isolation and that are shared by the GUI and
the background worker:

* smart-caption generation (word-by-word TikTok/Reels captions with a timed
  lime active-word highlight, plus the classic, karaoke and neon styles);
* vertical layout geometry (2/3 main video above a 1/3 webcam strip);
* side-cropping that keeps a manually selected webcam area out of the main
  frame;
* small JSON helpers for user profiles and the per-video webcam-region cache.

All processing stays local.  The module never downloads anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Output geometry.  The webcam is now at the BOTTOM, the main video on top.
# ---------------------------------------------------------------------------
OUT_W, OUT_H = 1080, 1920
CAM_H = OUT_H // 3              # bottom third: one or more webcam slots
BODY_H = OUT_H - CAM_H          # upper two thirds: main video
MAIN_ASPECT = OUT_W / float(BODY_H)
CAM_ASPECT = OUT_W / float(CAM_H)

CAPTION_STYLES = ("TikTok", "Классика", "Караоке", "Неон")
DEFAULT_CAPTION_STYLE = "TikTok"
AGGRESSION_PRESETS = {
    "Больше клипов": {"min_len": 8, "max_len": 60},
    "Баланс": {"min_len": 15, "max_len": 180},
    "Меньше, но длиннее": {"min_len": 30, "max_len": 240},
}
AGGRESSION_CHOICES = tuple(AGGRESSION_PRESETS)
BOTTOM_MODES = ("fill", "fit")
MANUAL_LAYOUT_DEFAULT = True

# Words that make a caption word pop.  Both single words and multi-word hooks
# are supported (the matcher below checks short n-grams).
HOOKS = [
    "представь", "не поверишь", "секрет", "ошибка", "никогда", "впервые",
    "почему", "как", "важно", "главное", "в итоге", "на самом деле",
    "оказалось", "внимание", "смотрите", "итак", "вот почему", "шок",
    "смешно", "серьёзно", "серьезно", "представьте", "смотри", "правда",
    "imagine", "you won't believe", "secret", "mistake", "never",
    "first time", "why", "how", "important", "the truth", "actually",
    "turns out", "watch this", "here's why", "seriously", "funny",
    "incredible", "surprising", "listen", "look",
]


def caption_margin_v(with_webcam: bool) -> int:
    """Keep burned-in captions on the main video, above the webcam strip."""
    return CAM_H + 120 if with_webcam else 220


# ---------------------------------------------------------------------------
# Smart captions
# ---------------------------------------------------------------------------
_STYLE_PRESETS = {
    "Классика": {
        "font": "Arial",
        "size": 70,
        "primary": "&H00FFFFFF",
        "secondary": "&H00FFFFFF",
        "outline": "&H00000000",
        "back": "&H80000000",
        "bold": -1,
        "outline_w": 5,
        "shadow": 1,
        "base_color": "&H00D9D9D9",
        "hook_color": "&H00FFFFFF",
        "hook_scale": 112,
        "karaoke": False,
        "blur": 0,
    },
    "Караоке": {
        "font": "Arial",
        "size": 72,
        "primary": "&H00FFFFFF",      # sung word: white
        "secondary": "&H00909090",    # not sung yet: gray
        "outline": "&H00000000",
        "back": "&H80000000",
        "bold": -1,
        "outline_w": 5,
        "shadow": 1,
        "base_color": None,
        "hook_color": None,
        "hook_scale": 112,
        "karaoke": True,
        "blur": 0,
    },
    "Неон": {
        "font": "Arial",
        "size": 74,
        "primary": "&H00FFFFFF",
        "secondary": "&H00B0B0B0",
        "outline": "&H00FF00FF",      # magenta RGB(255, 0, 255)
        "back": "&H00FFFF00",         # cyan RGB(0, 255, 255)
        "bold": -1,
        "outline_w": 4,
        "shadow": 5,
        "base_color": "&H00FFFFFF",
        "hook_color": "&H00FFFF00",   # cyan
        "hook_scale": 116,
        "karaoke": False,
        "blur": 3,
    },
}


def ass_time(sec: float) -> str:
    cs = max(0, int(round(float(sec) * 100)))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def ass_escape(value: str) -> str:
    return (value or "").replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", " ")


def _normal_token(value: str) -> str:
    value = (value or "").lower().replace("ё", "е").replace("’", "'")
    return re.sub(r"[^\w'\-]+", "", value, flags=re.UNICODE)


_HOOK_PHRASES = {
    tuple(token for token in (_normal_token(part) for part in hook.split()) if token)
    for hook in HOOKS
}
_HOOK_PHRASES = {phrase for phrase in _HOOK_PHRASES if phrase}
_HOOK_MAX_WORDS = max((len(phrase) for phrase in _HOOK_PHRASES), default=1)


def hook_flags(words: Sequence[dict]) -> list[bool]:
    """Return True for hook words and words carrying strong punctuation."""
    flags = [bool(re.search(r"[!?…]", str(w.get("text", "")))) for w in words]
    tokens = [_normal_token(str(w.get("text", ""))) for w in words]
    for start in range(len(tokens)):
        for size in range(1, min(_HOOK_MAX_WORDS, len(tokens) - start) + 1):
            phrase = tuple(t for t in tokens[start:start + size] if t)
            if phrase and phrase in _HOOK_PHRASES:
                for index in range(start, start + size):
                    flags[index] = True
    return flags


def _caption_header(style: str, margin_v: int) -> str:
    preset = _STYLE_PRESETS.get(style, _STYLE_PRESETS["Караоке"])
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{preset['font']},{preset['size']},{preset['primary']},{preset['secondary']},{preset['outline']},{preset['back']},{preset['bold']},0,1,{preset['outline_w']},{preset['shadow']},2,55,55,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _caption_groups(words: Sequence[dict], max_words: int = 4, max_chars: int = 22,
                    split_on_comma: bool = False) -> list[list[int]]:
    """Group word indexes into short caption lines without splitting sentences.

    Words may carry a ``seg`` number (the index of the banner pause they come
    after).  A group never spans two segments, so a caption never stays on
    screen while a banner is playing.
    """
    groups: list[list[int]] = []
    current: list[int] = []
    current_chars = 0
    for index, word in enumerate(words):
        text = str(word.get("text", "")).strip()
        previous = words[current[-1]] if current else None
        gap = (float(word.get("start", 0.0)) - float(previous.get("end", 0.0))) if previous else 0.0
        new_segment = bool(previous) and int(word.get("seg", 0)) != int(previous.get("seg", 0))
        extra = len(text) + (1 if current else 0)
        if current and (new_segment or gap > 0.75 or len(current) >= max_words
                        or current_chars + extra > max_chars):
            groups.append(current)
            current = []
            current_chars = 0
            extra = len(text)
        current.append(index)
        current_chars += extra
        if re.search(r'[.!?…]["»”\']?$', text):
            groups.append(current)
            current = []
            current_chars = 0
        elif split_on_comma and len(current) >= 2 and re.search(r'[,;:]["»”\']?$', text):
            groups.append(current)
            current = []
            current_chars = 0
    if current:
        groups.append(current)
    if len(groups) > 1 and len(groups[-1]) == 1 and len(groups[-2]) < max_words:
        previous = words[groups[-2][-1]]
        last = words[groups[-1][0]]
        if (float(last.get("start", 0.0)) - float(previous.get("end", 0.0)) <= 0.75
                and int(last.get("seg", 0)) == int(previous.get("seg", 0))):
            groups[-2].extend(groups.pop())
    return groups


def build_ass(words: Sequence[dict], clip_start: float, clip_end: float, out_path: os.PathLike | str,
              style: str = DEFAULT_CAPTION_STYLE, reserved_bottom: int = 0) -> str:
    """Write an ASS subtitle file with hook emphasis.

    ``reserved_bottom`` is normally CAM_H when a webcam strip is present.  The
    caption baseline is lifted above that strip so captions never cover the
    webcam panels.
    """
    if style not in CAPTION_STYLES:
        style = DEFAULT_CAPTION_STYLE
    margin_v = int(caption_margin_v(bool(reserved_bottom))) if reserved_bottom else caption_margin_v(False)
    duration = max(0.05, float(clip_end) - float(clip_start))
    if style == "TikTok":
        return _build_tiktok_ass(words, clip_start, duration, out_path, margin_v)
    preset = _STYLE_PRESETS[style]

    local: list[dict] = []
    for word in words:
        start = max(0.0, float(word.get("start", 0.0)) - float(clip_start))
        end = min(duration, float(word.get("end", start)) - float(clip_start))
        if end <= 0 or start >= duration:
            continue
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        local.append({"text": text, "start": start, "end": max(start + 0.03, end),
                      "seg": int(word.get("seg", 0))})
    if not local:
        Path(out_path).write_text(_caption_header(style, margin_v), encoding="utf-8-sig")
        return str(out_path)

    flags = hook_flags(local)
    lines: list[str] = []
    groups = _caption_groups(local)
    for group_number, group_indexes in enumerate(groups):
        group = [local[i] for i in group_indexes]
        start = group[0]["start"]
        end = max(start + 0.05, group[-1]["end"])
        # Whisper word intervals can overlap slightly. Bound each subtitle row
        # by the next row's first timestamp to avoid stacking two phrases.
        if group_number + 1 < len(groups):
            next_start = local[groups[group_number + 1][0]]["start"]
            if next_start > start:
                end = min(end, next_start)
        if end <= start:
            # If ASR returns effectively simultaneous caption groups, keep the
            # later event rather than extending this one across its start.
            continue
        if group_number + 1 >= len(groups):
            end = max(start + 0.03, end)
        body: list[str] = []
        for word_index in group_indexes:
            word = local[word_index]
            tags = ""
            if preset["karaoke"]:
                centis = max(1, int(round((word["end"] - word["start"]) * 100)))
                tags += rf"\kf{centis}"
            if flags[word_index]:
                tags += rf"\b1\fscx{preset['hook_scale']}\fscy{preset['hook_scale']}"
                if preset["hook_color"]:
                    tags += rf"\c{preset['hook_color']}&"
            else:
                tags += r"\b0\fscx100\fscy100"
                if preset["base_color"]:
                    tags += rf"\c{preset['base_color']}&"
            body.append("{" + tags + "}" + ass_escape(word["text"]))
        # Adapt unusually long phrases to the output width rather than letting
        # libass clip the line on systems with wider fallback fonts.
        phrase = " ".join(word["text"] for word in group)
        try:
            measured_em = _tt_em(phrase, 0.64)
        except Exception:
            measured_em = max(1.0, len(phrase) * 0.64)
        available_width = OUT_W - 2 * 55 - 36
        line_size = max(16, min(int(preset["size"]),
                                int(available_width / max(0.1, measured_em + 0.35))))
        effect = rf"{{\fad(70,80)\fs{line_size}}}"
        if preset["blur"]:
            effect = rf"{{\fad(70,80)\blur{preset['blur']}\fs{line_size}}}"
        lines.append(
            f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,0,,{effect}" + " ".join(body)
        )

    Path(out_path).write_text(_caption_header(style, margin_v) + "\n".join(lines), encoding="utf-8-sig")
    return str(out_path)


# ---------------------------------------------------------------------------
# TikTok / Reels / Shorts style captions
#
# Look: compact heavy rounded sans (Montserrat ExtraBold -> Arial Rounded MT
# Bold -> Arial Black -> Arial Bold), white text, lime active word, thick black
# outline and soft dark drop shadow. Captions remain bottom-centred.
#
# Layout: the complete phrase is rendered as one centred text block. The active
# word changes colour, while all words keep the same size and geometry. This
# avoids collisions caused by per-word rendering, font fallback and scaling.
# ---------------------------------------------------------------------------
TT_UPPERCASE = True        # classic Reels look; set False for normal case
TT_BASE_SIZE = 56          # approximately half the previous 112 px size
TT_MIN_SIZE = 16           # emergency floor for one very long word
TT_MAX_WORDS = 4
TT_MAX_CHARS = 24
TT_SAFE_SIDE = 70          # px kept free on each side of the screen
TT_WHITE = "&H00FFFFFF"
TT_LIME = "&H002FFFAD"     # ASS BGR: RGB(173, 255, 47), salad/lime green
TT_HOLD = 0.18             # phrase stays this long after its last word

CAPTION_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"

# (file name on the system, ASS family name, bold flag, average upper-case glyph
# width as a fraction of the libass font size, measured and padded by ~8 %)
_SYSTEM_FONT_CANDIDATES = (
    ("montserrat-extrabold.ttf", "Montserrat ExtraBold", 0, 0.56),
    ("montserrat-black.ttf", "Montserrat Black", 0, 0.58),
    ("arlrdbd.ttf", "Arial Rounded MT Bold", 0, 0.54),
    ("ariblk.ttf", "Arial Black", 0, 0.60),
)
_LOCAL_FONT_PRIORITY = ("montserrat-extrabold", "montserrat-black", "rounded", "arialrounded",
                        "arlrdbd", "extrabold", "black", "heavy", "bold")


def _ttf_family_name(path: Path) -> str:
    """Read the font family name (name ID 1) from a TTF/OTF/TTC file."""
    try:
        data = Path(path).read_bytes()
        base = 0
        if data[:4] == b"ttcf":
            base = struct.unpack(">I", data[12:16])[0]
        tables = struct.unpack(">H", data[base + 4:base + 6])[0]
        name_off = None
        for i in range(tables):
            rec = base + 12 + i * 16
            if data[rec:rec + 4] == b"name":
                name_off = struct.unpack(">I", data[rec + 8:rec + 12])[0]
                break
        if name_off is None:
            return ""
        count, str_off = struct.unpack(">HH", data[name_off + 2:name_off + 6])
        best = ""
        for i in range(count):
            rec = name_off + 6 + i * 12
            platform, _enc, _lang, name_id, length, offset = struct.unpack(">HHHHHH", data[rec:rec + 12])
            if name_id != 1:
                continue
            raw = data[name_off + str_off + offset:name_off + str_off + offset + length]
            if platform in (0, 3):
                best = raw.decode("utf-16-be", "ignore")
                break
            if not best:
                best = raw.decode("mac_roman", "ignore")
        return best.strip()
    except Exception:
        return ""


def _system_font_dirs() -> list[Path]:
    dirs: list[Path] = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        dirs.append(Path(windir) / "Fonts")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    dirs += [Path("/Library/Fonts"), Path.home() / "Library" / "Fonts", Path.home() / ".fonts",
             Path("/usr/share/fonts/truetype/montserrat"), Path("/usr/share/fonts/truetype")]
    return [d for d in dirs if d.is_dir()]


@lru_cache(maxsize=1)
def caption_font_info() -> dict:
    """Pick the best available heavy rounded font for TikTok captions.

    Order: a font dropped into ``assets/fonts`` by the user (Montserrat
    ExtraBold is the intended one) -> fonts already installed in the system.
    Returns the family/style metadata plus an optional measurable font path.
    """
    if CAPTION_FONTS_DIR.is_dir():
        files = sorted(f for f in CAPTION_FONTS_DIR.iterdir()
                       if f.is_file() and f.suffix.lower() in (".ttf", ".otf", ".ttc"))
        def rank(f: Path) -> int:
            low = f.stem.lower()
            for i, token in enumerate(_LOCAL_FONT_PRIORITY):
                if token in low:
                    return i
            return len(_LOCAL_FONT_PRIORITY)
        for f in sorted(files, key=rank):
            family = _ttf_family_name(f)
            if family:
                return {"name": family, "bold": 0, "fontsdir": str(CAPTION_FONTS_DIR),
                        "width": 0.60, "font_path": str(f)}
    for directory in _system_font_dirs():
        try:
            present = {f.name.lower(): f for f in directory.iterdir() if f.is_file()}
        except OSError:
            continue
        for filename, family, bold, width in _SYSTEM_FONT_CANDIDATES:
            if filename in present:
                return {"name": family, "bold": bold, "fontsdir": None,
                        "width": width, "font_path": str(present[filename])}

    # When no preferred bundled/system font is found, resolve the same fallback
    # family that libass/fontconfig is likely to use. This improves the fixed
    # phrase-width estimates without making Pillow or fontconfig mandatory.
    fallback_path = None
    for directory in _system_font_dirs():
        for filename in ("arialbd.ttf", "arial.ttf", "Arial.ttf"):
            candidate = directory / filename
            if candidate.is_file():
                fallback_path = str(candidate)
                break
        if fallback_path:
            break
    if not fallback_path:
        try:
            resolved = subprocess.run(
                ["fc-match", "-f", "%{file}", "Arial"],
                capture_output=True, text=True, timeout=2, check=False,
            ).stdout.strip()
            if resolved and Path(resolved).is_file():
                fallback_path = resolved
        except (OSError, subprocess.SubprocessError):
            pass
    return {"name": "Arial", "bold": -1, "fontsdir": None,
            "width": 0.54, "font_path": fallback_path}


def caption_fontsdir(style: str) -> str | None:
    """Folder to hand to libass (``fontsdir=``) for this style, if any."""
    return caption_font_info().get("fontsdir") if style == "TikTok" else None


def caption_font_description(style: str) -> str:
    if style != "TikTok":
        return ""
    info = caption_font_info()
    return info["name"]


_STOPWORDS = frozenset("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня
еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам сказал ведь
там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже
себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас
были куда зачем всех никогда можно при два об другой хоть после над больше тот через эти нас про них какая много
разве три эту моя впрочем свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
это как так вот просто очень тоже
the a an and or but if then than that this these those to of in on at by for with from as is are was were be been
being it its he she they we you i me my your our their his her them us do does did have has had not no so just
very can will would should could there here what which who whom when where why how all any some more most
""".split())


def _tt_clean(text: str) -> str:
    """Caption text: no edge punctuation except ? ! …, optional upper case."""
    t = (text or "").strip().strip("\"'«»“”„()[]{}")
    t = re.sub(r"[,;:.\-–—]+$", "", t)
    t = re.sub(r"^[\-–—]+", "", t)
    return t.upper() if TT_UPPERCASE else t


def _tt_pick_accent(tokens: Sequence[str]) -> int | None:
    """Fallback keyword for a phrase without an obvious hook word."""
    best, best_key = None, None
    for i, token in enumerate(tokens):
        norm = _normal_token(token)
        if not norm or norm in _STOPWORDS:
            continue
        has_digit = any(ch.isdigit() for ch in norm)
        if not has_digit and len(norm) < 5:
            continue
        key = (1 if has_digit else 0, len(norm))
        if best_key is None or key > best_key:
            best, best_key = i, key
    return best


_TT_WIDE = frozenset("ЖШЩЮЫМФWМ@%")
_TT_NARROW = frozenset("I1!.,:;'|?")


@lru_cache(maxsize=4096)
def _tt_em(line: str, width_em: float) -> float:
    """Return text width in font-em units, using the active font when possible."""
    font_path = caption_font_info().get("font_path")
    if font_path:
        try:
            from PIL import ImageFont
            font = ImageFont.truetype(font_path, 100)
            return max(0.01, float(font.getlength(line)) / 100.0)
        except Exception:
            pass

    # Dependency-free fallback for systems without a measurable font file.
    # A slightly conservative average prevents neighbouring words from
    # touching when the actual installed font is wider than its family hint.
    width_em = max(float(width_em), 0.64)
    total = 0.0
    for ch in line:
        if ch == " ":
            total += 0.36
        elif ch in _TT_WIDE:
            total += width_em * 1.45
        elif ch in _TT_NARROW:
            total += width_em * 0.6
        else:
            total += width_em
    return total


def _tt_layout(texts: Sequence[str], width_em: float) -> tuple[int | None, int]:
    """Return (index of the first word of line 2 or None, font size)."""
    avail = float(OUT_W - 2 * TT_SAFE_SIDE)
    pad = 0.22  # outline + shadow, as a fraction of the font size
    one_line = _tt_em(" ".join(texts), width_em) + pad
    if one_line * TT_BASE_SIZE <= avail or len(texts) < 2:
        size = int(min(TT_BASE_SIZE, avail / one_line))
        return None, max(TT_MIN_SIZE, size)
    best_i, best_w = 1, None
    for i in range(1, len(texts)):
        w = max(_tt_em(" ".join(texts[:i]), width_em), _tt_em(" ".join(texts[i:]), width_em))
        if best_w is None or w < best_w - 1e-9:
            best_i, best_w = i, w
    size = int(min(TT_BASE_SIZE, avail / (best_w + pad)))
    return best_i, max(TT_MIN_SIZE, size)


def _tiktok_header(margin_v: int) -> str:
    info = caption_font_info()
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{info['name']},{TT_BASE_SIZE},{TT_WHITE},{TT_WHITE},&H00000000,&H58000000,{info['bold']},0,0,0,100,100,0,0,1,5,2,2,{TT_SAFE_SIDE},{TT_SAFE_SIDE},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _tt_word_positions(texts: Sequence[str], break_at: int | None, size: int,
                       width_em: float, margin_v: int) -> list[tuple[int, int]]:
    """Return fixed (x, baseline-y) anchors for each word in a caption group.

    Width estimates intentionally use the same wide/narrow-aware metrics as
    _tt_layout. Each word is then rendered as its own centred ASS event, so its
    10–15% scale animation cannot move the neighbouring words or recenter the
    complete caption line.
    """
    if break_at is None:
        line_ranges = [range(len(texts))]
    else:
        line_ranges = [range(0, break_at), range(break_at, len(texts))]

    positions: list[tuple[int, int] | None] = [None] * len(texts)
    baseline = float(OUT_H - margin_v)
    line_height = max(1, int(round(size * 1.18)))
    space_width = _tt_em(" ", width_em) * float(size)

    for line_number, indexes in enumerate(line_ranges):
        indexes = list(indexes)
        if not indexes:
            continue
        widths = [max(1.0, _tt_em(texts[i], width_em) * size) for i in indexes]
        total_width = sum(widths) + space_width * max(0, len(indexes) - 1)
        cursor = (OUT_W - total_width) / 2.0
        y = int(round(baseline - line_number * line_height))
        for index, word_width in zip(indexes, widths):
            center_x = int(round(cursor + word_width / 2.0))
            positions[index] = (center_x, y)
            cursor += word_width + space_width

    # Every word in a valid group receives an anchor. The fallback is defensive
    # and keeps subtitle generation resilient to malformed/empty line layouts.
    return [position if position is not None else (OUT_W // 2, int(baseline))
            for position in positions]


def _tt_ass_phrase(texts: Sequence[str], active_index: int | None,
                   break_at: int | None, size: int, margin_v: int) -> str:
    """Render a complete caption phrase as ONE ASS event.

    Previous versions positioned and animated every word in an independent
    ASS event. Even with fixed anchors, font fallback, kerning and the 112%
    active-word scale could make neighbouring words collide. Rendering the
    whole phrase in one event makes its geometry stable: only the active word's
    colour changes, never its position or size.
    """
    lines: list[str] = []
    groups = [range(0, len(texts))] if break_at is None else [
        range(0, break_at), range(break_at, len(texts))
    ]
    for indexes in groups:
        tokens = []
        for index in indexes:
            color = TT_LIME if index == active_index else TT_WHITE
            tokens.append("{" + rf"\1c{color}\b1" + "}" + ass_escape(texts[index]))
        lines.append(" ".join(tokens))
    phrase = r"\N".join(lines)
    baseline = max(80, OUT_H - int(margin_v))
    border = max(3, int(round(size * 0.085)))
    shadow = max(2, int(round(size * 0.045)))
    # One shared anchor and explicit line breaks mean the subtitle block is
    # centred as a whole; no independently positioned words can drift apart.
    common = (rf"{{\an2\q2\pos({OUT_W // 2},{baseline})\fs{size}\fsp0"
              rf"\bord{border}\xshad1\yshad{shadow}\blur0.35}}")
    return common + phrase


def _build_tiktok_ass(words: Sequence[dict], clip_start: float, duration: float,
                      out_path: os.PathLike | str, margin_v: int) -> str:
    """Build stable TikTok-style captions without independently moving words.

    A caption phrase is laid out once. Consecutive ASS events reuse the same
    phrase geometry while the currently spoken word is highlighted in lime.
    Word timestamps are normalised to centiseconds and all events are emitted
    as a non-overlapping timeline, including when Whisper returns overlapping
    or near-simultaneous word intervals.
    """
    header = _tiktok_header(margin_v)
    width_em = float(caption_font_info().get("width", 0.60))

    local: list[dict] = []
    for word in words:
        try:
            start = float(word.get("start", 0.0)) - float(clip_start)
            end = float(word.get("end", start)) - float(clip_start)
            segment = int(word.get("seg", 0))
        except (TypeError, ValueError, OverflowError):
            continue
        start = max(0.0, start)
        end = min(float(duration), end)
        if end <= 0.0 or start >= duration:
            continue
        text = _tt_clean(str(word.get("text", "")))
        if not text:
            continue
        local.append({"text": text, "start": start, "end": max(start + 0.03, end),
                      "seg": segment})

    if not local:
        Path(out_path).write_text(header, encoding="utf-8-sig")
        return str(out_path)

    groups = _caption_groups(local, TT_MAX_WORDS, TT_MAX_CHARS, split_on_comma=True)
    duration_cs = max(1, int(round(float(duration) * 100.0)))

    # Convert the complete word sequence once. Starts are monotonically
    # increasing, and every end is clipped to the next start. This is safer
    # than fixing overlaps separately inside each phrase.
    starts: list[int] = []
    ends: list[int] = []
    for word in local:
        raw_start = int(round(word["start"] * 100.0))
        start_cs = max(0, raw_start, (starts[-1] + 1) if starts else 0)
        starts.append(start_cs)
    for index, word in enumerate(local):
        raw_end = int(round(word["end"] * 100.0))
        end_cs = max(starts[index] + 1, raw_end)
        if index + 1 < len(starts):
            end_cs = min(end_cs, starts[index + 1])
        ends.append(max(starts[index] + 1, end_cs))

    events: list[tuple[int, int, str]] = []
    for group_index, group_indexes in enumerate(groups):
        ids = list(group_indexes)
        texts = [local[index]["text"] for index in ids]
        if not texts:
            continue

        break_at, size = _tt_layout(texts, width_em)
        # A little extra safety is intentional: libass, Pillow and Windows font
        # fallback can differ by a few pixels. Smaller text is preferable to
        # clipping or touching adjacent words on the final 1080px canvas.
        size = max(12, min(size, TT_BASE_SIZE))
        group_start = starts[ids[0]]
        next_group_start = starts[groups[group_index + 1][0]] if group_index + 1 < len(groups) else None
        last_word_end = ends[ids[-1]]
        if next_group_start is not None:
            # Keep a short visual tail only; never let one phrase run under the
            # next phrase. A one-centisecond event is valid in ASS as well.
            group_end = min(next_group_start, max(last_word_end, group_start + 1))
        else:
            hold_end = min(duration_cs, last_word_end + int(round(TT_HOLD * 100)))
            group_end = max(last_word_end, min(duration_cs, max(group_start + 1, hold_end)))
        group_end = min(duration_cs, max(group_start + 1, group_end))

        # Split the group into states whenever a word starts or stops. Each
        # state contains the COMPLETE phrase, so no word event can collide with
        # another word event. Intervals are disjoint by construction.
        boundaries = {group_start, group_end}
        for index in ids:
            boundaries.add(max(group_start, min(group_end, starts[index])))
            boundaries.add(max(group_start, min(group_end, ends[index])))
        ordered = sorted(boundaries)
        for interval_start, interval_end in zip(ordered, ordered[1:]):
            if interval_end <= interval_start:
                continue
            active = next((position for position, word_index in enumerate(ids)
                           if starts[word_index] <= interval_start < ends[word_index]), None)
            phrase = _tt_ass_phrase(texts, active, break_at, size, margin_v)
            events.append((interval_start, interval_end, phrase))

    # Last safety pass: sort by time and trim any residual overlap caused by
    # malformed source timestamps or centisecond rounding.
    events.sort(key=lambda item: (item[0], item[1]))
    lines: list[str] = []
    previous_end = 0
    for start_cs, end_cs, phrase in events:
        start_cs = max(start_cs, previous_end)
        end_cs = min(duration_cs, end_cs)
        if end_cs <= start_cs:
            continue
        lines.append(
            f"Dialogue: 0,{ass_time(start_cs / 100.0)},{ass_time(end_cs / 100.0)},"
            f"Caption,,0,0,0,,{phrase}"
        )
        previous_end = end_cs

    Path(out_path).write_text(header + "\n".join(lines), encoding="utf-8-sig")
    return str(out_path)


def highlighted_words(words: Sequence[dict]) -> list[dict]:
    """Small public helper used by tests and by the UI preview/log."""
    flags = hook_flags(words)
    return [{"text": w.get("text", ""), "hook": flags[i]} for i, w in enumerate(words)]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def resize_to(img, W: int, H: int):
    import cv2
    h, w = img.shape[:2]
    interpolation = cv2.INTER_AREA if (w > W or h > H) else cv2.INTER_CUBIC
    return cv2.resize(img, (int(W), int(H)), interpolation=interpolation)


def cover_crop_box(src_w: int, src_h: int, W: int, H: int) -> tuple[int, int, int, int]:
    """Largest source crop with the target aspect ratio (no letterboxing)."""
    ratio = W / float(H)
    ch = int(src_h)
    cw = int(round(ch * ratio))
    if cw > src_w:
        cw = int(src_w)
        ch = int(round(cw / ratio))
    cw = max(2, cw // 2 * 2)
    ch = max(2, ch // 2 * 2)
    return (src_w - cw) // 2, (src_h - ch) // 2, cw, ch


def fit_with_blur(frame, W: int, H: int):
    """Fit a frame into W×H over a blurred cover version of itself."""
    import cv2
    src_h, src_w = frame.shape[:2]
    bx, by, bw, bh = cover_crop_box(src_w, src_h, W, H)
    small_w, small_h = max(8, W // 4), max(8, H // 4)
    small = cv2.resize(frame[by:by + bh, bx:bx + bw], (small_w, small_h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 7)
    bg = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    scale = min(W / float(src_w), H / float(src_h))
    fw, fh = int(src_w * scale), int(src_h * scale)
    fg = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    x, y = (W - fw) // 2, (H - fh) // 2
    bg[y:y + fh, x:x + fw] = fg
    return bg


def rect_intersection(a: Sequence[float], b: Sequence[float]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0
    return int((right - left) * (bottom - top))


def _clamp_box(x: float, y: float, w: float, h: float, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    w = max(2, min(float(src_w), float(w)))
    h = max(2, min(float(src_h), float(h)))
    x = max(0.0, min(float(src_w) - w, float(x)))
    y = max(0.0, min(float(src_h) - h, float(y)))
    return int(round(x)), int(round(y)), max(2, int(round(w))), max(2, int(round(h)))


def fit_box_to_aspect(box: Sequence[float], src_w: int, src_h: int, aspect: float) -> tuple[int, int, int, int]:
    """Crop a rectangle to the requested aspect ratio, keeping its centre."""
    x, y, w, h = _clamp_box(box[0], box[1], box[2], box[3], src_w, src_h)
    if w / float(h) > aspect:
        nw, nh = int(round(h * aspect)), h
    else:
        nw, nh = w, int(round(w / aspect))
    nw, nh = max(2, nw), max(2, nh)
    nx = int(round(x + (w - nw) / 2.0))
    ny = int(round(y + (h - nh) / 2.0))
    return _clamp_box(nx, ny, nw, nh, src_w, src_h)


def transform_crop_box(box: Sequence[float], zoom: float = 1.0, dx: float = 0.0, dy: float = 0.0,
                       src_w: int = 0, src_h: int = 0) -> tuple[int, int, int, int]:
    """Zoom and pan inside an existing crop rectangle.

    Panning is intentionally bounded by the original rectangle.  This means a
    manually corrected main crop can never reveal the webcam area that was
    excluded by ``find_main_crop_box``.
    """
    x, y, w, h = box
    zoom = max(1.0, min(4.0, float(zoom or 1.0)))
    dx = max(-1.0, min(1.0, float(dx or 0.0)))
    dy = max(-1.0, min(1.0, float(dy or 0.0)))
    nw, nh = w / zoom, h / zoom
    travel_x = max(0.0, (w - nw) / 2.0)
    travel_y = max(0.0, (h - nh) / 2.0)
    cx = x + w / 2.0 + dx * travel_x
    cy = y + h / 2.0 + dy * travel_y
    nx = cx - nw / 2.0
    ny = cy - nh / 2.0
    if src_w and src_h:
        return _clamp_box(nx, ny, nw, nh, src_w, src_h)
    return int(round(nx)), int(round(ny)), max(2, int(round(nw))), max(2, int(round(nh)))


def find_main_crop_box(src_w: int, src_h: int, avoid: Iterable[Sequence[float]],
                       aspect: float = MAIN_ASPECT) -> tuple[int, int, int, int]:
    """Choose the largest main-video crop whose area avoids all webcam boxes.

    When a perfectly clean crop is impossible (for example the webcam covers
    the whole centre of the source), the crop with the smallest overlap is
    returned.  The fallback is deterministic and never crashes the renderer.
    """
    src_w, src_h = int(src_w), int(src_h)
    if src_w < 8 or src_h < 8:
        return 0, 0, max(2, src_w), max(2, src_h)
    avoid_boxes = []
    margin = max(2, int(round(src_w * 0.006)))
    for b in avoid or []:
        bx, by, bw, bh = _clamp_box(b[0] - margin, b[1] - margin, b[2] + margin * 2, b[3] + margin * 2, src_w, src_h)
        avoid_boxes.append((bx, by, bw, bh))

    max_w = min(src_w, int(round(src_h * aspect)))
    max_h = int(round(max_w / aspect))
    if max_h > src_h:
        max_h = src_h
        max_w = int(round(max_h * aspect))
    max_w, max_h = max(16, max_w // 2 * 2), max(16, max_h // 2 * 2)

    if not avoid_boxes:
        x, y = (src_w - max_w) // 2, (src_h - max_h) // 2
        return x, y, max_w, max_h

    best = None
    for fraction in (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50):
        cw = max(16, int(max_w * fraction) // 2 * 2)
        ch = max(16, int(round(cw / aspect)) // 2 * 2)
        if ch > src_h:
            ch = src_h // 2 * 2
            cw = max(16, int(round(ch * aspect)) // 2 * 2)
        if cw > src_w:
            continue
        span_x = max(0, src_w - cw)
        span_y = max(0, src_h - ch)
        xs = {0, span_x, span_x // 2}
        ys = {0, span_y, span_y // 2}
        xs |= {int(round(i * span_x / 12.0)) for i in range(13)}
        ys |= {int(round(i * span_y / 8.0)) for i in range(9)}
        # Add positions that place an edge exactly against each avoided box.
        # This preserves far more image area than an arbitrary coarse grid.
        for bx, by, bw, bh in avoid_boxes:
            for edge in (bx - cw, bx + bw):
                xs.add(max(0, min(span_x, int(round(edge)))))
            for edge in (by - ch, by + bh):
                ys.add(max(0, min(span_y, int(round(edge)))))
        for x in sorted(xs):
            for y in sorted(ys):
                area = cw * ch
                overlap = sum(rect_intersection((x, y, cw, ch), b) for b in avoid_boxes)
                ratio = overlap / float(area)
                centrality = (abs((x + cw / 2.0) - src_w / 2.0) / max(1.0, src_w / 2.0)
                              + abs((y + ch / 2.0) - src_h / 2.0) / max(1.0, src_h / 2.0))
                key = (0 if overlap == 0 else 1, round(ratio, 6), -area, centrality)
                if best is None or key < best[0]:
                    best = (key, (x, y, cw, ch))
    return best[1] if best else cover_crop_box(src_w, src_h, int(aspect * 1000), 1000)


def webcam_crop_box(face: Sequence[float], src_w: int, src_h: int, scale: float = 1.0) -> tuple[int, int, int, int]:
    """Build a webcam crop around a detected face with the bottom-strip aspect."""
    cx, cy, fw, fh = face
    aspect = CAM_ASPECT
    cw = fw * 3.2 * max(0.25, float(scale))
    ch = cw / aspect
    if ch < fh * 2.4:
        ch = fh * 2.4
        cw = ch * aspect
    cw = min(cw, float(src_w))
    ch = cw / aspect
    if ch > src_h:
        ch = float(src_h)
        cw = ch * aspect
    margin = 0.15 * fw

    def place(center: float, size: float, total: int, f_lo: float, f_hi: float, anchor: float) -> float:
        lo = max(0.0, min(total - size, center - size * anchor))
        if lo < size * 0.35 and f_hi + margin <= size:
            lo = 0.0
        elif (total - (lo + size)) < size * 0.35 and f_lo - margin >= total - size:
            lo = total - size
        return lo

    x1 = place(cx, cw, src_w, cx - fw / 2, cx + fw / 2, 0.5)
    y1 = place(cy, ch, src_h, cy - fh / 2, cy + fh / 2, 0.45)
    return _clamp_box(x1, y1, cw, ch, src_w, src_h)


def normalized_regions_to_pixels(regions: Sequence[Sequence[float]], src_w: int, src_h: int
                                 ) -> list[tuple[int, int, int, int]]:
    boxes = []
    for region in regions or []:
        if len(region) != 4:
            continue
        x, y, w, h = (float(v) for v in region)
        boxes.append(_clamp_box(x * src_w, y * src_h, w * src_w, h * src_h, src_w, src_h))
    return boxes


def _compose_webcam_strip(frame, boxes, strip_height: int, cam_zoom: float = 1.0,
                         cam_dx: float = 0.0, cam_dy: float = 0.0):
    """Render a row of equally sized webcam slots at the requested height."""
    import cv2
    import numpy as np

    src_h, src_w = frame.shape[:2]
    cameras = list(boxes or [])
    if not cameras:
        return np.zeros((strip_height, OUT_W, 3), dtype=frame.dtype)
    count = len(cameras)
    base_width = OUT_W // count
    widths = [base_width] * count
    widths[-1] += OUT_W - sum(widths)
    cells = []
    for box, cell_w in zip(cameras, widths):
        cell_aspect = cell_w / float(strip_height)
        region = fit_box_to_aspect(box, src_w, src_h, cell_aspect)
        region = transform_crop_box(region, cam_zoom, cam_dx, cam_dy, src_w, src_h)
        cx, cy, cw, ch = (int(v) for v in region)
        crop = frame[cy:cy + ch, cx:cx + cw]
        if crop.size == 0:
            crop = frame
        cells.append(resize_to(crop, cell_w, strip_height))
    strip = np.hstack(cells)
    for index in range(1, count):
        x = sum(widths[:index])
        cv2.line(strip, (x, 0), (x, strip_height - 1), (38, 38, 42), 2)
    return strip


def compose_webcam_frame(frame, main_box: Sequence[float], cam_boxes: Sequence[Sequence[float]],
                         bottom_mode: str = "fill", main_zoom: float = 1.0,
                         main_dx: float = 0.0, main_dy: float = 0.0,
                         cam_zoom: float = 1.0, cam_dx: float = 0.0, cam_dy: float = 0.0,
                         webcam_position: str = "bottom", webcam_layout: str | None = None,
                         active_camera_index: int = 0):
    """Compose main video and webcam feeds using a selectable multi-camera layout.

    Layout IDs:
      bottom/top  - legacy one-camera edge position (all supplied boxes still
                    share the strip for backwards compatibility);
      multi      - all cameras split evenly across the lower third;
      top_bottom - cameras split into a top and bottom row, with the gameplay
                   crop automatically occupying the middle two thirds;
      switching  - one lower-third camera slot, selected by face detection;
      two_bottom - two camera slots sharing the lower third.
    """
    import numpy as np

    src_h, src_w = frame.shape[:2]
    mode = str(webcam_layout or webcam_position or "bottom").lower()
    cameras = list(cam_boxes or [])

    main_aspect = OUT_W / float(BODY_H)
    main_region = fit_box_to_aspect(main_box, src_w, src_h, main_aspect)
    main_region = transform_crop_box(main_region, main_zoom, main_dx, main_dy, src_w, src_h)
    mx, my, mw, mh = (int(v) for v in main_region)
    main_crop = frame[my:my + mh, mx:mx + mw]
    if main_crop.size == 0:
        main_crop = frame
    if bottom_mode == "fit":
        main_img = fit_with_blur(main_crop, OUT_W, BODY_H)
    else:
        main_img = resize_to(main_crop, OUT_W, BODY_H)

    if not cameras:
        return main_img

    if mode == "top_bottom":
        if len(cameras) < 2:
            raise ValueError("Для режима «Камеры сверху и снизу» выберите минимум две области.")
        # The first half occupies the top row; the remaining cameras occupy
        # the bottom row. With two cameras this gives one at each edge.
        split = max(1, (len(cameras) + 1) // 2)
        top_boxes, bottom_boxes = cameras[:split], cameras[split:]
        half_height = CAM_H // 2
        top_strip = _compose_webcam_strip(
            frame, top_boxes, half_height, cam_zoom, cam_dx, cam_dy,
        )
        bottom_strip = _compose_webcam_strip(
            frame, bottom_boxes, half_height, cam_zoom, cam_dx, cam_dy,
        ) if bottom_boxes else np.zeros((half_height, OUT_W, 3), dtype=frame.dtype)
        return np.vstack((top_strip, main_img, bottom_strip))

    if mode == "switching":
        if len(cameras) < 2:
            raise ValueError("Для режима «Меняющиеся веб-камеры» выберите минимум две области.")
        safe_index = max(0, min(len(cameras) - 1, int(active_camera_index or 0)))
        selected = [cameras[safe_index]]
    elif mode == "two_bottom":
        if len(cameras) != 2:
            raise ValueError("Для режима «Две веб-камеры снизу» выберите ровно две области.")
        selected = cameras
    elif mode == "multi":
        if len(cameras) < 2:
            raise ValueError("Для режима «Несколько веб-камер» выберите минимум две области.")
        selected = cameras
    else:
        # multi and the legacy top/bottom modes split all selected feeds
        # equally; top/bottom differ only in which edge receives the strip.
        selected = cameras

    strip = _compose_webcam_strip(
        frame, selected, CAM_H, cam_zoom, cam_dx, cam_dy,
    )
    position = "top" if mode == "top" else "bottom"
    return np.vstack((strip, main_img)) if position == "top" else np.vstack((main_img, strip))


# ---------------------------------------------------------------------------
# Profiles and the per-video webcam-region cache
# ---------------------------------------------------------------------------
PROFILE_VERSION = 2
DEFAULT_PROFILE = {
    "version": PROFILE_VERSION,
    "language": "Автоопределение",
    "model": "small",
    "max_clips": 10,
    "aggressiveness": "Баланс",
    "subtitle_style": DEFAULT_CAPTION_STYLE,
    "webcam": False,
    "bottom_mode": "fill",
    "manual_layout": MANUAL_LAYOUT_DEFAULT,
    "main_zoom": 1.0,
    "main_dx": 0.0,
    "main_dy": 0.0,
    "cam_zoom": 1.0,
    "cam_dx": 0.0,
    "cam_dy": 0.0,
    "use_gpu": False,
    "analyze_audio": True,
    "banner_path": "",
    "output_dir": "",
}


def _as_float(value, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def _as_int(value, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def _as_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "on", "да"}
    return default


def sanitize_profile(data: dict | None) -> dict:
    """Return a safe profile, ignoring unknown or malformed values."""
    raw = data if isinstance(data, dict) else {}
    clean = dict(DEFAULT_PROFILE)
    if str(raw.get("language", "")) in ("Автоопределение", "Русский", "Английский"):
        clean["language"] = str(raw["language"])
    if str(raw.get("model", "")) in ("small", "medium", "large-v3", "base"):
        clean["model"] = str(raw["model"])
    clean["max_clips"] = _as_int(raw.get("max_clips"), 10, 1, 50)
    if str(raw.get("aggressiveness", "")) in AGGRESSION_PRESETS:
        clean["aggressiveness"] = str(raw["aggressiveness"])
    # Profiles written before version 2 predate the TikTok style: switch them to
    # it once, afterwards the user's own choice is respected.
    if (str(raw.get("subtitle_style", "")) in CAPTION_STYLES
            and _as_int(raw.get("version"), 1, 0, 999) >= 2):
        clean["subtitle_style"] = str(raw["subtitle_style"])
    clean["webcam"] = _as_bool(raw.get("webcam"), False)
    if str(raw.get("bottom_mode", "")) in BOTTOM_MODES:
        clean["bottom_mode"] = str(raw["bottom_mode"])
    clean["manual_layout"] = _as_bool(raw.get("manual_layout"), MANUAL_LAYOUT_DEFAULT)
    clean["main_zoom"] = _as_float(raw.get("main_zoom"), 1.0, 1.0, 2.5)
    clean["cam_zoom"] = _as_float(raw.get("cam_zoom"), 1.0, 1.0, 2.5)
    clean["main_dx"] = _as_float(raw.get("main_dx"), 0.0, -1.0, 1.0)
    clean["main_dy"] = _as_float(raw.get("main_dy"), 0.0, -1.0, 1.0)
    clean["cam_dx"] = _as_float(raw.get("cam_dx"), 0.0, -1.0, 1.0)
    clean["cam_dy"] = _as_float(raw.get("cam_dy"), 0.0, -1.0, 1.0)
    clean["use_gpu"] = _as_bool(raw.get("use_gpu"), False)
    clean["analyze_audio"] = _as_bool(raw.get("analyze_audio"), True)
    clean["banner_path"] = str(raw.get("banner_path", "") or "")
    output_dir = str(raw.get("output_dir", "") or "")
    clean["output_dir"] = output_dir
    clean["version"] = PROFILE_VERSION
    return clean


def read_json(path: os.PathLike | str, default=None):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        return json.loads(text)
    except (OSError, ValueError, TypeError):
        return default


def write_json_atomic(path: os.PathLike | str, data, retries: int = 3) -> None:
    """Write JSON through a temporary file, tolerating short Windows locks."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    last_error = None
    for attempt in range(max(1, retries)):
        try:
            temporary.write_text(payload, encoding="utf-8")
            os.replace(temporary, target)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.15 * (attempt + 1))
    try:
        temporary.unlink(missing_ok=True)
    except OSError:
        pass
    raise last_error  # type: ignore[misc]


def load_profile(path: os.PathLike | str) -> dict:
    data = read_json(path, {})
    return sanitize_profile(data if isinstance(data, dict) else {})


def save_profile(path: os.PathLike | str, settings: dict) -> dict:
    clean = sanitize_profile(settings)
    write_json_atomic(path, clean)
    return clean


def webcam_video_key(video_path: os.PathLike | str) -> str:
    path = Path(video_path).expanduser().resolve()
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    raw = f"{str(path).casefold()}|{size}".encode("utf-8", "replace")
    return hashlib.sha1(raw).hexdigest()[:24]


def load_webcam_db(path: os.PathLike | str) -> dict:
    data = read_json(path, {})
    if not isinstance(data, dict) or not isinstance(data.get("videos"), dict):
        return {"version": 1, "videos": {}}
    return data


def get_webcam_regions(db: dict, video_path: os.PathLike | str) -> list[list[float]]:
    videos = db.get("videos") if isinstance(db, dict) else {}
    entry = (videos or {}).get(webcam_video_key(video_path)) if isinstance(videos, dict) else None
    if not isinstance(entry, dict):
        return []
    regions = entry.get("regions") or []
    if not isinstance(regions, (list, tuple)):
        return []
    clean = []
    for region in regions[:4]:
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            continue
        try:
            x, y, w, h = (float(v) for v in region)
        except (TypeError, ValueError):
            continue
        if w <= 0.01 or h <= 0.01:
            continue
        x = max(0.0, min(1.0 - 0.01, x))
        y = max(0.0, min(1.0 - 0.01, y))
        w = max(0.01, min(1.0 - x, w))
        h = max(0.01, min(1.0 - y, h))
        clean.append([round(x, 5), round(y, 5), round(w, 5), round(h, 5)])
    return clean



def get_webcam_enabled(db: dict, video_path: os.PathLike | str) -> bool:
    """Return the saved webcam toggle; legacy entries with regions remain enabled."""
    videos = db.get("videos") if isinstance(db, dict) else {}
    entry = (videos or {}).get(webcam_video_key(video_path)) if isinstance(videos, dict) else None
    if not isinstance(entry, dict):
        return False
    return bool(entry.get("enabled", bool(entry.get("regions"))))


def get_webcam_frame_time(db: dict, video_path: os.PathLike | str) -> float:
    videos = db.get("videos") if isinstance(db, dict) else {}
    entry = (videos or {}).get(webcam_video_key(video_path)) if isinstance(videos, dict) else None
    if not isinstance(entry, dict):
        return 0.0
    try:
        return max(0.0, float(entry.get("frame_time", 0.0)))
    except (TypeError, ValueError):
        return 0.0


def set_webcam_regions(db: dict, video_path: os.PathLike | str, regions: Sequence[Sequence[float]],
                       frame_time: float = 0.0, duration: float = 0.0,
                       width: int = 0, height: int = 0, enabled: bool | None = None) -> dict:
    db = db if isinstance(db, dict) else {"version": 1, "videos": {}}
    db.setdefault("version", 1)
    if not isinstance(db.get("videos"), dict):
        db["videos"] = {}
    videos = db["videos"]
    key = webcam_video_key(video_path)
    clean = []
    for region in list(regions or [])[:4]:
        if len(region) != 4:
            continue
        x, y, w, h = (float(v) for v in region)
        if w <= 0.005 or h <= 0.005:
            continue
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        w = max(0.005, min(1.0 - x, w))
        h = max(0.005, min(1.0 - y, h))
        clean.append([round(x, 5), round(y, 5), round(w, 5), round(h, 5)])
    if not clean and enabled is not True:
        videos.pop(key, None)
    else:
        path = Path(video_path).expanduser().resolve()
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        videos[key] = {
            "path": str(path),
            "file_size": size,
            "duration": round(float(duration or 0.0), 3),
            "width": int(width or 0),
            "height": int(height or 0),
            "frame_time": round(max(0.0, float(frame_time or 0.0)), 3),
            "regions": clean,
            "enabled": bool(enabled if enabled is not None else bool(clean)),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    return db
