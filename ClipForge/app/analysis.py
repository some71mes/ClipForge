"""Transcript -> sentence units -> scored candidates -> selected clips."""
from __future__ import annotations

import re
from clipforge_audio import candidate_audio_bonus
from clipforge_core import HOOKS
from app.common import clean_text


def sentence_units(segments):
    words = []
    for seg in segments:
        for w in (seg.get("words") or []):
            txt = clean_text(w.get("word", ""))
            if txt:
                words.append({"text": txt, "start": float(w["start"]), "end": float(w["end"])})
    if not words:
        raise RuntimeError("Распознавание не вернуло временные метки слов. Попробуйте другую модель или проверьте звук.")
    units = []; cur = []
    for w in words:
        cur.append(w)
        if re.search(r'[.!?…]["»”\']?$', w["text"]):
            units.append(cur); cur = []
    if cur:
        units.append(cur)
    merged = []; buf = []
    for u in units:
        buf += u
        if buf[-1]["end"] - buf[0]["start"] >= 3.5 or len(merged) == 0 and len(buf) > 0:
            if re.search(r'[.!?…]["»”\']?$', buf[-1]["text"]) or buf[-1]["end"] - buf[0]["start"] >= 12:
                merged.append(buf); buf = []
    if buf:
        merged.append(buf)
    return merged


def contains_hook(text):
    text = (text or "").lower()
    return any(re.search(r"(?<!\w)" + re.escape(hook) + r"(?!\w)", text) for hook in HOOKS)


def score_words(words):
    text = " ".join(w["text"] for w in words).lower()
    dur = max(.1, words[-1]["end"] - words[0]["start"])
    count = sum(1 for h in HOOKS if re.search(r"(?<!\w)" + re.escape(h) + r"(?!\w)", text))
    punctuation = sum(1 for w in words if re.search(r'[!?…]', w["text"]))
    lexical = min(2.0, len(set(re.findall(r'\w+', text))) / max(8, len(words) * .55))
    density = min(1.5, len(words) / max(5, dur) * 1.4)
    length_bonus = 1.0 if 18 <= dur <= 65 else (0.5 if dur < 100 else 0)
    words_per_second = len(words) / max(0.1, dur)
    tempo_bonus = 0.3 if 2.2 <= words_per_second <= 5.0 else (-0.15 if words_per_second < 1.0 else 0.0)
    score = 2.0 + count * 1.15 + punctuation * .25 + lexical + density + length_bonus + tempo_bonus
    reason = []
    if count:
        reason.append("есть выразительные/интригующие формулировки")
    if punctuation:
        reason.append("эмоциональная пунктуация")
    if lexical > 1:
        reason.append("содержательная речь")
    if 18 <= dur <= 65:
        reason.append("удобная длина для короткого ролика")
    if tempo_bonus > 0:
        reason.append("живой темп речи")
    return round(score, 2), (", ".join(reason) or "законченная речевая мысль")


def make_candidates(units, min_len=15, max_len=180, audio=None, visual=None, duration=None):
    """Build sentence-aligned windows and blend transcript + audio evidence."""
    candidates = []
    for i in range(len(units)):
        group = []
        for j in range(i, len(units)):
            group.extend(units[j])
            duration = group[-1]["end"] - group[0]["start"]
            if duration > max_len:
                break
            if duration >= min_len:
                score, why = score_words(group)
                first = " ".join(x["text"] for x in group[:18]).lower()
                if contains_hook(first):
                    score += 1.2
                    why = "сильное начало; " + why
                bonus, audio_reason, metrics = candidate_audio_bonus(audio, group[0]["start"], group[-1]["end"])
                visual_bonus, visual_reason = candidate_visual_bonus(visual, group[0]["start"], group[-1]["end"])
                score += bonus + visual_bonus
                if audio_reason:
                    why = why + "; " + audio_reason
                if visual_reason:
                    why = why + "; " + visual_reason
                candidates.append({
                    "start": group[0]["start"], "end": group[-1]["end"],
                    "words": list(group), "score": round(score, 2), "reason": why,
                    "audio_bonus": bonus, "audio_reason": audio_reason,
                    "visual_bonus": visual_bonus, "visual_reason": visual_reason,
                    "laugh_seconds": metrics.get("laugh_seconds", 0.0),
                    "applause_seconds": metrics.get("applause_seconds", 0.0),
                })
    # Preserve moments that are interesting without speech: visual events and
    # sound-only laughter/applause can independently create a candidate window.
    visual_events = (visual or {}).get("events", []) if isinstance(visual, dict) else []
    seen_windows = {(round(c["start"], 1), round(c["end"], 1)) for c in candidates}
    for event in visual_events:
        t = float(event.get("t", 0.0))
        start = max(0.0, t - min(8.0, min_len * 0.45))
        end = min(float(duration or (t + min_len)), t + max(8.0, min_len * 0.55))
        if end - start < min_len:
            end = min(float(duration or (start + min_len)), start + min_len)
        if end - start < min_len * 0.65:
            continue
        key = (round(start, 1), round(end, 1))
        if key in seen_windows:
            continue
        visual_bonus, visual_reason = candidate_visual_bonus(visual, start, end)
        audio_bonus, audio_reason, metrics = candidate_audio_bonus(audio, start, end)
        if visual_bonus <= 0 and audio_bonus <= 0:
            continue
        reason = "; ".join(x for x in (visual_reason, audio_reason) if x) or "визуальное событие"
        candidates.append({"start": start, "end": end, "words": [],
                           "score": round(2.0 + visual_bonus + audio_bonus, 2),
                           "reason": reason, "audio_bonus": audio_bonus,
                           "audio_reason": audio_reason, "visual_bonus": visual_bonus,
                           "visual_reason": visual_reason,
                           "laugh_seconds": metrics.get("laugh_seconds", 0.0),
                           "applause_seconds": metrics.get("applause_seconds", 0.0)})
        seen_windows.add(key)

    if not units and audio:
        for kind, field, weight in (("смех", "laugh_intervals", 2.1), ("аплодисменты", "applause_intervals", 1.8)):
            for interval in audio.get(field, []) or []:
                start = max(0.0, float(interval.get("start", 0)) - 6.0)
                end = min(float(duration or (float(interval.get("end", 0)) + 9.0)), float(interval.get("end", 0)) + 9.0)
                if end - start < min_len:
                    end = min(float(duration or start + min_len), start + min_len)
                if end - start < min_len * 0.65:
                    continue
                key = (round(start, 1), round(end, 1))
                if key in seen_windows:
                    continue
                vb, vr = candidate_visual_bonus(visual, start, end)
                ab, ar, metrics = candidate_audio_bonus(audio, start, end)
                candidates.append({"start": start, "end": end, "words": [],
                                   "score": round(2.0 + max(weight, ab) + vb, 2),
                                   "reason": "; ".join(x for x in (kind, ar, vr) if x),
                                   "audio_bonus": ab, "audio_reason": ar,
                                   "visual_bonus": vb, "visual_reason": vr,
                                   "laugh_seconds": metrics.get("laugh_seconds", 0.0),
                                   "applause_seconds": metrics.get("applause_seconds", 0.0)})
                seen_windows.add(key)
    return candidates


def candidate_visual_bonus(visual, start, end):
    """Score timestamp-aligned scene/motion evidence without making it mandatory."""
    if not isinstance(visual, dict):
        return 0.0, ""
    matched = [e for e in visual.get("events", [])
               if float(start) <= float(e.get("t", -1)) <= float(end)]
    if not matched:
        return 0.0, ""
    weights = []
    for event in matched:
        score = max(0.0, min(1.0, float(event.get("score", 0.0))))
        kind = event.get("kind")
        weights.append(score * (1.25 if str(kind).startswith("webcam_") else 1.0))
    bonus = round(min(3.0, max(weights) * 1.4 + min(0.8, (len(weights) - 1) * 0.12)), 2)
    webcam = any(str(e.get("kind", "")).startswith("webcam_") for e in matched)
    reason = "движение/событие в веб-камере" if webcam else "визуально активный момент"
    return bonus, reason


def select_non_overlapping(candidates, max_clips=12):
    # Greedy highest-scoring duration-normalized candidates, then chronological order.
    ranked = sorted(candidates, key=lambda x: (x["score"] / (1 + max(0, x["end"] - x["start"] - 60) / 120), x["score"]), reverse=True)
    chosen = []
    for c in ranked:
        if all(c["end"] <= x["start"] or c["start"] >= x["end"] for x in chosen):
            chosen.append(c)
            if len(chosen) >= max_clips:
                break
    return sorted(chosen, key=lambda x: x["score"], reverse=True)
