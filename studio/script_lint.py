"""Catch the phrases and habits that make a local model's script sound generated."""

from __future__ import annotations

import re

from studio.voices import iso_of

BANNED = {
    "en": [
        r"\bwelcome\b",
        r"\bdive (?:in|into|deep)\b",
        r"\bdelve\b",
        r"\bin this video\b",
        r"\bthe stakes (?:are|have|get)\b",
        r"\bare you ready\b",
        r"\bcan you (?:imagine|feel|guess)\b",
        r"\bbuckle up\b",
        r"\bgame[- ]changer\b",
        r"\bblow your mind\b",
        r"\byou won.t believe\b",
        r"\btells a story\b",
        r"\btestament to\b",
        r"\bin the world of\b",
        r"\bwatch (?:what changes|this beat)\b",
        r"\bwe (?:can )?see\b",
        r"\bthe (?:camera|video|frame|image|scene) (?:shows|pans|moves|focuses|ends|begins)\b",
        r"\bclose-up\b",
        r"\b(?:subject|action|setting)\s*:",
        r"\bscene \d+\b",
    ],
    "es": [r"\bbienvenid[oa]s\b", r"\ben este video\b", r"\bsumerg", r"\bestás list[oa]\b", r"\bpodemos ver\b"],
    "hi": [r"स्वागत है", r"इस वीडियो में", r"क्या आप तैयार हैं", r"दृश्य \d+"],
    "ur": [r"خوش آمدید", r"اس ویڈیو میں", r"کیا آپ تیار ہیں", r"منظر \d+"],
    "ar": [r"مرحب", r"في هذا الفيديو", r"هل أنتم? مستعد", r"المشهد \d+"],
}

# A line in the wrong script means the model slipped into another language.
SCRIPT_RANGES = {
    "ur": r"[\u0600-\u06FF\u0750-\u077F]",
    "ar": r"[\u0600-\u06FF\u0750-\u077F]",
    "fa": r"[\u0600-\u06FF\u0750-\u077F]",
    "ps": r"[\u0600-\u06FF\u0750-\u077F]",
    "hi": r"[\u0900-\u097F]",
    "mr": r"[\u0900-\u097F]",
    "ne": r"[\u0900-\u097F]",
    "bn": r"[\u0980-\u09FF]",
    "ru": r"[\u0400-\u04FF]",
    "ja": r"[\u3040-\u30FF\u4E00-\u9FFF]",
    "zh": r"[\u4E00-\u9FFF]",
    "ko": r"[\uAC00-\uD7AF]",
}

QUESTION = re.compile(r"[?؟]")


def line_problems(text: str, language: str, *, extra_banned: list[str] | None = None) -> list[str]:
    iso = iso_of(language)
    problems: list[str] = []
    for pattern in BANNED.get(iso, []):
        hit = re.search(pattern, text, re.I)
        if hit:
            problems.append(f'avoid "{hit.group(0)}"')
    for phrase in extra_banned or []:
        if phrase.strip() and phrase.strip().lower() in text.lower():
            problems.append(f'avoid "{phrase.strip()}"')
    expected = SCRIPT_RANGES.get(iso)
    if expected:
        letters = re.findall(r"[^\W\d_]", text)
        native = re.findall(expected, text)
        if letters and len(native) / len(letters) < 0.6:
            problems.append("write it fully in the target language's own script")
        elif re.search(r"[A-Za-z][^\W\d_]*", text) and re.search(rf"{expected}[A-Za-z]|[A-Za-z]{expected}", text):
            problems.append("one word mixes two alphabets")
    return problems


def lint_lines(
    lines: list[str], language: str, *, extra_banned: list[str] | None = None
) -> dict[int, list[str]]:
    """Return {line index: reasons}. Questions are limited to about one per 60 words."""
    found: dict[int, list[str]] = {}
    for index, line in enumerate(lines):
        problems = line_problems(line, language, extra_banned=extra_banned)
        if problems:
            found[index] = problems
    words = sum(len(line.split()) for line in lines)
    allowed = max(1, words // 60)
    asked = [index for index, line in enumerate(lines) if QUESTION.search(line)]
    for index in asked[allowed:]:
        found.setdefault(index, []).append("make it a statement, not a question")
    seen: dict[str, int] = {}
    for index, line in enumerate(lines):
        opening = " ".join(re.findall(r"\w+", line.lower())[:3])
        if opening and opening in seen:
            found.setdefault(index, []).append("start differently from the earlier line")
        seen.setdefault(opening, index)
    return found


# A hook has to be over in two to three seconds.
HOOK_WORDS = (5, 10)


def score_hook(hook: str, language: str, *, extra_banned: list[str] | None = None) -> float:
    """Rank hook candidates: short, specific, concrete, and free of stock phrases."""
    words = hook.split()
    if not words:
        return -100.0
    score = 10.0
    count = len(words)
    if count < HOOK_WORDS[0]:
        score -= (HOOK_WORDS[0] - count) * 1.5
    if count > HOOK_WORDS[1]:
        score -= (count - HOOK_WORDS[1]) * 1.2
    if re.search(r"\d", hook):
        score += 1.5
    if re.search(r"\b(?:but|until|because|instead|without|except|never|only|wrong|nobody|almost|still|not)\b", hook, re.I):
        score += 1.5
    if re.search(r"\b(?:this|here|these)\b", hook, re.I):
        score += 0.5
    if QUESTION.search(hook):
        score -= 1.0
    if "!" in hook:
        score -= 1.0
    if re.match(r"(?:imagine|discover|learn|have you ever|did you know|see how|watch how|watch as|meet|ever wonder)", hook, re.I):
        score -= 3.0
    score -= 4.0 * len(line_problems(hook, language, extra_banned=extra_banned))
    return score
