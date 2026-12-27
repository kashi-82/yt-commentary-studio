"""Word-timing helpers shared by TTS engines."""

from __future__ import annotations

import re

from studio.ffmpeg_tools import media_duration
from studio.schemas import WordTiming


_WORD_RE = re.compile(r"\S+")


def split_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.strip())


def estimate_word_timings(text: str, duration: float) -> list[WordTiming]:
    words = split_words(text)
    if not words:
        return []
    weights = [max(len(re.sub(r"\W+", "", w)), 1) for w in words]
    total = float(sum(weights))
    cursor = 0.0
    timings: list[WordTiming] = []
    usable = max(duration, 0.05)
    for word, weight in zip(words, weights):
        span = usable * (weight / total)
        timings.append(WordTiming(word=word, start=cursor, end=cursor + span))
        cursor += span
    if timings:
        timings[-1].end = usable
    return timings


def remap_timings(words: list[WordTiming], old_duration: float, new_duration: float) -> list[WordTiming]:
    if not words or old_duration <= 0:
        return words
    scale = new_duration / old_duration
    return [
        WordTiming(word=w.word, start=max(w.start * scale, 0.0), end=max(w.end * scale, 0.0))
        for w in words
    ]


def wav_duration(path) -> float:
    return media_duration(path)
